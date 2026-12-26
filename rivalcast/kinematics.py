"""De puntos 3D a técnicas y contexto, con independencia del ángulo de cámara.

Todo se mide en el sistema de referencia del peleador: hacia el rival, hacia su costado y hacia arriba,
en alturas de cuerpo. Da igual que la cámara esté de lado, en diagonal o detrás de uno de los dos.

- Las TÉCNICAS (la respuesta que se aprende) pueden mirar todo el vídeo.
- El CONTEXTO (lo que ve el modelo) es causal: en t solo usa el pasado.
"""
import numpy as np
from scipy.signal import find_peaks, lfilter, savgol_filter

from .schema import (A, ACTIONS, ACTIONS_ES, RULES, VARIANTS, Sport, LAN, LEL, LHIP, LKN, LSH, LWR, RAN, REL, RHIP, RKN, RSH, RWR, V)

SIDE = ["hand_f", "hand_o", "hand_u", "elbow_u", "reach", "foot_f", "foot_o", "foot_h", "knee_u"]   # por lado
BODY = ["hip", "lean", "yaw_c", "yaw_s"]
SIN_PITCH = 0.25                        # altura típica de la cámara de retransmisión (unos 15 grados)
WINDOW_STEPS, WINDOW_GAP = 8, 0.2       # 1,4 s de pasado
LEAD_TIME, HORIZON = 0.2, 1.0           # se predice el inicio entre 0,2 y 1,2 s en el futuro
DETECT_DELAY = 0.1


def ema(x, fps, tau):
    a = 1 - np.exp(-1 / (tau * fps))
    return lfilter([a], [1, a - 1], x, axis=0, zi=(1 - a) * x[:1])[0]


def fill_gaps(px, *arrays, min_conf=0.25):
    """Mantiene la última posición buena de cada punto perdido (causal)."""
    T = len(px)
    ok = px[..., 2] >= min_conf
    first = np.where(ok.any(0), ok.argmax(0), 0)
    idx = np.maximum(np.maximum.accumulate(np.where(ok, np.arange(T)[:, None, None], 0), axis=0), first)
    f, j = np.meshgrid(np.arange(px.shape[1]), np.arange(px.shape[2]), indexing="ij")
    return [a[idx, f, j] for a in (px[..., :2],) + arrays]


def pixels_per_meter(xy, m):
    a = xy - xy.mean(-2, keepdims=True)
    b = m[..., :2] - m[..., :2].mean(-2, keepdims=True)
    return np.maximum((a * b).sum((-1, -2)) / ((b * b).sum((-1, -2)) + 1e-9), 1.0)


def body_frame(px, m, fps):
    """Señales por lado y de cuerpo entero, distancia al rival y giro de cada peleador."""
    xy, W = fill_gaps(px, m)
    W = W * np.array([1.0, -1.0, 1.0])                                   # ahora y hacia arriba
    s = ema(pixels_per_meter(xy, m), fps, 0.4)
    ends = np.stack([(xy[:, :, LAN, 1]), (xy[:, :, RAN, 1])], -1).max(-1)
    hip_px = xy[:, :, [LHIP, RHIP]].mean(2)
    feet_ok = (px[:, :, [LAN, RAN], 2] > 0.25).all((1, 2))
    sm = s.mean(1)
    dx = (hip_px[:, 1, 0] - hip_px[:, 0, 0]) / sm
    dz = np.where(feet_ok, -(ends[:, 1] - ends[:, 0]) / (sm * SIN_PITCH), 0.0)
    dz = np.clip(dz, -1.5, 1.5)
    d = ema(np.stack([dx, dz], -1), fps, 0.20)
    norm = np.linalg.norm(d, axis=-1) + 1e-6
    side, body, floor_up, stance = [], [], [], []
    for i in (0, 1):
        f2 = (d if i == 0 else -d) / norm[:, None]                       # hacia el rival, en el suelo
        F = np.stack([f2[:, 0], 0 * norm, f2[:, 1]], -1)
        Rt = np.stack([f2[:, 1], 0 * norm, -f2[:, 0]], -1)               # su derecha
        P = W[:, i]
        hip, neck = P[:, [LHIP, RHIP]].mean(1), P[:, [LSH, RSH]].mean(1)
        seg = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=-1)
        U = np.median(np.linalg.norm(neck - hip, axis=-1) + (seg(LHIP, LKN) + seg(LKN, LAN) + seg(RHIP, RKN) + seg(RKN, RAN)) / 2) / 0.79
        arm = np.median(seg(LSH, LEL) + seg(LEL, LWR) + seg(RSH, REL) + seg(REL, RWR)) / 2
        dot = lambda v, e: (v * e).sum(-1)
        floor = np.minimum(P[:, LAN, 1], P[:, RAN, 1])
        cols = []
        for sh, el, wr, hp, kn, an, o in ((LSH, LEL, LWR, LHIP, LKN, LAN, -Rt), (RSH, REL, RWR, RHIP, RKN, RAN, Rt)):
            h, ft = P[:, wr] - neck, P[:, an] - hip
            cols.append(np.stack([dot(h, F) / U, dot(h, o) / U, h[:, 1] / U, (P[:, el, 1] - P[:, sh, 1]) / U,
                                  np.linalg.norm(P[:, wr] - P[:, sh], axis=-1) / arm,
                                  dot(ft, F) / U, dot(ft, o) / U, (P[:, an, 1] - floor) / U, (P[:, kn, 1] - hip[:, 1]) / U], -1))
        across = P[:, RSH] - P[:, LSH]
        yaw = np.arctan2(dot(across, F), dot(across, Rt))                # 0 = de frente al rival
        side.append(np.stack(cols, 1))
        body.append(np.stack([(hip[:, 1] - floor) / U, dot(neck - hip, F) / U, np.cos(yaw), np.sin(yaw)], -1))
        stance.append(_stance(ema(side[-1][:, 0, 5] - side[-1][:, 1, 5], fps, 0.8)))
        floor_up.append(U)
    return np.stack(side, 1), np.stack(body, 1), norm / np.mean(floor_up), np.stack(stance, 1), xy


def _stance(x, dead=0.05):
    """0 = pierna izquierda delante, 1 = derecha delante. Solo cambia cuando el cambio es claro."""
    s = np.where(x > dead, 0, np.where(x < -dead, 1, -1))
    s[0] = s[0] if s[0] >= 0 else int(x[0] < 0)
    idx = np.maximum.accumulate(np.where(s >= 0, np.arange(len(s)), 0))
    return s[idx]


def detect(side, body, opp_body, dist, stance, fps):
    """Técnicas de un peleador, sin etiquetas: [(inicio, pico, familia, variante)] en fotogramas."""
    T = len(dist)
    w = max(5, int(round(0.2 * fps)) | 1)
    S, B = savgol_filter(side, w, 2, axis=0), savgol_filter(body, w, 2, axis=0)
    OB, D = savgol_filter(opp_body, w, 2, axis=0), savgol_filter(dist, w, 2)
    yaw = np.unwrap(np.arctan2(B[:, 3], B[:, 2]))
    sec = lambda x: int(round(x * fps))

    def onset(sig, pk, b, limit=0.7):
        thr, i = b + 0.2 * (sig[pk] - b), pk
        while i > max(0, pk - sec(limit)) and sig[i] > thr:
            i -= 1
        return i

    found, blocked = [], np.zeros(T, bool)
    hip = B[:, 0]
    drop = np.median(hip) - hip
    for p in find_peaks(drop, height=0.20 * np.median(hip), distance=sec(0.8))[0]:
        o = onset(drop, p, 0.0)
        if D[p] < D[o] - 0.06:
            found.append((o, p, A["takedown"], 0))
            blocked[max(0, o - 2):p + sec(0.7)] = True
    opp_hip = np.median(OB[:, 0])
    kick_busy = np.zeros((T, 2), bool)
    for k in (0, 1):
        hf, ho, hu, eu, reach, ff, fo, fh, ku = S[:, k].T
        sig = fh * np.clip(ff / 0.30, 0, 1.2)
        for p in find_peaks(sig, height=0.085, prominence=0.06, distance=sec(0.35))[0]:
            if blocked[p] or ff[max(0, p - 3):p + 4].max() < 0.22:      # pie bajo la rodilla: es un rodillazo
                continue
            o = onset(np.maximum(fh, 0), p, 0.0)
            lead = "lead" if stance[max(o - 2, 0)] == k else "rear"
            a, b = max(0, o - sec(0.15)), min(T, p + sec(0.15))
            h = fh[max(0, p - 2):p + 3].max()
            if abs(yaw[a:b].max() - yaw[a:b].min()) > np.radians(170):
                v = "spin"
            elif fo[o:p + 1].max() - fo[max(o - 2, 0)] < 0.07 and h > 0.40:
                v = f"{lead}_front"
            else:
                level = "calf" if h < 0.27 else "low" if h < opp_hip + 0.05 else "body" if h < opp_hip + 0.29 else "head"
                v = f"{lead}_{level}"
            found.append((o, p, A["kick"], V[A["kick"]][v]))
            kick_busy[max(0, o - 2):min(T, p + sec(0.3)), k] = True
    for k in (0, 1):
        hf, ho, hu, eu, reach, ff, fo, fh, ku = S[:, k].T
        for p in find_peaks(ku, height=-0.02, prominence=0.12, distance=sec(0.4))[0]:
            if not blocked[p] and not kick_busy[p, k] and ff[p] < 0.26:
                o = onset(ku, p, np.median(ku))
                found.append((o, p, A["knee"], V[A["knee"]]["lead" if stance[max(o - 2, 0)] == k else "rear"]))
                kick_busy[max(0, o - 2):min(T, p + sec(0.3))] = True
    busy = blocked | kick_busy.any(1)
    for k in (0, 1):
        hf, ho, hu, eu, reach, ff, fo, fh, ku = S[:, k].T
        base = np.median(hf)
        for p in find_peaks(hf, height=base + 0.06, prominence=0.07, distance=sec(0.22))[0]:
            if busy[p]:
                continue
            o = onset(hf, p, base, 0.5)
            lead = stance[max(o - 2, 0)] == k
            a = max(0, o - sec(0.05))
            out, up, low = ho[a:p + 1].max() - ho[a], hu[a:p + 1].max(), hu[a:p + 1].min()
            target = "body" if hu[p] < -0.12 else "head"
            if low < -0.19 and hu[p] - low > 0.13:
                fam, v = "uppercut", "lead" if lead else "rear"
            elif up > 0.075 and not lead:
                fam, v = "overhand", "head"
            elif out > 0.065:
                fam, v = "hook", f"{'lead' if lead else 'rear'}_{target}"
            else:
                fam, v = ("jab" if lead else "straight"), target
            found.append((o, p, A[fam], V[A[fam]][v]))
    return sorted(found)


def detect_combat(m, i):
    ev = detect(m.side[:, i], m.body[:, i], m.body[:, 1 - i], m.dist, m.stance[:, i], m.fps)
    ok = {A[a] for a in RULES.get(m.tape.discipline, ACTIONS)}
    return [e for e in ev if e[2] in ok]


COMBAT = Sport("combat", ACTIONS_ES, VARIANTS, detect_combat)


class Moments:
    """Un duelo visto desde los dos lados, listo para el modelo."""

    def __init__(self, tape, sport=COMBAT):
        self.sport = sport
        self.tape, self.fps, self.fighters, self.T = tape, tape.fps, tape.fighters, len(tape.px)
        self.side, self.body, self.dist, self.stance, self.xy = body_frame(tape.px, tape.m, tape.fps)
        ok = tape.px[..., 2] >= 0.25
        blind = ~(ok[:, :, [LSH, RSH, LHIP, RHIP]].all(-1) & (ok.mean(-1) > 0.45)).all(1)     # a alguien casi no se le ve
        cut = np.zeros(self.T, bool)
        for c in tape.cuts:
            cut[max(0, c - 3):c + 4] = True
        self.nblind, self.ncut = (np.concatenate([[0], np.cumsum(x)]) for x in (blind, cut))
        self.events = [[e for e in sport.detect(self, i)
                        if not self._bad_between(e[0], e[1], 0.5)] for i in (0, 1)]

    def _bad_between(self, a, b, blind=0.25):
        a, b = np.clip(a, 0, self.T), np.clip(np.asarray(b) + 1, 0, self.T)
        # un corte de plano invalida el tramo; unos pocos fotogramas dudosos, no
        return (self.ncut[b] - self.ncut[a] > 0) | (self.nblind[b] - self.nblind[a] > blind * (b - a))

    def readable(self, t):
        t = np.asarray(t)
        return ~self._bad_between(t - int(WINDOW_STEPS * WINDOW_GAP * self.fps), t)

    def ordered(self, i):
        """Señales del peleador i con el lado adelantado primero: 22 por fotograma."""
        t = np.arange(self.T)
        lead = self.stance[:, i]
        return np.concatenate([self.side[t, i, lead], self.side[t, i, 1 - lead], self.body[:, i]], 1)

    def X(self, i):
        """Contexto causal: postura 3D de ambos, distancia, guardia de cada uno e historial."""
        return build_context(self.ordered(i), self.ordered(1 - i), self.dist, self.stance[:, i] == self.stance[:, 1 - i],
                             self.events[i], self.events[1 - i], self.fps, self.sport.n)

    def Y(self, i):
        """La etiqueta la pone el futuro: ¿empieza la familia k entre 0,2 y 1,2 s después?"""
        Y = np.zeros((self.T, self.sport.n), np.uint8)
        a, b = int(round(LEAD_TIME * self.fps)), int(round((LEAD_TIME + HORIZON) * self.fps))
        for o, _, k, _ in self.events[i]:
            Y[max(0, o - b):max(0, o - a), k] = 1
        return Y

    def valid(self, step):
        a, b = int(WINDOW_STEPS * WINDOW_GAP * self.fps), self.T - int((LEAD_TIME + HORIZON) * self.fps) - 1
        t = np.arange(a, b, step)
        return t[self.readable(t) & ~self._bad_between(t, t + int((LEAD_TIME + HORIZON) * self.fps))]


N_SIG = 46                       # 22 propias + 22 del rival + distancia + misma guardia
I_HANDS, I_DIST = [2, 11], 44    # altura de las manos propias y distancia dentro del bloque más reciente


def build_context(me, opp, dist, same, ev_me, ev_opp, fps, NA=len(ACTIONS)):
    T = len(dist)
    base = np.concatenate([ema(me, fps, 0.06), ema(opp, fps, 0.06), ema(dist, fps, 0.06)[:, None], same[:, None]], 1)
    step = int(round(WINDOW_GAP * fps))
    idx = np.maximum(np.arange(T)[:, None] - step * np.arange(WINDOW_STEPS), 0)
    hist = np.zeros((T, 4 * NA))
    delay = int(round(DETECT_DELAY * fps))
    for who, evs in ((0, ev_me), (1, ev_opp)):
        for a in range(NA):
            seen = np.array([e[1] + delay for e in evs if e[2] == a and e[1] + delay < T], int)
            last = np.full(T, -10 ** 6)
            last[seen] = seen
            dt = (np.arange(T) - np.maximum.accumulate(last)) / fps
            hist[:, who * NA + a] = np.exp(-dt / 0.7)
            hist[:, (2 + who) * NA + a] = np.exp(-dt / 3.0)
    return np.concatenate([base[idx].reshape(T, -1), hist], 1).astype(np.float32)


def raised_leg(px, rival=None, min_conf=0.2):
    """Qué pierna tiene en el aire una persona, vista en un solo fotograma: (pierna, extendida, altura) o None.

    Compara el muslo con el eje de su propio tronco, y la altura del pie con el cuerpo del rival; nada en píxeles.
    Sirve para vídeos con pocos fotogramas por segundo, donde `detect` no puede seguir el gesto entero.
    """
    trunk = px[[LHIP, RHIP], :2].mean(0) - px[[LSH, RSH], :2].mean(0)
    trunk = trunk / (np.linalg.norm(trunk) + 1e-6)
    best = None
    for name, h, k, a in (("izquierda", LHIP, LKN, LAN), ("derecha", RHIP, RKN, RAN)):
        if min(px[h, 2], px[k, 2]) < min_conf:
            continue
        thigh, shin = px[k, :2] - px[h, :2], px[a, :2] - px[k, :2]
        cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6))
        lift = np.degrees(np.arccos(np.clip(cos(thigh, trunk), -1, 1)))
        lift = min(lift, np.degrees(np.arccos(np.clip(cos(thigh, np.array([0.0, 1.0])), -1, 1))))    # inclinar el tronco no es levantar la pierna
        if lift > 50 and (best is None or lift > best[0]):
            best = lift, name, cos(thigh, shin) > 0.7, min(px[a, 1], px[k, 1]) if px[a, 2] > min_conf else px[k, 1]
    if best is None:
        return None
    level = None
    if rival is not None:
        sh, hip = rival[[LSH, RSH], 1].mean(), rival[[LHIP, RHIP], 1].mean()
        level = "cabeza" if best[3] < sh - 0.1 * (hip - sh) else "cuerpo" if best[3] < hip + 0.15 * (hip - sh) else "pierna"
    return best[1], best[2], level
