"""Lee un programa de MMA en jaula con cámaras fijas: cuándo se pelea, si están de pie o en el suelo, y quién es quién de pie.

1. Se pelea cuando corre el reloj de la pantalla.
2. Cada cámara fija da su fondo limpio; en él, la lona es lo liso del centro. Solo cuenta quien pisa la lona.
3. La altura de la gente de pie en cada punto de la imagen sale sola: con ella, una caja baja y ancha es alguien en el suelo.
4. De pie, los dos peleadores se siguen con `broadcast.py`, ampliando la zona donde están.

Los asaltos se guardan igual que los de boxeo, así que `punches.py` los lee sin cambios.
"""
from pathlib import Path

import cv2
import numpy as np

from .broadcast import READ_FPS, Fast, Uniforms, frames, height, no_teleport
from .schema import LAN, LEL, LHIP, LSH, LWR, RAN, REL, RHIP, RSH, RWR

SMALL = (960, 540)


def running(strip, change=(60, 1600)):
    """[(inicio, fin)] en segundos en que corre el reloj. `strip`: (T, h, w) en gris, un fotograma por segundo de la zona del reloj."""
    lit = strip > 190
    moved = np.r_[False, [change[0] < (a ^ b).sum() < change[1] for a, b in zip(lit[1:], lit[:-1])]]
    return spans(np.convolve(moved, np.ones(9) / 9, "same") > 0.7, gap=6, shortest=30)


def spans(on, gap=3, shortest=5):
    out, t = [], 0
    while t < len(on):
        if on[t]:
            e = t
            while e < len(on) and on[e:e + gap].any():
                e += 1
            if e - t >= shortest:
                out.append((t, e))
            t = e
        t += 1
    return out


def cameras(gray, like=0.8, few=20):
    """(T,): a qué cámara fija pertenece cada fotograma; -1 si sale poco."""
    small = np.stack([cv2.GaussianBlur(cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA), (5, 5), 0) for g in gray]).astype(np.float32)
    Z = (small - small.mean((1, 2), keepdims=True)) / (small.std((1, 2), keepdims=True) + 1)
    unit = lambda c: c / np.sqrt((c ** 2).mean() + 1e-9)
    groups = []
    for z in Z:
        s = [(z * unit(c)).mean() for c in groups]
        if s and max(s) > like:
            groups[int(np.argmax(s))] += z
        else:
            groups.append(z.copy())
    lab = np.stack([(Z * unit(c)).mean((1, 2)) for c in groups], 1).argmax(1)
    n = np.bincount(lab, minlength=len(groups))
    return np.where(n[lab] >= few, lab, -1)


def mat_edge(background, beside=335):
    """(ancho,): fila donde empieza la lona en cada columna. La lona es lo liso y del gris del centro. `beside`: si una valla delante no deja verla."""
    M = background
    G = cv2.GaussianBlur(M, (0, 0), 2).astype(np.float32)
    h, w = M.shape
    core = np.s_[int(.61 * h):int(.82 * h), int(.35 * w):int(.65 * w)]
    rough = cv2.blur(np.abs(cv2.Laplacian(cv2.GaussianBlur(M, (0, 0), 1), cv2.CV_32F)), (15, 7))
    ok = cv2.morphologyEx(((np.abs(G - np.median(G[core])) < 16) & (rough < 2.2)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 25), np.uint8))
    Q = cv2.connectedComponents(ok)[1]
    q = Q[core]
    if not (q > 0).any():
        return np.full(w, float(beside))
    m = Q == np.bincount(q[q > 0]).argmax()
    i = np.flatnonzero(m.any(0))
    if len(i) < 0.52 * w:
        return np.full(w, float(beside))
    return np.interp(np.arange(w), i, m.argmax(0)[i]) - 4


def on_mat(boxes, edge, margin=6):
    x = ((boxes[:, 0] + boxes[:, 2]) / 2).clip(0, len(edge) - 1).astype(int)
    return boxes[boxes[:, 3] > edge[x] + margin]


def standing_height(boxes, seed=0):
    """(a, c): alguien de pie con los pies en la fila y mide a·y + c. None si no hay bastante gente."""
    h, w = boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]
    up = (h > 1.7 * w) & (boxes[:, 3] < SMALL[1] - 10) & (boxes[:, 1] > 3)
    y, h = boxes[up, 3], h[up]
    if len(y) < 15:
        return None
    best, rng = (0, None), np.random.default_rng(seed)
    for i, j in rng.integers(0, len(y), (600, 2)):
        if abs(y[i] - y[j]) < 25:
            continue
        a = (h[i] - h[j]) / (y[i] - y[j])
        c = h[i] - a * y[i]
        n = (np.abs(a * y + c - h) < 0.07 * h).sum() if 0 < a < 2.2 else 0
        if n > best[0]:
            best = n, (a, c)
    return best[1]


def posture(boxes, tall):
    """(1 suelo, 0 de pie o nan; cajas de quien está de pie). `boxes`: gente sobre la lona, árbitro incluido."""
    if tall is None or not len(boxes):
        return np.nan, boxes[:0]
    h, w = boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]
    H = np.maximum(tall[0] * np.minimum(boxes[:, 3], SMALL[1] - 20) + tall[1], 40)
    cut = (boxes[:, 3] > SMALL[1] - 10) | (boxes[:, 1] < 3)
    up = (h > 0.78 * H) | (cut & (h > 0.5 * H) & (w < 0.6 * H))
    low = ~up & (h > 0.22 * H) & (w > 0.3 * H)
    n = (up + (up & (w > 0.72 * H))).sum()             # dos agarrados salen en una sola caja ancha
    return (1.0 if low.any() and n <= 2 else 0.0 if n >= 3 or (n == 2 and not low.any()) else np.nan), boxes[up]


class Cage:
    """Lo que se sabe de cada segundo de pelea: cámara, postura y dónde están los que están de pie."""

    def __init__(self, path, clock, threads=2):
        from .team import Detector
        find, strip, keep = Detector(threads), [], []
        x0, y0, x1, y1 = clock                        # zona del reloj, en píxeles de una imagen de 1920x1080
        for t, f in frames(path, 1, width=1920):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            strip.append(g[y0:y1, x0:x1].copy())
            keep.append(cv2.imencode(".jpg", cv2.resize(f, SMALL, interpolation=cv2.INTER_AREA)[..., ::-1])[1])
        self.rounds = running(np.stack(strip))
        self.seconds = [t for a, b in self.rounds for t in range(max(a - 2, 0), min(b + 3, len(keep)))]
        see = lambda t: cv2.imdecode(keep[t], 1)
        gray = np.stack([cv2.cvtColor(see(t), cv2.COLOR_BGR2GRAY) for t in self.seconds])
        lab = cameras(gray)
        boxes = [find(see(t)[..., ::-1], SMALL[0], min_score=0.25) for t in self.seconds]
        self.edge, self.cam, self.post, self.up = {}, dict(zip(self.seconds, lab)), {}, {}
        for k in np.unique(lab[lab >= 0]):
            i = np.flatnonzero(lab == k)
            some = i[np.linspace(0, len(i) - 1, min(60, len(i))).astype(int)]
            self.edge[k] = mat_edge(np.median(gray[some], 0).astype(np.uint8))
            here = [on_mat(boxes[n], self.edge[k]) for n in i]
            tall = standing_height(np.concatenate(here))
            for n, b in zip(i, here):
                self.post[self.seconds[n]], self.up[self.seconds[n]] = posture(b, tall)

    def standing(self, around=2):
        """[[(inicio, fin), ...] por asalto]: tramos de pie, con tres segundos más, que es donde llega el derribo."""
        out = []
        for a, b in self.rounds:
            s = np.array([self.post.get(t, np.nan) for t in range(a, b)])
            view = [s[max(i - around, 0):i + around + 1] for i in range(len(s))]
            up = np.array([not np.isnan(v).all() and np.nanmean(v) <= 0.5 for v in view])
            out.append([(max(a + i - 1, 0), min(a + j + 3, b)) for i, j in spans(up)])
        return out

    def zone(self, t, pad=80):
        """Dónde hay gente de pie alrededor de ese segundo, en píxeles de 1920x1080."""
        q = [self.up[u] for u in range(int(t) - 1, int(t) + 3) if len(self.up.get(u, []))]
        if not q:
            return None
        q = np.concatenate(q) * 2
        return q[:, 0].min() - pad, q[:, 1].min() - pad, q[:, 2].max() + pad, q[:, 3].max() + pad

    def inside(self, P, t):
        """Quita al público: se queda con quien pisa la lona. P en píxeles de 1920x1080."""
        edge = self.edge.get(self.cam.get(int(round(t)), self.cam.get(int(t), -1)))
        if edge is None or not len(P):
            return P
        x = (P[:, [LAN, RAN], 0].mean(1) / 2).clip(0, len(edge) - 1).astype(int)
        return P[np.maximum(P[:, [LAN, RAN], 1].max(1) / 2 + 4, P[:, [LHIP, RHIP], 1].mean(1) / 2 + 0.2 * height(P)) > edge[x]]


def uniforms(path, cage, stretches, net, samples=140):
    looks, frame, guard, where, k = [], [], [], [], 0
    from .pose import look_of
    fps = min(4, samples / sum(b - a for a, b in stretches))
    for a, b in stretches:
        for t, f in frames(path, fps, a, b, 1920):
            z, k = cage.zone(t, 60), k + 1
            P = cage.inside(net(f, z), t) if z else np.zeros((0, 17, 3))
            H = height(P)
            for p, h in zip(P, H):
                if h > 0.55 * H.max() and p[[LSH, RSH, LHIP, RHIP], 2].mean() > 0.3:
                    up = [(p[e, 1] - p[w, 1]) / h for e, w in ((LEL, LWR), (REL, RWR)) if min(p[e, 2], p[w, 2]) > 0.2]
                    looks.append(look_of(f, p)), frame.append(k), guard.append(np.mean(up) > 0.02 if up else np.nan), where.append(p[[LHIP, RHIP], 0].mean() / h)
    u = Uniforms.__new__(Uniforms)
    u.choose(np.stack(looks), np.array(frame), np.array(guard, float), np.array(where), k)
    return u


def read_stretch(path, cage, a, b, who, net):
    X, cut, at, last, prev = [], [], [], None, None
    for t, f in frames(path, READ_FPS, a, b, 1920):
        tiny = cv2.resize(f, (48, 27), interpolation=cv2.INTER_AREA).astype(np.int16)
        jump = prev is not None and np.abs(tiny - prev).mean() > 20
        prev, last, zone = tiny, None if jump else last, cage.zone(t)
        if last is not None and not np.isnan(last).any():
            q = last[..., :2].reshape(-1, 2)
            m = 0.4 * height(last).max()
            zone = (*(q.min(0) - m), *(q.max(0) + m))
        P = cage.inside(net(f, zone), t) if zone else np.zeros((0, 17, 3))
        m, now = who.match(f, P, last), np.full((2, 17, 3), np.nan)
        for i in (0, 1):
            if m[i] >= 0:
                now[i] = P[m[i]]
        last = now if last is None else np.where(np.isnan(now), last, now)
        if min(m) < 0 and len(at) % 8 == 0:           # falta uno: de vez en cuando se vuelve a mirar toda la zona
            last = None
        X.append(now / (1080, 1080, 1)), cut.append(jump), at.append(t)
    cut = np.array(cut)
    return no_teleport(np.array(X, np.float32), cut), cut, np.array(at)


def read_cage(path, out, clock, between_bouts=90, threads=2):
    path, out, net = Path(path), Path(out), Fast(threads)
    out.mkdir(exist_ok=True)
    cage = Cage(path, clock, threads)
    say = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
    bouts = []
    for r, up in zip(cage.rounds, cage.standing()):
        g = np.array([cage.post.get(t, np.nan) for t in range(*r)])
        print(f"{say(r[0])}-{say(r[1])}: en el suelo el {100 * np.nanmean(g):.0f}% del tiempo; de pie: {', '.join(f'{say(a)}-{say(b)}' for a, b in up) or 'nada'}", flush=True)
        if bouts and r[0] - bouts[-1][0][1] < between_bouts:
            bouts[-1][1].extend(up)
            bouts[-1][0] = r
        else:
            bouts.append([r, list(up)])
    for k, (_, up) in enumerate(bouts):
        if not up:
            continue
        try:
            who = uniforms(path, cage, up, net)
        except ValueError as e:
            print(f"Combate {k}: {e}")
            continue
        for n, (a, b) in enumerate(up):
            X, cut, at = read_stretch(path, cage, a, b, who, net)
            np.savez_compressed(out / f"{path.stem}_{k}_{n}.npz", X=X, cut=cut, at=at)
            print(f"Combate {k}, {say(a)}-{say(b)}: los dos a la vista el {100 * (~np.isnan(X[:, :, 0, 0]).any(1)).mean():.0f}%", flush=True)
