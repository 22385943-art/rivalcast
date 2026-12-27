"""Ver venir una patada en vídeo real, aprendido de patadas medidas en 3D (`lab.py`), y desglosarla cuando llega.

1. En el laboratorio se aprende cómo empieza una patada, vista desde cualquier ángulo. Ese modelo no ha visto ningún combate.
2. En el vídeo, `broadcast.py` sigue a los dos y BlazePose afina cada cuerpo: el lector rápido pierde el pie cuando la pierna sube.
3. Antes del impacto: probabilidad de que llegue una patada en 0,4 segundos. Después: a qué altura fue y con qué pierna, medido en el rival.

Con qué pierna, de qué tipo y a qué altura será, en `kinds.py`.
"""
import numpy as np

from .lab import hip_joints, look
from .schema import LHIP, LSH, RHIP, RSH

FPS, AHEAD = 30, 12
ZONES = ["Pierna", "Cuerpo", "Cabeza"]
SIDE, HIP, ANKLES = [LSH, RSH], [LHIP, RHIP], [15, 16]


class Team:
    """Media de varios entrenamientos: con uno solo, el examen baila varios puntos según el azar."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, F):
        return np.mean([m.predict_proba(F) for m in self.models], 0)


def train(data, times=4):
    return Team([train_one(data, seed) for seed in range(times)])


def train_one(data, seed=0, views=2):
    """`data`: de `lab.dataset`. Aprende a distinguir una patada en marcha de estar en guardia o de lanzar un puño."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .lab import camera
    rng, X, y = np.random.default_rng(seed), [], []
    for _, kind, _, J, t, _, f in data:
        for _ in range(views):
            p = camera(J, rng.uniform(-1, 1), rng.uniform(0, .3), .05, rng, f)
            for b, v in ([(b, 1) for b in range(1, AHEAD, 2)] + [(b, 0) for b in (22, 25, 28)] if kind else [(b, 0) for b in (0, 4, 8, 12, 16, 24)]):
                X.append(look(p, t - b)), y.append(v)
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=10, max_features=.4,
                                          random_state=seed).fit(np.array(X), np.array(y))


def fine(video, X, at, width=1024):
    """Vuelve a mirar cada cuerpo con BlazePose. X (T, 2, 17, 3) en altos de imagen; NaN si no encaja con quien se seguía. Y lo mismo en 3D."""
    from .blaze import BlazePose
    from .broadcast import frames
    net, core = BlazePose("heavy", 2), SIDE + HIP
    trunk = np.linalg.norm(X[:, :, SIDE, :2].mean(2) - X[:, :, HIP, :2].mean(2), axis=-1)
    Y, M = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
    for i, (_, f) in enumerate(frames(video, FPS, at[0], at[-1] + .1, width)):
        if i >= len(X):
            break
        h = f.shape[0]
        for j in (0, 1):
            if np.isnan(X[i, j, 0, 0]):
                continue
            w, c, best = np.nanmedian(trunk[max(0, i - 30):i + 1, j]), X[i, j, HIP, :2].mean(0) * h, None
            for scale in (1.15, .95, 1.4):
                p = net.landmarks(f, net.roi_from(c, c + np.array([0, -1.9 * w * h]), scale), .3)
                if p is not None and np.linalg.norm(p.px[core, :2].mean(0) / h - X[i, j, core, :2].mean(0)) < .45 * w and (best is None or p.score > best.score):
                    best = p
                if best is not None and best.score > .9:
                    break
            if best is not None:
                Y[i, j], M[i, j] = best.px[:, :3] / (h, h, 1), best.m
    return Y, M


def right_colour(video, X, at, width=1024, need=.08):
    """Peto azul el primero, rojo el segundo: quita los momentos en que se siguió al árbitro o al rival. Devuelve X con NaN ahí, y si venían al revés."""
    import cv2
    from .broadcast import frames
    share = np.full((len(X), 2, 2), np.nan)
    for i, (_, f) in enumerate(frames(video, FPS, at[0], at[-1] + .1, width)):
        if i >= len(X):
            break
        L = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(int)
        h, w = f.shape[:2]
        for j in (0, 1):
            if np.isnan(X[i, j, 0, 0]):
                continue
            s, b = X[i, j, SIDE, :2].mean(0) * h, X[i, j, HIP, :2].mean(0) * h
            d = b - s
            q = np.array([s + u * d + v * np.array([-d[1], d[0]]) for u in np.linspace(.1, .85, 9) for v in np.linspace(-.26, .26, 7)])
            c = L[np.clip(q[:, 1], 0, h - 1).astype(int), np.clip(q[:, 0], 0, w - 1).astype(int), 1:]
            share[i, j] = (c[:, 1] < 116).mean(), (c[:, 0] > 148).mean()
    Y, swap = X.copy(), np.nanmean(share[:, 0, 0]) < np.nanmean(share[:, 1, 0])
    if swap:                                                                            # el azul era el segundo
        Y, share = Y[:, ::-1].copy(), share[:, ::-1]
    for j in (0, 1):
        own, other = (np.array([np.nanmedian(v) if not np.isnan(v).all() else np.nan for v in (share[max(0, t - 10):t + 1, j, k] for t in range(len(X)))]) for k in (j, 1 - j))
        Y[(own < need) | (other > 1.5 * own), j] = np.nan
    return Y, bool(swap)


def read_bout(video, start, end, threads=2):
    """(X, M, at) de un tramo con la cámara en movimiento: los sigue, afina cada cuerpo y quita los despistes. `start`, `end` en segundos."""
    from .broadcast import Fast, Uniforms, no_teleport, read_round
    net = Fast(threads)
    X, cut, at = read_round(video, start, end, Uniforms(video, [(start, end)], net, 90), net, FPS)
    X, M = fine(video, X.astype(float), at)
    X, swap = right_colour(video, X, at)
    return no_teleport(X, cut), M[:, ::-1] if swap else M, at


def held(A, longest=30):
    """Rellena cada hueco con lo último visto, como mucho un segundo después. Solo usa el pasado."""
    A, age = A.copy(), np.zeros(A.shape[1], int)
    for t in range(1, len(A)):
        for j in range(A.shape[1]):
            if np.isnan(A[t, j]).any():
                age[j] += 1
                if age[j] <= longest:
                    A[t, j] = A[t - 1, j]
            else:
                age[j] = 0
    return A


class Bout:
    """Un tramo leído, visto como lo ve el modelo: cada uno desde su cadera, en troncos, con x hacia el rival e y hacia arriba."""

    def __init__(self, X, at, M=None):
        """`M`: lo mismo en 3D, si se tiene; hace falta para saber el tipo de patada."""
        self.X, self.at, T = X, at, len(X)
        self.M = None if M is None else M[..., [0, 2, 1]] * [1, 1, -1]          # con z hacia arriba, como en el laboratorio
        hip, chest = X[:, :, HIP, :2].mean(2), X[:, :, SIDE, :2].mean(2)
        self.seen = held(hip)             # si alguien queda tapado, cuenta dónde estaba hace un momento
        now = np.linalg.norm(chest - hip, axis=-1)
        self.trunk = np.full((T, 2), np.nan)
        for t in range(T):
            v = now[max(0, t - 30):t + 1]
            for j in (0, 1):
                if not np.isnan(v[:, j]).all():
                    self.trunk[t, j] = np.nanmedian(v[:, j])
        side = np.sign(self.seen[:, ::-1, 0] - hip[..., 0])
        side = np.where(np.isnan(side) | (side == 0), 1, side)
        self.P = (X[..., :2] - hip[:, :, None]) / self.trunk[..., None, None] * np.stack([side, -np.ones_like(side)], -1)[:, :, None]
        self.gap = np.linalg.norm(self.seen[:, 0] - self.seen[:, 1], axis=-1) / held(self.trunk).mean(1)
        self.foot = np.where(X[:, :, ANKLES, 2] > .3, self.P[:, :, ANKLES, 1], -9)
        self.F = np.full((T, 2, 72), np.nan)
        for t in range(9, T):
            for j in (0, 1):
                if not np.isnan(self.P[t - 9:t + 1, j]).any():
                    p = self.P[t - 9:t + 1, j].copy()
                    p[:, 11:17] = self.legs(t, j, 9)
                    self.F[t, j] = look(p, 9)
        self.ok = ~np.isnan(self.F[..., 0])

    def legs(self, t, j, back=24):
        """(back + 1, 6, 2): caderas, rodillas y tobillos hasta `t`, cada pierna siempre en su sitio.

        El lector confunde a veces izquierda y derecha de un fotograma a otro. Se va hacia atrás desde `t` emparejando por cercanía.
        """
        out = np.full((back + 1, 6, 2), np.nan)
        last = None
        for k in range(back, -1, -1):
            u = t - back + k
            if u < 0 or np.isnan(self.P[u, j, 0, 0]):
                continue
            q = self.P[u, j, 11:17]
            if last is not None:
                r = q[[1, 0, 3, 2, 5, 4]]
                if np.linalg.norm(r[2:] - last[2:], axis=-1).sum() < np.linalg.norm(q[2:] - last[2:], axis=-1).sum():
                    q = r
            out[k] = last = q
        return out

    def front(self, t, j, L=None):
        """Qué pierna iba delante medio segundo antes de `t`, con los nombres que tienen en `t`. None si no se vio."""
        L = self.legs(t, j) if L is None else L
        x = L[:13, 4:, 0]
        x = x[~np.isnan(x[:, 0])]
        return int(np.median(x, 0).argmax()) if len(x) else None

    def events(self, least=-.4, clear=True):
        """[(fotograma, quién, altura del pie sobre su cadera, zona del rival, ¿pierna adelantada?)]. `clear`: separados y visto más de medio gesto."""
        out = []
        for j in (0, 1):
            s = np.nan_to_num(self.foot[:, j].max(1), nan=-9).copy()
            while s.max() > least:
                i = int(s.argmax())
                s[max(0, i - 15):i + 16] = -9
                if clear and not (i > 14 and (~np.isnan(self.P[i - 10:i + 1, j, 0, 0])).mean() > .5 and self.gap[i] > 1):
                    continue
                a = int(self.foot[i, j].argmax())
                if self.P[i, j, ANKLES[1 - a], 1] > -.8 or self.P[i, j, 13 + a, 1] < -.75:           # caído, o el pie sube sin la rodilla
                    continue
                if np.linalg.norm(self.P[i, j, 15 + a] - self.P[i, j, 11 + a]) < .8 and (self.foot[max(i - 6, 0):i + 7, j, a] > -.75).sum() < 3:
                    continue                                                                         # ni se estira ni dura: es una mala lectura
                body = self.X[max(i - 6, 0):i + 1, 1 - j]                        # el rival, o su propio cuerpo si llevaba rato tapado
                body = body[~np.isnan(body[:, 0, 0])]
                body = body[-1] if len(body) else self.X[i, j]
                y = self.X[i, j, ANKLES[a], 1] - .15 * self.trunk[i, j]              # golpea el pie, algo por encima del tobillo
                zone = 0 if y > body[HIP, 1].mean() + .15 * self.trunk[i, j] else 1 if y > body[SIDE, 1].mean() else 2
                front = self.front(i, j)
                out.append((i, j, float(self.foot[i, j, a]), zone, None if front is None else front == a))
        return sorted(out)

    def coming(self, model):
        """(T, 2): lo que dice el modelo de laboratorio, sin ajustar. Solo mira el pasado."""
        G = np.full(self.ok.shape, np.nan)
        G[self.ok] = model.predict_proba(self.F[self.ok])[:, 1]
        return G

    def truth(self):
        """(y, cuentan): si llega una patada clara en 0,4 s. No cuentan los agarres ni las piernas que se alzan sin ser patada clara."""
        T, K = len(self.X), self.events()
        y, use = np.zeros((T, 2), bool), self.ok & (self.gap > 1)[:, None]
        for i, j, *_ in K:
            y[max(0, i - AHEAD):i, j], use[i:i + 8, j] = True, False
        for j in (0, 1):
            for i in np.flatnonzero(self.foot[:, j].max(1) > -.6):
                if not any(abs(i - k[0]) < 16 and k[1] == j for k in K):
                    use[max(0, i - 12):i + 8, j] &= y[max(0, i - 12):i + 8, j]
        return y, use


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def scaled(c, G):
    out = np.full(G.shape, np.nan)
    ok = ~np.isnan(G)
    out[ok] = c.predict_proba(logit(G[ok])[:, None])[:, 1]
    return out
