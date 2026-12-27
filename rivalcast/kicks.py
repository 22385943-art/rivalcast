"""Ver venir una patada en vídeo real, aprendido de patadas medidas en 3D (`lab.py`), y desglosarla cuando llega.

1. En el laboratorio se aprende cómo empieza una patada, vista desde cualquier ángulo. Ese modelo no ha visto ningún combate.
2. En el vídeo, `broadcast.py` sigue a los dos y BlazePose afina cada cuerpo: el lector rápido pierde el pie cuando la pierna sube.
3. Antes del impacto: probabilidad de que llegue una patada en 0,4 segundos. Después: a qué altura fue y con qué pierna, medido en el rival.

A dónde irá NO se da como porcentaje: en laboratorio se distingue, en el combate real examinado no.
"""
import numpy as np

from .lab import hip_joints, look
from .schema import LHIP, LSH, RHIP, RSH

FPS, AHEAD, BLOCK = 30, 12, 300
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
    """Vuelve a mirar cada cuerpo con BlazePose. X (T, 2, 17, 3) en altos de imagen; NaN si no encaja con quien se seguía."""
    from .blaze import BlazePose
    from .broadcast import frames
    net, core = BlazePose("heavy", 2), SIDE + HIP
    trunk = np.linalg.norm(X[:, :, SIDE, :2].mean(2) - X[:, :, HIP, :2].mean(2), axis=-1)
    Y = np.full(X.shape, np.nan)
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
                Y[i, j] = best.px[:, :3] / (h, h, 1)
    return Y


def right_colour(video, X, at, width=1024, need=.08):
    """Peto azul el primero, rojo el segundo: quita los momentos en que se siguió al árbitro o al rival. Devuelve X con NaN ahí."""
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
    Y = X.copy()
    if np.nanmean(share[:, 0, 0]) < np.nanmean(share[:, 1, 0]):                         # el azul era el segundo
        Y, share = Y[:, ::-1].copy(), share[:, ::-1]
    for j in (0, 1):
        own, other = (np.array([np.nanmedian(v) if not np.isnan(v).all() else np.nan for v in (share[max(0, t - 10):t + 1, j, k] for t in range(len(X)))]) for k in (j, 1 - j))
        Y[(own < need) | (other > 1.5 * own), j] = np.nan
    return Y


def read_bout(video, start, end, threads=2):
    """De un tramo de vídeo a `Bout`: los sigue, afina cada cuerpo y quita los despistes. `start`, `end` en segundos."""
    from .broadcast import Fast, Uniforms, no_teleport, read_round
    net = Fast(threads)
    X, cut, at = read_round(video, start, end, Uniforms(video, [(start, end)], net, 90), net, FPS)
    return Bout(no_teleport(right_colour(video, fine(video, X.astype(float), at), at), cut), at)


class Bout:
    """Un tramo leído, visto como lo ve el modelo: cada uno desde su cadera, en troncos, con x hacia el rival e y hacia arriba."""

    def __init__(self, X, at):
        self.X, self.at, T = X, at, len(X)
        hip, chest = X[:, :, HIP, :2].mean(2), X[:, :, SIDE, :2].mean(2)
        now = np.linalg.norm(chest - hip, axis=-1)
        self.trunk = np.full((T, 2), np.nan)
        for t in range(T):
            v = now[max(0, t - 30):t + 1]
            for j in (0, 1):
                if not np.isnan(v[:, j]).all():
                    self.trunk[t, j] = np.nanmedian(v[:, j])
        side = np.sign(hip[:, ::-1, 0] - hip[..., 0])
        side = np.where(np.isnan(side) | (side == 0), 1, side)
        self.P = (X[..., :2] - hip[:, :, None]) / self.trunk[..., None, None] * np.stack([side, -np.ones_like(side)], -1)[:, :, None]
        self.gap = np.linalg.norm(hip[:, 0] - hip[:, 1], axis=-1) / self.trunk.mean(1)
        self.foot = np.where(X[:, :, ANKLES, 2] > .3, self.P[:, :, ANKLES, 1], -9)
        self.F = np.full((T, 2, 72), np.nan)
        for t in range(9, T):
            for j in (0, 1):
                if not np.isnan(self.P[t - 9:t + 1, j]).any():
                    self.F[t, j] = look(self.P[:, j], t)
        self.ok = ~np.isnan(self.F[..., 0])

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
                body = self.X[i, 1 - j] if not np.isnan(self.X[i, 1 - j, 0, 0]) else self.X[i, j]
                y = self.X[i, j, ANKLES[a], 1] - .15 * self.trunk[i, j]              # golpea el pie, algo por encima del tobillo
                zone = 0 if y > body[HIP, 1].mean() else 1 if y > body[SIDE, 1].mean() else 2
                ahead = [self.P[u, j, ANKLES, 0] for u in range(max(i - 24, 0), i - 11) if not np.isnan(self.P[u, j, 0, 0])]
                out.append((i, j, float(self.foot[i, j, a]), zone, bool(np.median(ahead, 0).argmax() == a) if len(ahead) else None))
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


def fit_scale(G, y, use):
    """El laboratorio exagera: allí la mitad del tiempo hay patada. Dos números ajustan el porcentaje a la frecuencia de una pelea."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e3).fit(logit(G[use])[:, None], y[use])


def scaled(c, G):
    out = np.full(G.shape, np.nan)
    ok = ~np.isnan(G)
    out[ok] = c.predict_proba(logit(G[ok])[:, None])[:, 1]
    return out


def exam(bout, model, seed=0):
    """En un combate real. El ajuste se aprende en la primera mitad de las patadas y se examina en la segunda.

    `P`, para el vídeo: cada bloque de 10 segundos, ajustado con los demás. `cumple`: [(momentos, % dicho, % ocurrido)] por tramos de `P`.
    """
    from sklearn.metrics import roc_auc_score
    G, K, (y, use) = bout.coming(model), bout.events(), bout.truth()
    n = len(K) // 2
    half = (K[n - 1][0] + K[n][0]) // 2
    late = np.arange(len(G)) >= half
    Q, P = scaled(fit_scale(G, y, use & ~late[:, None]), G), np.full(G.shape, np.nan)
    block = np.arange(len(G)) // BLOCK
    for v in np.unique(block):
        P[block == v] = scaled(fit_scale(G, y, use & (block != v)[:, None]), G)[block == v]
    q, base = use & late[:, None], y[use & ~late[:, None]].mean()
    loss = lambda p, v: -np.log(np.clip(np.where(v, p, 1 - p), 1e-4, 1))
    b = (np.arange(len(G)) // 60)[:, None].repeat(2, 1)[q]
    a, c = np.bincount(b, loss(Q[q], y[q])), np.bincount(b, loss(np.full(q.sum(), base), y[q]))
    u = np.unique(b)
    pick = u[np.random.default_rng(seed).integers(0, len(u), (2000, len(u)))]
    quiet = use & ~y
    before = {}
    for d in (12, 10, 8, 6, 4, 2):
        v = np.array([G[i - d, j] for i, j, *_ in K])
        v = v[~np.isnan(v)]
        before[d / FPS] = roc_auc_score(np.r_[np.ones(len(v)), np.zeros(quiet.sum())], np.r_[v, G[quiet]])
    return dict(patadas=len(K), momentos=int(use.sum()), orden=roc_auc_score(y[use], G[use]), antes=before, segunda=len(K) - n, corte=float(bout.at[half]),
                mejora=100 * (1 - a.sum() / c.sum()), entre=np.percentile(100 * (1 - a[pick].sum(1) / c[pick].sum(1)), [2.5, 97.5]), P=P,
                cumple=[(int(s.sum()), 100 * P[s].mean(), 100 * y[s].mean()) for lo, hi in ((0, .05), (.05, .2), (.2, .5), (.5, 1.01)) for s in [use & (P >= lo) & (P < hi)] if s.any()])
