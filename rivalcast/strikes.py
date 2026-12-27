"""Puño, patada o nada en el próximo segundo, aprendido de peleas profesionales reales (`skeletons.py`).

1. Un detector aprende cómo se ve un golpe en los combates anotados y busca golpes en los demás. Mira antes y después.
2. El modelo aprende qué hacía cada uno justo antes. Mira solo el pasado, y se le pregunta por golpes que llegan
   entre 0,3 y 1,3 segundos después, cuando el gesto todavía no ha empezado.
3. Lo previsto se corrige con el ritmo de ese combate, tanto más cuanto más se lleva visto.

Todo se mide en el eje entre los dos peleadores y en longitudes de tronco, nunca en la imagen.
"""
import numpy as np

from .skeletons import FIGHTS, KIND, load

FPS, GAP, END, DELAY, STEP = 30, 9, 39, 11, 3        # fotogramas: mínimo y máximo de antelación, retraso del detector, muestreo
CLASSES = ["none", "punch", "kick"]
CLASSES_ES = ["Nada", "Puño", "Patada"]
JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
DETECTOR_LAGS = (-10, -6, -3, 0, 3, 6, 10)
HAND, FOOT = 12, 24                                  # columnas de la mano y el pie adelantados en `canonical`


def smooth(X, jump):
    """Media que solo usa el pasado y se fía menos de los puntos dudosos."""
    Y = X.copy()
    for t in range(1, len(X)):
        if not jump[t]:
            w = np.clip(X[t, ..., 2:] * 1.6, 0.15, 1)
            Y[t, ..., :2] = Y[t - 1, ..., :2] + w * (X[t, ..., :2] - Y[t - 1, ..., :2])
    return Y


def canonical(X):
    """(T, 2, 52): cuerpo propio y del rival desde la cadera propia, con x hacia el rival. De cada par, primero el adelantado."""
    sh, hip = X[:, :, [5, 6], :2].mean(2), X[:, :, [11, 12], :2].mean(2)
    trunk = np.linalg.norm(sh - hip, axis=-1).mean(1)
    trunk = np.maximum(np.convolve(np.pad(trunk, (14, 0), "edge"), np.ones(15) / 15, "valid"), 1e-3)
    out = []
    for j in (0, 1):
        s = np.where(hip[:, 1 - j, 0] >= hip[:, j, 0], 1, -1)
        cols = [((X[:, k][:, JOINTS, :2] - hip[:, j][:, None]) / trunk[:, None, None] * np.stack([s, -np.ones(len(s))], 1)[:, None]) for k in (j, 1 - j)]
        f = [q[:, 0] for q in cols]
        for q in cols:
            for u in (1, 3, 5, 7, 9, 11):
                ahead = (q[:, u, 0] >= q[:, u + 1, 0])[:, None]
                f += [np.where(ahead, q[:, u], q[:, u + 1]), np.where(ahead, q[:, u + 1], q[:, u])]
        out.append(np.concatenate(f, 1))
    return np.clip(np.stack(out, 1), -8, 8).astype(np.float32)


def window(C, lags):
    i = np.arange(len(C))
    return np.concatenate([C[np.clip(i + k, 0, len(C) - 1)] for k in lags], -1)


def hitter(C, f, kind):
    """La anotación dice qué golpe y cuándo, no de quién: es de quien más estira la mano o más sube el pie."""
    c = C[max(f - 5, 0):f + 6]
    return int((c[:, :, HAND].max(0) if kind == "punch" else (c[:, :, FOOT] + 1.2 * c[:, :, FOOT + 1]).max(0)).argmax())


class Fight:
    def __init__(self, d):
        self.name, self.ok, self.dense = d["name"], d["ok"], d["dense"]
        self.C = canonical(smooth(d["X"], d["jump"]))
        self.events = [(f, hitter(self.C, f, KIND[k]), CLASSES.index(KIND[k])) for f, k, _ in d["notes"] if k in KIND and f < len(self.C)]


def load_all(folder):
    return {n: Fight(load(folder, n)) for n in FIGHTS}


class Detector:
    def fit(self, fights):
        from sklearn.ensemble import HistGradientBoostingClassifier
        XX, YY = [], []
        for g in fights:
            y, use = np.zeros((len(g.C), 2), int), np.repeat(g.ok[:, None], 2, 1)
            for f, j, k in g.events:                  # los fotogramas dudosos alrededor de un golpe no enseñan nada
                use[max(f - 7, 0):f + 8] = False
            for f, j, k in g.events:
                y[max(f - 2, 0):f + 3, j], use[max(f - 2, 0):f + 3, j] = k, True
            XX.append(window(g.C, DETECTOR_LAGS)[use]), YY.append(y[use])
        y = np.concatenate(YY)
        self.net = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5,
                                                  random_state=0).fit(np.concatenate(XX), y, sample_weight=np.where(y > 0, 8.0, 1.0))
        return self

    def __call__(self, C, ok):
        W = window(C, DETECTOR_LAGS)
        P = self.net.predict_proba(W.reshape(-1, W.shape[-1])).reshape(-1, 2, 3)
        P[~ok] = [1, 0, 0]
        return P


def peaks(P, threshold=0.5, gap=8):
    """[(fotograma, peleador, clase)] de los golpes encontrados."""
    out = []
    for j in (0, 1):
        p = P[:, j, 1:].max(-1).copy()
        while p.max() >= threshold:
            t = int(p.argmax())
            out.append((t, j, 1 + int(P[t, j, 1:].argmax())))
            p[max(t - gap, 0):t + gap + 1] = 0
    return sorted(out)


def target(events, T):
    """(T, 2): el primer golpe que le llega a cada fotograma entre GAP y END después."""
    y = np.zeros((T, 2), int)
    for f, j, k in sorted(events, reverse=True):
        y[max(f - END, 0):max(f - GAP + 1, 0), j] = k
    return y


def features(C, P):
    """(T, 2, D): postura de los dos, cómo ha cambiado y qué golpes acaba de haber. `P`: salida del detector, que se usa con su retraso."""
    T, i = len(C), np.arange(len(C))
    S = np.concatenate([np.zeros((DELAY, 2, 2)), P[..., 1:]])[:T]
    recent = [np.stack([S[max(t - k, 0):t + 1].max(0) for t in range(T)]) for k in (20, 75)]
    total = np.cumsum(S, 0)
    recent.append((total - np.concatenate([np.zeros((min(300, T), 2, 2)), total[:-300]])[:T]) / 5)
    R = np.concatenate(recent, -1)
    v = [C - C[np.maximum(i - k, 0)] for k in (6, 18)]
    return np.clip(np.concatenate([C, *v, R, R[:, ::-1]], -1), -6, 6).astype(np.float32)


class StrikeModel:
    """`fights`: con los anotados se enseña al detector; de todos se aprende a anticipar."""

    def fit(self, fights, kappa=60):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        dense = [g for g in fights if g.dense]
        self.detector = Detector().fit(dense)
        X, Y, Z = [], [], []
        for g in fights:
            others = [h for h in dense if h is not g]  # lo detectado en un combate nunca viene de haberlo estudiado
            P = (self.detector if not g.dense or not others else Detector().fit(others))(g.C, g.ok)
            y = target(g.events if g.dense else peaks(P), len(g.C))
            q = self.usable(g)
            X.append(features(g.C, P)[q].reshape(2 * len(q), -1)), Y.append(y[q].ravel()), Z.append(g.C[q][:, :, 2].ravel())
        X, y = np.concatenate(X), np.concatenate(Y)
        self.base, self.kappa = np.bincount(y, minlength=3) / len(y), kappa
        self.linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.0005, max_iter=150)).fit(X, y)
        self.trees = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=250, l2_regularization=50,
                                                    max_features=0.3, random_state=0).fit(X, y)
        z = np.concatenate(Z)[:, None]
        self.phi = lambda d: np.concatenate([d, d ** 2, np.minimum(d, 3)], 1)
        self.only_distance = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)).fit(self.phi(z), y)
        return self

    @staticmethod
    def usable(g):
        ok = g.ok.copy()
        ok[:30], ok[-END:] = False, False
        if g.dense:                                   # tras la última anotación no se sabe si dejó de haber golpes
            ok[max(e[0] for e in g.events) + 1:] = False
        return np.flatnonzero(ok)[::STEP]

    def predict(self, C, ok, kappa=None):
        """(T, 2, 3) con lo que puede llegar en el próximo segundo. Solo usa el pasado."""
        P = self.detector(C, ok)
        F = features(C, P).reshape(2 * len(C), -1)
        L = (np.log(self.linear.predict_proba(F)) + np.log(self.trees.predict_proba(F))) / 2
        Q = np.exp(L - L.max(1, keepdims=True))
        Q = (Q / Q.sum(1, keepdims=True)).reshape(-1, 2, 3)
        kappa = self.kappa if kappa is None else kappa
        return Q if not kappa else adapt(Q, target(peaks(P), len(C)), ok, kappa)


def adapt(Q, y, ok, kappa):
    """Corrige con el ritmo de este combate: golpes vistos frente a previstos hasta ahora. `kappa`: segundos que pesa lo general."""
    late = END + DELAY                                # un golpe no cuenta hasta que ha pasado y se ha detectado
    use = ok[:, None, None]
    lag = lambda a: np.concatenate([np.zeros((late, 3)), np.cumsum((a * use).sum(1), 0)])[:len(Q)]
    k = kappa * FPS * 2 * np.array([0.8, 0.1, 0.1])
    out = Q * ((lag(np.eye(3)[y]) + k) / (lag(Q) + k))[:, None]
    return out / out.sum(-1, keepdims=True)


def log_loss(y, P):
    return -np.log(np.maximum(P[np.arange(len(y)), y], 1e-6))


def judge(model, g, events, kappa=None, seed=0):
    """Nota en un combate no estudiado, con intervalo por tramos de 10 segundos."""
    from sklearn.metrics import roc_auc_score
    q = model.usable(g)
    y = target(events, len(g.C))[q].ravel()
    P = {"ritmo medio": np.tile(model.base, (len(y), 1)), "solo la distancia": model.only_distance.predict_proba(model.phi(g.C[q][:, :, 2].ravel()[:, None])),
         "modelo": model.predict(g.C, g.ok, kappa)[q].reshape(-1, 3)}
    _, block = np.unique(np.repeat(q, 2) // (10 * FPS), return_inverse=True)
    E = {k: np.bincount(block, log_loss(y, p)) for k, p in P.items()}
    pick = np.random.default_rng(seed).integers(0, block.max() + 1, (1000, block.max() + 1))
    gain = {}
    for k in ("ritmo medio", "solo la distancia"):
        s = 100 * (1 - E["modelo"][pick].sum(1) / E[k][pick].sum(1))
        gain[k] = (100 * (1 - E["modelo"].sum() / E[k].sum()), *np.percentile(s, [2.5, 97.5]))
    p = P["modelo"]
    return dict(n=len(y), golpes=len(events), mejora=gain, orden_golpe=roc_auc_score(y > 0, 1 - p[:, 0]), orden_patada=roc_auc_score(y == 2, p[:, 2]), y=y, P=p, E=E)


def forecast(model, px, t, height):
    """Porcentajes sobre un vídeo leído. `px`: (T, 2, 17, 3) en píxeles, NaN donde no se ve a alguien; `t`: segundos de cada fotograma.

    Devuelve (T, 2, 3), NaN mientras falte uno de los dos o haya menos de 0,6 segundos de historia. Cada fotograma usa solo los anteriores.
    """
    X, seen = np.array(px, float), ~np.isnan(px[..., 0, 0])
    X[..., :2] /= height
    for i in range(1, len(X)):
        X[i][~seen[i]] = X[i - 1][~seen[i]]           # tapado: donde se le vio por última vez
    first = int(np.argmax(np.logical_and.accumulate(~np.isnan(X[::-1, :, 0, 0]).any(1))[::-1]))
    X, t = X[first:], np.asarray(t, float)
    grid = np.arange(0, t[-1] - t[first] + 1e-6, 1 / FPS) + t[first]
    Z = np.stack([np.interp(grid, t[first:], c) for c in X.reshape(len(X), -1).T], 1).reshape(len(grid), 2, 17, 3)
    P = model.predict(canonical(smooth(Z, np.zeros(len(grid), bool))), np.ones(len(grid), bool))
    out = np.full((len(t), 2, 3), np.nan)
    out[first:] = P[np.searchsorted(grid, t[first:] + 1e-6) - 1]
    out[~seen.all(1) | (t < t[first] + 0.6)] = np.nan
    return out


def exam(fights):
    """Cada combate anotado a mano, como si fuera nuevo: se aprende de los otros cuatro."""
    for name, g in fights.items():
        if g.dense:
            yield name, judge(StrikeModel().fit([h for h in fights.values() if h is not g]), g, g.events)


KICKS = ["Leg Kick", "Body Kick", "High Kick"]
LAGS = {"medio segundo antes": (-30, -24, -18, -12), "durante la patada": (-9, -5, -2, 0, 2, 5, 9)}


def kick_targets(folder, seed=0):
    """¿Se sabe si una patada va a la pierna, al cuerpo o a la cabeza? Cada combate se examina aprendiendo de los otros cuatro.

    Devuelve por momento: patadas, mejora frente a la frecuencia de cada destino, intervalo, y aciertos del modelo y de la frecuencia.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    knee, name, y, X = 21, [], [], {k: [] for k in LAGS}
    for n in FIGHTS:
        d = load(folder, n)
        C = canonical(smooth(d["X"], d["jump"]))
        for f, label, _ in d["notes"]:
            if label not in KICKS or not 40 < f < len(C) - 15 or d["ok"][f - 12:f + 9].mean() <= 0.7:
                continue
            c = C[f - 6:f + 7]
            j = int((c[:, :, knee].max(0) + 0.5 * c[:, :, FOOT + 1].max(0)).argmax())     # quien más sube la pierna
            name.append(n), y.append(KICKS.index(label))
            for k, lags in LAGS.items():
                X[k].append(np.concatenate([C[f + g, j] for g in lags]))
    name, y, out = np.array(name), np.array(y), {}
    pick = np.random.default_rng(seed).integers(0, len(y), (2000, len(y)))
    for k in LAGS:
        x, P, B = np.stack(X[k]), np.zeros((len(y), 3)), np.zeros((len(y), 3))
        for n in np.unique(name):
            t = name != n
            m = make_pipeline(StandardScaler(), PCA(6, random_state=0), StandardScaler(), LogisticRegression(C=0.005, max_iter=500)).fit(x[t], y[t])
            P[~t], B[~t] = m.predict_proba(x[~t]), (np.bincount(y[t], minlength=3) + 1) / (t.sum() + 3)
        a, b = log_loss(y, P), log_loss(y, B)
        out[k] = dict(n=len(y), mejora=100 * (1 - a.sum() / b.sum()), entre=np.percentile(100 * (1 - a[pick].sum(1) / b[pick].sum(1)), [2.5, 97.5]),
                      aciertos=(P.argmax(1) == y).mean(), frecuencia=(B.argmax(1) == y).mean())
    return out
