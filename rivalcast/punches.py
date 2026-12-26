"""Qué mano va a salir en el próximo segundo, aprendido de peleas de televisión leídas por `broadcast.py`. Nadie etiqueta nada.

1. Un golpe es una mano que sale hacia el rival y vuelve (`hits`). Se busca mirando antes y después: es la etiqueta.
2. El modelo mira solo el pasado y responde: nada, mano adelantada o mano atrasada, entre 0,2 y 1,2 segundos después.
3. Lo general (lo que hacen los demás en esa situación) se corrige con lo que el propio peleador lleva hecho en este combate.

Todo va en el eje entre los dos peleadores y en longitudes de tronco.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .strikes import canonical, smooth

FPS = 15
GAP, END, DELAY, STEP = 3, 18, 7, 3                  # fotogramas: antelación mínima y máxima, lo que tarda en saberse un golpe, muestreo
OWN = 3                                               # minutos de lo general que pesan como lo propio; elegido con los combates de 2011
NAMES = Path(__file__).resolve().parent.parent / "assets" / "dvids_names.json"
CLASSES = ["none", "lead", "rear"]
CLASSES_ES = ["Nada", "Mano adelantada", "Mano atrasada"]
SHOULDERS, WRISTS, HIPS, ANKLES = [5, 6], [9, 10], [11, 12], [15, 16]


def fill(X, cut, longest=4):
    """Tapa huecos cortos con lo último visto. Devuelve los puntos, qué fotogramas valen y dónde se empieza de cero."""
    X, T = np.array(X, float), len(X)
    seen = ~np.isnan(X[..., 0, 0])
    age = np.where(seen, 0, 99)
    for t in range(1, T):
        age[t] = np.where(seen[t], 0, np.where(cut[t], 99, age[t - 1] + 1))
        X[t][~seen[t]] = X[t - 1][~seen[t]]
    ok = (age <= longest).all(1)
    return np.nan_to_num(X), ok, np.array(cut, bool) | np.r_[True, ok[1:] & ~ok[:-1]]


def size(X, back=15):
    """(T, 2): longitud del tronco, mediana del último segundo."""
    trunk = np.linalg.norm(X[:, :, SHOULDERS, :2].mean(2) - X[:, :, HIPS, :2].mean(2), axis=-1)
    pad = np.concatenate([np.full((back - 1, 2), np.nan), trunk])
    view = np.lib.stride_tricks.sliding_window_view(pad, back, axis=0)
    gone = np.isnan(view).all(-1)
    out = np.full(trunk.shape, np.nan)
    out[~gone] = np.nanmedian(view[~gone], -1)
    return out


def reach(X):
    """(T, 2, 2): cuánto sale cada mano (izquierda, derecha) hacia el rival desde el pecho, en troncos; y distancia entre los dos.

    Desde el pecho y no desde su hombro: así cuenta también el giro de hombros.
    """
    S = size(X)
    chest = X[:, :, SHOULDERS, :2].mean(2)
    d = chest[:, ::-1] - chest
    D = np.linalg.norm(d, axis=-1)
    u = d / np.maximum(D, 1e-6)[..., None]
    e = ((X[:, :, WRISTS, :2] - chest[:, :, None]) * u[:, :, None]).sum(-1) / S[..., None]
    return np.where(X[:, :, WRISTS, 2] > 0.05, e, np.nan), D / S


def hits(X, cut, rise=0.45, top=0.75, span=5, low=0.3):
    """[(fotograma, peleador, mano 0 izq / 1 der, ¿a la cabeza?)]. Mira unas décimas antes y después; no se usa como dato, solo como etiqueta.

    `low`: cuánto puede quedar la mano por debajo de los hombros, en troncos. Más abajo casi siempre es una muñeca mal leída;
    a cambio se pierden los golpes lanzados desde muy abajo.
    """
    E, D = reach(X)
    drop = (X[:, :, WRISTS, 1] - X[:, :, SHOULDERS, 1].mean(2, keepdims=True)) / size(X)[..., None]
    out = []
    for j in (0, 1):
        for h in (0, 1):
            x = E[:, j, h]
            for t in np.flatnonzero((x > top) & (drop[:, j, h] < low)):
                a, b = x[max(t - span, 0):t], x[t + 1:t + span + 2]
                if not len(a) or len(b) < span or np.isnan(a).all() or np.isnan(b).all() or cut[max(t - span, 0):t + 3].any() or not D[t, j] < 3.2:
                    continue
                if x[t] < max(np.nanmax(a[-4:]) if not np.isnan(a[-4:]).all() else -9, np.nanmax(b[:4]) if not np.isnan(b[:4]).all() else -9):
                    continue
                if x[t] - np.nanmin(a) >= rise and x[t] - np.nanmin(b) >= 0.7 * rise:
                    r = X[t, 1 - j]
                    neck, hip = r[SHOULDERS, 1].mean(), r[HIPS, 1].mean()
                    out.append((int(t), j, h, bool(X[t, j, WRISTS[h], 1] < neck + 0.25 * (hip - neck))))
    out.sort()
    keep = []                                         # dos manos a la vez: la que más sale
    for e in out:
        if keep and any(k[1] == e[1] and e[0] - k[0] <= 2 for k in keep[-3:]):
            k = next(k for k in keep[-3:] if k[1] == e[1] and e[0] - k[0] <= 2)
            if E[e[0], e[1], e[2]] > E[k[0], k[1], k[2]]:
                keep[keep.index(k)] = e
        else:
            keep.append(e)
    return sorted(keep)


def lead_score(X, ok):
    """(2,): cuánto más adelante lleva cada uno el lado izquierdo, por hombros y pies. Negativo: zurdo."""
    S = size(X)
    chest = X[:, :, SHOULDERS, :2].mean(2)
    s = np.sign(chest[:, ::-1, 0] - chest[:, :, 0])
    out = np.zeros(2)
    for j in (0, 1):
        q = ok & (S[:, j] > 1e-3) & (np.abs(chest[:, 1 - j, 0] - chest[:, j, 0]) > 0.6 * S[:, j])
        if q.sum() > 5:
            out[j] = sum(np.median((X[q][:, j, k[0], 0] - X[q][:, j, k[1], 0]) * s[q, j] / S[q, j]) for k in (SHOULDERS, ANKLES))
    return out


def stances(readings):
    """{nombre: mano adelantada (0 izquierda, 1 derecha)}, con todos los asaltos de cada uno: es un rasgo fijo, como en su ficha.

    `readings`: [(X, cut, (nombre, nombre)), ...]
    """
    total = {}
    for X, cut, who in readings:
        Z, ok, _ = fill(X, cut)
        for name, v in zip(who, lead_score(Z, ok) * ok.sum()):
            total[name] = total.get(name, 0) + v
    return {name: int(v < 0) for name, v in total.items()}


@dataclass
class Round:
    """Un asalto leído. `who`: los dos nombres; `bout`: identificador del combate; `date`: para partir siempre en orden.

    `lead`: la mano adelantada de cada uno (`stances`). Si no se da, sale de este mismo asalto.
    """
    X: np.ndarray
    cut: np.ndarray
    at: np.ndarray
    who: tuple = ("", "")
    bout: str = ""
    date: str = ""
    lead: list = None
    events: list = field(default_factory=list)

    def __post_init__(self):
        Z, self.ok, self.jump = fill(self.X, self.cut)
        self.C = canonical(smooth(Z, self.jump))
        if self.lead is None:
            self.lead = [int(v < 0) for v in lead_score(Z, self.ok)]
        self.events = [(t, j, 1 if h == self.lead[j] else 2, up) for t, j, h, up in hits(self.X, self.cut)]


def load_bouts(folder):
    """{combate: [Round, ...]} en orden de fecha. Los nombres salen de `names.json` en la carpeta o de los que ya vienen para DVIDS."""
    folder, names = Path(folder), json.loads(NAMES.read_text(encoding="utf-8"))
    if (folder / "names.json").exists():
        names |= json.loads((folder / "names.json").read_text(encoding="utf-8"))
    raw = []
    for f in sorted(folder.glob("*.npz")):
        bout, z = f.stem.rsplit("_", 1)[0], np.load(f)
        raw.append((bout, tuple(names.get(bout, (f"{bout}/0", f"{bout}/1"))), z["X"], z["cut"], z["at"]))
    lead, out = stances([(X, cut, who) for _, who, X, cut, _ in raw]), {}
    for bout, who, X, cut, at in raw:
        out.setdefault(bout, []).append(Round(X, cut, at, who, bout, bout[:8], [lead[n] for n in who]))
    return out


def target(events, T):
    """(T, 2): la primera mano que sale entre GAP y END fotogramas después."""
    y = np.zeros((T, 2), int)
    for f, j, k, _ in sorted(events, reverse=True):
        y[max(f - END, 0):max(f - GAP + 1, 0), j] = k
    return y


def features(r):
    """(T, 2, D) con lo que se sabe en cada momento: postura de los dos, cómo cambia, y los golpes que ya se han visto acabar."""
    C, T, i = r.C, len(r.C), np.arange(len(r.C))
    S = np.zeros((T + DELAY, 2, 2))
    for f, j, k, _ in r.events:
        S[f + DELAY, j, k - 1] = 1
    S = S[:T]
    total = np.concatenate([np.zeros((1, 2, 2)), np.cumsum(S, 0)])
    past = [total[i + 1] - total[np.maximum(i + 1 - k, 0)] for k in (12, 30, 150, 600)]
    R = np.concatenate([np.minimum(past[0], 1), past[1], past[2] / 3, past[3] / 8], -1)
    start = np.maximum.accumulate(np.where(r.jump, i, 0))
    V = [C - C[np.maximum(i - k, start)] for k in (3, 9)]
    lead = np.tile(np.array(r.lead, float)[None, :, None], (T, 1, 1))
    return np.clip(np.concatenate([C, *V, R, R[:, ::-1], lead, lead[:, ::-1]], -1), -6, 6).astype(np.float32)


def usable(r):
    """Momentos que cuentan: se ve a los dos ahora y casi siempre durante el segundo que se pregunta."""
    ahead = np.concatenate([np.cumsum(r.ok[::-1])[::-1], np.zeros(END + 1)])
    seen = (ahead[:len(r.ok)] - ahead[END:END + len(r.ok)]) / END
    ok = r.ok & (seen > 0.85)
    ok[:8], ok[-END:] = False, False
    return np.flatnonzero(ok)[::STEP]


class PunchModel:
    """`own`: cuántos minutos de parecidos pesan lo mismo que lo propio (menos = se fía antes de lo propio). None: no usa lo propio."""

    def fit(self, rounds, own=None):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.own, self.memo = own, {}
        Q = [usable(r) for r in rounds]
        F = np.concatenate([features(r)[q].reshape(2 * len(q), -1) for r, q in zip(rounds, Q)])
        y = np.concatenate([target(r.events, len(r.C))[q].ravel() for r, q in zip(rounds, Q)])
        self.base = np.bincount(y, minlength=3) / len(y)
        self.linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.0005, max_iter=200)).fit(F, y)
        self.trees = HistGradientBoostingClassifier(max_iter=70, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=200, l2_regularization=50,
                                                    max_features=0.3, random_state=0).fit(F, y)
        up = [e[3] for r in rounds for e in r.events]
        self.head = (sum(up) + 1) / (len(up) + 2)
        self.past = {}                                # por peleador: lo visto y lo previsto en sus combates anteriores
        for r, q in zip(rounds, Q):
            y, P = target(r.events, len(r.C))[q], self.general(r)[q]
            for j, name in enumerate(r.who):
                o = self.past.setdefault(name, np.zeros((2, 3)))
                o += np.stack([np.eye(3)[y[:, j]].sum(0), P[:, j].sum(0)])
        return self

    def general(self, r):
        """Lo que haría cualquiera en esa situación."""
        if id(r) in self.memo:
            return self.memo[id(r)][1]
        F = features(r).reshape(2 * len(r.C), -1)
        L = (np.log(self.linear.predict_proba(F)) + np.log(self.trees.predict_proba(F))) / 2
        Q = np.exp(L - L.max(1, keepdims=True))
        self.memo[id(r)] = r, (Q / Q.sum(1, keepdims=True)).reshape(-1, 2, 3)
        return self.memo[id(r)][1]

    def predict(self, r, before=(), own="igual", history=False):
        """(T, 2, 3). Solo usa el pasado. `before`: asaltos anteriores del mismo combate.

        `history` añade sus combates anteriores. Está apagado porque en los de validación no mejoró: ver el README.
        """
        Q = self.general(r)
        own = self.own if own == "igual" else own
        if own is None:
            return Q
        k = own * 60 * FPS / STEP * self.base          # muestras generales que pesan como lo propio
        late = END + DELAY
        out = np.empty_like(Q)
        done = [(b, self.general(b), usable(b)) for b in before]
        q = np.zeros(len(r.C))
        q[usable(r)] = 1
        y = np.eye(3)[target(r.events, len(r.C))]
        for j, name in enumerate(r.who):
            seen, said = (self.past.get(name, np.zeros((2, 3))) if history else np.zeros((2, 3))).copy()
            for b, B, u in done:
                i = b.who.index(name)
                seen += np.eye(3)[target(b.events, len(b.C))[u, i]].sum(0)
                said += B[u, i].sum(0)
            lag = lambda a: np.concatenate([np.zeros((late, 3)), np.cumsum(a * q[:, None], 0)])[:len(Q)]
            f = (lag(y[:, j]) + seen + k) / (lag(Q[:, j]) + said + k)
            out[:, j] = Q[:, j] * f
        return out / out.sum(-1, keepdims=True)


def log_loss(y, P):
    return -np.log(np.maximum(np.take_along_axis(P, y[..., None], -1)[..., 0], 1e-6))


def exam(model, bouts, own="igual", history=False, seed=0):
    """Mejora frente a la frecuencia media en combates no estudiados, con intervalo por tramos de 10 segundos."""
    from sklearn.metrics import roc_auc_score
    Y, P, G = [], [], []
    for n, rounds in enumerate(bouts):
        for i, r in enumerate(rounds):
            q = usable(r)
            Y.append(target(r.events, len(r.C))[q]), P.append(model.predict(r, rounds[:i], own, history)[q])
            G.append(q // (10 * FPS) + 1000 * i + 100000 * n)
    Y, P, G = np.concatenate(Y), np.concatenate(P), np.unique(np.concatenate(G), return_inverse=True)[1]
    a, b = np.bincount(G, log_loss(Y, P).sum(1)), np.bincount(G, log_loss(Y, np.broadcast_to(model.base, P.shape)).sum(1))
    pick = np.random.default_rng(seed).integers(0, len(a), (1000, len(a)))
    y = Y.ravel()
    return dict(n=Y.size, golpes=sum(len(r.events) for b in bouts for r in b), mejora=100 * (1 - a.sum() / b.sum()),
                entre=np.percentile(100 * (1 - a[pick].sum(1) / b[pick].sum(1)), [2.5, 97.5]),
                orden=roc_auc_score(y > 0, 1 - P[..., 0].ravel()), Y=Y, P=P, error=a, medio=b)
