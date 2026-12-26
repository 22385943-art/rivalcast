"""Baloncesto 3x3: qué hará cada jugador en el próximo segundo, con posiciones reales en metros.

La etiqueta la pone el futuro: hacia dónde se ha movido un segundo después, visto desde su relación con el aro.
Las cinco opciones se excluyen entre sí, así que los porcentajes suman 100.

    logit = red general (todos) + corrección del jugador, que parte de la de sus similares

Datos: TrackID3x3 (Yamada et al., CC BY 4.0), https://github.com/open-starlab/TrackID3x3. No se incluyen aquí.
"""
import re
from pathlib import Path

import numpy as np

FPS, AHEAD, STILL = 30, 30, 0.9                      # un segundo; moverse menos de 0,9 m es quedarse
BASKET = np.array([7.5, 1.575])                      # pista de 15 x 11 m, en metros
MOVES = ["stay", "attack", "open", "left", "right"]
MOVES_ES = ["Se queda", "Ataca el aro", "Se abre", "Se va a su izquierda", "Se va a su derecha"]
NM = len(MOVES)


class Possession:
    """Posiciones (T, 6, 2) en metros, dorsal y papel de cada jugador durante una posesión."""

    def __init__(self, game, xy, jersey, attack, first=0):
        self.game, self.xy, self.jersey, self.attack, self.first = game, xy, jersey, attack, first
        self.T = len(xy)


def load(folder):
    """Todas las posesiones de los partidos al aire libre, en orden."""
    out = []
    base = Path(folder) / "ground_truth/Outdoor/MOT/split_transformed"
    key = lambda p: [int(n) for n in re.findall(r"\d+", p.stem)]
    for f in sorted([*base.glob("check_ball/*.txt"), *base.glob("free_throw/*.txt")], key=key):
        rows = [r.split(",") for r in f.read_text().split()]
        ids = sorted({r[1] for r in rows}, key=int)
        who = {r[1]: r[4] for r in rows}
        if len(ids) != 6 or not all(re.fullmatch(r"[OD]\d+", w) for w in who.values()) or sum(w[0] == "O" for w in who.values()) != 3:
            continue
        T = max(int(r[0]) for r in rows)
        xy = np.full((T, 6, 2), np.nan)
        for r in rows:
            xy[int(r[0]) - 1, ids.index(r[1])] = float(r[2]) / 100, float(r[3]) / 100
        if np.isnan(xy).any(-1).mean() > 0.05 or T < 3 * FPS:
            continue
        for j in range(6):                            # huecos cortos: última posición conocida
            for d in range(2):
                c, bad = xy[:, j, d], np.isnan(xy[:, j, d])
                last = np.maximum.accumulate(np.where(bad, 0, np.arange(T)))
                xy[:, j, d] = np.where(np.isnan(c[last]), c[~bad][0], c[last])
        out.append(Possession(key(f)[0], xy, [int(who[i][1:]) for i in ids], np.array([who[i][0] == "O" for i in ids])))
    return out


def smooth(xy, tau=0.12):
    """Media exponencial: solo usa el pasado."""
    a, out = 1 - np.exp(-1 / (tau * FPS)), np.empty_like(xy)
    out[0] = xy[0]
    for t in range(1, len(xy)):
        out[t] = out[t - 1] + a * (xy[t] - out[t - 1])
    return out


def axes(p):
    """Eje hacia el aro y eje hacia la derecha del jugador cuando mira al aro.

    En estos datos, visto desde la cámara, x crece hacia la izquierda e y hacia la cámara.
    """
    f = BASKET - p
    f = f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-6)
    return f, np.stack([f[..., 1], -f[..., 0]], -1)


def context(pos, since=None):
    """(T, 6, D) con lo que se sabe en cada instante. Todo en el eje de cada jugador hacia el aro.

    `since`: segundos desde que empezó la posesión, si `pos` no arranca con ella.
    """
    P = smooth(pos.xy)
    lag = lambda n: np.concatenate([np.repeat(P[:1], n, 0), P[:-n]]) if n < len(P) else np.repeat(P[:1], len(P), 0)
    V, V1, V2 = (P - lag(6)) / .2, (P - lag(15)) / .5, (P - lag(30)) / 1.0
    f, r = axes(P)
    loc = lambda v, j: np.stack([(v * f[:, j]).sum(-1), (v * r[:, j]).sum(-1)], -1)
    T, out = pos.T, []
    dist = np.linalg.norm(P - BASKET, axis=-1)
    t = np.arange(T) / FPS if since is None else since
    for j in range(6):
        mates = [k for k in range(6) if k != j and pos.attack[k] == pos.attack[j]]
        rivals = [k for k in range(6) if pos.attack[k] != pos.attack[j]]
        cols = [dist[:, j], np.arctan2(P[:, j, 0] - BASKET[0], P[:, j, 1] - BASKET[1]), *loc(V[:, j], j).T, *loc(V1[:, j], j).T, *loc(V2[:, j], j).T,
                *loc(V[:, j] - V1[:, j], j).T, np.linalg.norm(V[:, j], axis=-1), np.full(T, float(pos.attack[j])), np.minimum(t, 20)]
        for group in (rivals, mates):
            d = np.stack([np.linalg.norm(P[:, k] - P[:, j], axis=-1) for k in group], 1)
            order = np.argsort(d, 1)
            G, GV = np.stack([P[:, k] for k in group], 1), np.stack([V[:, k] for k in group], 1)
            for n in range(len(group)):
                pick = order[:, n]
                a, b = np.arange(T), pick
                cols += [d[a, b], *loc(G[a, b] - P[:, j], j).T, *loc(GV[a, b], j).T, dist[a, np.array(group)[b]]]
        cols += [(dist[:, rivals] < 2.5).sum(1), (dist[:, mates] < 2.5).sum(1), P[:, j, 0], 15 - P[:, j, 0], 11 - P[:, j, 1]]
        out.append(np.stack(cols, 1))
    return np.stack(out, 1)


def moves(pos):
    """(T - 1 s, 6): qué hizo cada uno en el segundo siguiente."""
    P = smooth(pos.xy, 0.05)
    d = P[AHEAD:] - P[:-AHEAD]
    f, r = axes(P[:-AHEAD])
    to, side = (d * f).sum(-1), (d * r).sum(-1)
    y = np.where(np.abs(side) > np.abs(to), np.where(side > 0, 4, 3), np.where(to > 0, 1, 2))
    return np.where(np.linalg.norm(d, axis=-1) < STILL, 0, y)


def dataset(poss, step=6):
    X, Y, who, game, block, att = [], [], [], [], [], []
    for b, p in enumerate(poss):
        t = np.arange(FPS, p.T - AHEAD, step)
        if len(t) == 0:
            continue
        x, y = context(p), moves(p)
        for j in range(6):
            X.append(x[t, j]), Y.append(y[t, j])
            who += [p.jersey[j]] * len(t)
            game += [p.game] * len(t)
            block += [b] * len(t)
            att += [p.attack[j]] * len(t)
    return dict(X=np.concatenate(X).astype(np.float32), y=np.concatenate(Y), who=np.array(who), game=np.array(game), block=np.array(block), attack=np.array(att))


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def log_loss(y, P):
    return -np.log(np.maximum(P[np.arange(len(y)), y], 1e-6))


def _general(X, y, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=80,
                                          l2_regularization=5.0, random_state=seed).fit(X, y)


def _logits(m, X):
    out = np.full((len(X), NM), np.log(1e-4))
    out[:, m.classes_] = np.log(np.maximum(m.predict_proba(X), 1e-4))
    return out


def _phi(X):
    """Lo que puede distinguir a un jugador: papel, distancia al aro, velocidad y presión del defensor."""
    return np.stack([np.ones(len(X)), 2 * X[:, 11] - 1, (X[:, 0] - 4.5) / 2.5, X[:, 2] / 1.5, X[:, 3] / 1.5, np.clip((X[:, 13] - 1.8) / 1.5, -2, 2)], 1)


class CourtModel:
    OVERLAP = 5.0                                     # muestras cada 0,2 s con horizonte de 1 s

    def fit(self, D, kappa=None, share=None):
        """D: `dataset` de partidos anteriores. Las correcciones se aprenden con logits de partidos no vistos por la red."""
        games = np.unique(D["game"])
        folds = [games[k::min(4, len(games))] for k in range(min(4, len(games)))]
        L = np.zeros((len(D["y"]), NM))
        for g in folds:
            out = np.isin(D["game"], g)
            L[out] = _logits(_general(D["X"][~out], D["y"][~out]), D["X"][out])
        self.net = _general(D["X"], D["y"])
        self.players = sorted(set(D["who"]))
        self._learn(D, L)
        if kappa is None:                             # se eligen con los dos últimos partidos de entrenamiento
            last = np.isin(D["game"], games[-2:])
            sub = CourtModel()
            sub.net, sub.players = self.net, self.players
            sub._learn({k: v[~last] for k, v in D.items()}, L[~last])
            best = (9, None)
            for kp in (10, 30, 100, 300, 1000):
                for sh in (0, .5, 1):
                    sub.kappa, sub.share = kp, sh
                    e = log_loss(D["y"][last], sub._apply(L[last], D["X"][last], D["who"][last])).mean()
                    if e < best[0]:
                        best = (e, (kp, sh))
            kappa, share = best[1]
        self.kappa, self.share = kappa, share
        return self

    def _learn(self, D, L):
        self.ev, prof = {}, []
        for p in self.players:
            k = D["who"] == p
            F, P0, y = _phi(D["X"][k]), _softmax(L[k]), D["y"][k]
            H = np.stack([(F * (P0[:, [c]] * (1 - P0[:, [c]]))).T @ F for c in range(NM)]) / self.OVERLAP
            g = np.stack([F.T @ ((y == c) - P0[:, c]) for c in range(NM)]) / self.OVERLAP
            self.ev[p] = (H, g)
            a = D["attack"][k]
            fr = lambda m: (np.bincount(y[m], minlength=NM) + 4) / (m.sum() + 4 * NM)
            prof.append(np.concatenate([np.sqrt(fr(a)), np.sqrt(fr(~a)), [D["X"][k][a, 0].mean() / 6 if a.any() else .7, D["X"][k][:, 10].mean() / 3]]))
        S = np.stack(prof)
        self.profile = (S - S.mean(0)) / (S.std(0) + 1e-3)
        d = ((self.profile[:, None] - self.profile[None]) ** 2).mean(-1)
        self.near = np.exp(-d / (0.5 * np.median(d[d > 0]) + 1e-9)) if len(S) > 1 else np.ones((1, 1))

    def theta(self, p):
        """Corrección del jugador, y la matriz que mide cuánto de ella no viene de su propio juego."""
        n = 6
        if p not in self.players:
            return np.zeros((NM, n)), np.repeat(np.eye(n)[None], NM, 0)
        i, prior = self.players.index(p), np.zeros((NM, n))
        w = self.near[i].copy()
        w[i] = 0
        if self.share and w.sum() > 0:
            w /= w.sum()
            prior = self.share * sum(wk * np.stack([np.linalg.solve(self.ev[q][0][c] + self.kappa * np.eye(n), self.ev[q][1][c]) for c in range(NM)])
                                     for wk, q in zip(w, self.players) if wk > 1e-3)
        H, g = self.ev[p]
        cov = np.stack([np.linalg.inv(H[c] + self.kappa * np.eye(n)) for c in range(NM)])
        th = np.stack([cov[c] @ (g[c] + self.kappa * prior[c]) for c in range(NM)])
        return th, self.kappa * cov

    def _apply(self, L, X, who):
        Z, F = L.copy(), _phi(X)
        for p in np.unique(who):
            k = who == p
            Z[k] += F[k] @ self.theta(p)[0].T
        return _softmax(Z)

    def predict(self, X, who):
        return self._apply(_logits(self.net, X), X, who)

    def own_weight(self, X, p):
        F, K = _phi(X), self.theta(p)[1].mean(0)
        return 1 - np.einsum("ni,ij,nj->n", F, K, F) / (F ** 2).sum(1)

    def similar_to(self, p, n=2):
        i = self.players.index(p)
        return [self.players[k] for k in np.argsort(-self.near[i]) if k != i][:n]


def examine(D, n_test=5, seed=0):
    """Examen en orden: para cada uno de los últimos partidos se aprende solo de los anteriores."""
    from sklearn.linear_model import LogisticRegression
    games = np.unique(D["game"])
    rows = []
    for g in games[-n_test:]:
        tr, te = {k: v[D["game"] < g] for k, v in D.items()}, {k: v[D["game"] == g] for k, v in D.items()}
        m = CourtModel().fit(tr)
        usual = np.zeros((len(te["y"]), NM))
        key = lambda d: d["who"] * 2 + d["attack"]
        ktr, kte = key(tr), key(te)
        for k in np.unique(kte):
            a = tr["attack"] == (k % 2)
            allp = np.bincount(tr["y"][a], minlength=NM) / a.sum()
            c = np.bincount(tr["y"][ktr == k], minlength=NM)
            usual[kte == k] = (c + 50 * allp) / (c.sum() + 50)
        speed = [2, 3, 4, 5, 10, 11]
        inertia = LogisticRegression(max_iter=300).fit(tr["X"][:, speed], tr["y"]).predict_proba(te["X"][:, speed])
        L = _logits(m.net, te["X"])
        P = {"su costumbre": usual, "sigue la inercia": inertia, "red general": _softmax(L), "red, él y similares": m._apply(L, te["X"], te["who"])}
        rows.append(dict(y=te["y"], speed=te["X"][:, 10], block=te["block"], P=P, params=(m.kappa, m.share)))
    y, b = np.concatenate([r["y"] for r in rows]), np.concatenate([r["block"] for r in rows])
    out = {n: np.concatenate([r["P"][n] for r in rows]) for n in rows[0]["P"]}
    E = {n: log_loss(y, p) for n, p in out.items()}
    u, inv = np.unique(b, return_inverse=True)
    start = (np.concatenate([r["speed"] for r in rows]) < 0.4) & (y > 0)  # estaba quieto y se va a mover: lo difícil
    rng, per = np.random.default_rng(seed), {n: np.bincount(inv, e) for n, e in E.items()}
    ci = {}
    for n in out:
        if n != "red, él y similares":
            s = [(lambda k: 100 * (1 - per["red, él y similares"][k].sum() / per[n][k].sum()))(rng.integers(0, len(u), len(u))) for _ in range(1000)]
            ci[n] = (100 * (1 - E["red, él y similares"].mean() / E[n].mean()), *np.percentile(s, [2.5, 97.5]))
    return dict(n=len(y), posesiones=len(u), error={n: float(e.mean()) for n, e in E.items()},
                acierto={n: float((p.argmax(1) == y).mean()) for n, p in out.items()}, desde_parado={n: float((p[start][:, 1:].argmax(1) + 1 == y[start]).mean()) for n, p in out.items()},
                n_parado=int(start.sum()), mejora=ci, params=[r["params"] for r in rows], P=out, y=y)
