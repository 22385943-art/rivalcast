"""Qué patada es: con qué pierna, de qué tipo y a qué altura. Medido cuando llega; y con qué probabilidad será cada una, antes.

El tipo se mide por lo que gira la cadera hacia el lado de la pierna que golpea: nada (recta: frontal, lateral, de corte o descendente), hacia delante (circular)
o de espaldas (giratoria). No depende de la cámara ni de la disciplina.
"""
from pathlib import Path

import numpy as np

from .habits import distance, near, pace, rate, soon_truth
from .kicks import AHEAD, Bout, logit

KINDS = ["Recta", "Circular", "Giratoria"]
FROM_LAB = {1: 0, 2: 1, 3: 1, 4: 2}              # frontal · circular baja y alta · giratoria


def load(folder):
    """{nombre: Bout} de lo que guarda la orden `bout`."""
    out = {}
    for f in sorted(Path(folder).glob("*.npz")):
        z = np.load(f)
        out[f.stem] = Bout(z["X"].astype(float), z["at"], z["M"].astype(float))
    return out


def turning(bout, t, j, back):
    """Grados que ha girado la cadera en 3D en los últimos `back` fotogramas, a derechas negativo. None si apenas se vio."""
    M = bout.M[max(t - back, 0):t + 1, j]
    seen = np.flatnonzero(~np.isnan(M[:, 0, 0]))
    if len(seen) < back / 2 or np.diff(np.r_[-1, seen, len(M)]).max() > 4:          # con un hueco largo no se sabe hacia qué lado giró
        return None
    M = M[seen]
    v = M[:, 12, :2] - M[:, 11, :2]
    v = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    return float(np.degrees(v[-1] - v[0]))


def kind_of(bout, t, j, leg):
    """Tipo de la patada que llega en `t` con la pierna `leg` (0 izquierda, 1 derecha), o None si no se vio el giro."""
    r = turning(bout, t, j, 24)
    if r is None:
        return None
    r = r if leg else -r
    return 2 if r < -150 else 1 if r > 45 else 0


def kicks_of(bout):
    """[dict]: cada patada medida del combate."""
    out = []
    for i, j, height, zone, lead in bout.events():
        leg = int(bout.foot[i, j].argmax())
        out.append(dict(i=i, t=float(bout.at[i]), j=j, height=height, zone=zone, lead=lead, leg=leg, kind=kind_of(bout, i, j, leg)))
    return out


def side_view(P, L, front):
    """Lo que se sabe en el último fotograma de `P` (n, 17, 2), con la pierna adelantada siempre primero. L: de `Bout.legs`."""
    order = [front, 1 - front]
    pose = [L[-1 - b][[2 + order[0], 4 + order[0], 2 + order[1], 4 + order[1]]] for b in (0, 3, 6)]
    chest = [(P[-1 - b, 5] + P[-1 - b, 6]) / 2 for b in (0, 3, 6)]
    gaze = [P[-1 - b, 0, 0] - c[0] for b, c in zip((0, 3, 6), chest)]                  # mira al rival, o le ha dado la espalda
    width = [P[-1 - b, 5, 0] - P[-1 - b, 6, 0] for b in (0, 6)]
    return np.concatenate([pose[0].ravel(), (pose[0] - pose[1]).ravel(), (pose[0] - pose[2]).ravel(), chest[0], chest[0] - chest[2], gaze, width])


def before(bout, t, j):
    """Características de `j` en `t`, o None si no se le ve bien. Solo mira hacia atrás."""
    if t < 24 or np.isnan(bout.P[t - 6:t + 1, j]).any():
        return None
    L = bout.legs(t, j)
    front = bout.front(t, j, L)
    return None if front is None else side_view(bout.P[t - 6:t + 1, j], L[-7:], front)


def lab_moments(data, seed=0, views=2, each=4):
    """De cada patada de laboratorio, varios instantes anteriores vistos por cámaras al azar: (X, pierna adelantada, tipo, zona)."""
    from .lab import camera
    rng, X, Y = np.random.default_rng(seed), [], []
    for _, k, _, J, t, leg, f in data:
        if k not in FROM_LAB:
            continue
        for _ in range(views):
            p = camera(J, rng.uniform(-1, 1), rng.uniform(0, .3), .04, rng, f)
            foot = p[t, 15 + leg, 1] + .15
            zone = 0 if foot < -.15 else 1 if foot < (p[t, 5, 1] + p[t, 6, 1]) / 2 else 2
            front = int(np.median(p[t - 24:t - 11, 15:17, 0], 0).argmax())
            for b in rng.choice(AHEAD, each, replace=False):
                now = p[t - b - 24:t - b + 1]
                if len(now) == 25:
                    X.append(side_view(now[-7:], now[-7:, 11:17], int(np.median(now[:13, 15:17, 0], 0).argmax()))), Y.append((front == leg, FROM_LAB[k], zone))
    return np.array(X), np.array(Y, int)


class Lab:
    """Lo que enseña el laboratorio: cuándo viene una patada y, por la postura, con qué pierna y de qué tipo."""

    def __init__(self, data):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from .kicks import train
        X, Y = lab_moments(data)
        fit = lambda y: HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=10,
                                                       max_features=.4, random_state=0).fit(X, y)
        self.coming, self.lead, self.kind = train(data), fit(Y[:, 0]), fit(Y[:, 1])

    def read(self, bout):
        """(aviso sin ajustar, señales (T, 2, 4)): pierna adelantada, giro llevado, y circular y giratoria frente a recta."""
        G, S = bout.coming(self.coming), np.full((len(bout.X), 2, 4), np.nan)
        for j in (0, 1):
            at = [(t, x) for t in range(len(bout.X)) for x in [before(bout, t, j)] if x is not None]
            if at:
                t, X = np.array([a[0] for a in at]), np.array([a[1] for a in at])
                k = np.log(np.clip(self.kind.predict_proba(X), 1e-3, 1))
                S[t, j] = np.c_[logit(self.lead.predict_proba(X)[:, 1]), [abs(turning(bout, u, j, 12) or 0) / 90 for u in t], k[:, 1] - k[:, 0], k[:, 2] - k[:, 0]]
        return G, S


def signs(bout, G):
    """(T, 2, 3): el arranque que ve el laboratorio y la distancia."""
    return np.concatenate([logit(G)[..., None], distance(bout)[:, None].repeat(2, 1)], -1)


def moved(p, by):
    return 1 / (1 + np.exp(-logit(p) - by))


class What:
    """Aprende de unos combates y dice, en otro, si viene una patada y cuál. `bouts`: [(Bout, lectura de `Lab.read`)]."""

    def __init__(self, bouts, own=8):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.own, g, y, F, lead, H, kind, zones, far, late = own, [], [], [], [], [], [], [], [], []
        for b, (G, S) in bouts:
            v, use = b.truth()
            use &= near(b)
            g.append(signs(b, G)[use]), y.append(v[use])
            v, use = soon_truth(b)
            far.append(distance(b)[:, None].repeat(2, 1)[use]), late.append(v[use])
            for k in kicks_of(b):
                zones.append(k["zone"])
                for q in range(1, AHEAD + 1):
                    s = S[k["i"] - q, k["j"]]
                    if np.isnan(s).any() or k["lead"] is None:
                        continue
                    F.append(s[:1]), lead.append(k["lead"])
                    if k["kind"] is not None:
                        H.append(s), kind.append(k["kind"])
        self.scale = make_pipeline(StandardScaler(), LogisticRegression()).fit(np.concatenate(g), np.concatenate(y))
        self.soon = make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(np.concatenate(far), np.concatenate(late))
        self.rate, self.mean_soon = rate([b for b, _ in bouts]), float(np.concatenate(late).mean())
        self.lead = LogisticRegression(C=.3).fit(np.array(F), lead)
        self.kind = LogisticRegression(C=.3, max_iter=1000).fit(np.array(H), kind)
        self.usual = (np.bincount(zones, minlength=3) + 1) / (len(zones) + 3)
        self.mean = float(np.concatenate(y).mean())

    def __call__(self, bout, reading):
        """dict de (T, 2, …): `coming` (en 0,4 s), `soon` (entre 0,4 y 1,2 s), `lead`, `kind` (3), `zone` (3) y `pace` (1 es lo normal).

        `zone` es la costumbre de todos corregida con lo que él lleva lanzado, y `coming` y `soon`, con cuánto patea.
        """
        G, S = reading
        ok, T = ~np.isnan(S).any(-1), len(G)
        seen, own = ~np.isnan(G), np.log(pace(bout, self.rate))
        out = dict(coming=np.full((T, 2), np.nan), soon=np.full((T, 2), np.nan), lead=np.full((T, 2), np.nan), kind=np.full((T, 2, 3), np.nan), zone=np.zeros((T, 2, 3)), pace=np.exp(own))
        out["coming"][seen] = moved(self.scale.predict_proba(signs(bout, G)[seen])[:, 1], own[seen])
        seen = ~np.isnan(bout.X[..., 0, 0])
        out["soon"][seen] = moved(self.soon.predict_proba(distance(bout)[:, None].repeat(2, 1)[seen])[:, 1], own[seen])
        out["lead"][ok] = self.lead.predict_proba(S[ok][:, :1])[:, 1]
        kinds = np.zeros((ok.sum(), 3))
        kinds[:, self.kind.classes_] = self.kind.predict_proba(S[ok])
        out["kind"][ok] = kinds
        for j in (0, 1):
            seen = np.zeros((T, 3))
            for k in kicks_of(bout):
                if k["j"] == j:
                    seen[k["i"] + 1:, k["zone"]] += 1
            out["zone"][:, j] = (seen + self.own * self.usual) / (seen.sum(1, keepdims=True) + self.own)
        return out


def compare(p, base, blocks=None, seed=0):
    """Cuánto menor es el error que con `base`, en %, con su intervalo. p, base: probabilidad que se dio a lo que pasó."""
    a, c = -np.log(np.clip(p, 1e-4, 1)), -np.log(np.clip(base, 1e-4, 1))
    b = np.arange(len(a)) if blocks is None else np.unique(blocks, return_inverse=True)[1]
    a, c = np.bincount(b, a), np.bincount(b, c)
    pick = np.random.default_rng(seed).integers(0, len(a), (2000, len(a)))
    return 100 * (1 - a.sum() / c.sum()), *np.percentile(100 * (1 - a[pick].sum(1) / c[pick].sum(1)), [2.5, 97.5])


def exam(bouts, readings, seconds=(.4, .3, .2, .1)):
    """Cada combate se predice con lo aprendido en los demás. Devuelve (aviso por combate, desglose por antelación, predicciones)."""
    from sklearn.metrics import roc_auc_score
    said, coming, rows = {}, {}, []
    for name, b in bouts.items():
        w = What([(bouts[o], readings[o]) for o in bouts if o != name])
        said[name] = s = w(b, readings[name])
        (y, use), P = b.truth(), s["coming"]
        use = use & near(b)                                          # sin descansos ni pausas: ahí acertar es gratis
        t = (np.arange(len(P)) // 60)[:, None].repeat(2, 1)[use]
        fair = lambda p: np.where(y[use], p, 1 - p)
        coming[name] = dict(patadas=len(kicks_of(b)), momentos=int(use.sum()), orden=roc_auc_score(y[use], P[use]),
                            mejora=compare(fair(P[use]), fair(np.full(use.sum(), w.mean)), t),
                            cumple=[(int(q.sum()), 100 * P[q].mean(), 100 * y[q].mean()) for lo, hi in ((0, .05), (.05, .2), (.2, .5), (.5, 1.01))
                                    for q in [use & (P >= lo) & (P < hi)] if q.any()])
        (y, use), P = soon_truth(b), s["soon"]
        t = (np.arange(len(P)) // 90)[:, None].repeat(2, 1)[use]
        fair = lambda p: np.where(y[use], p, 1 - p)
        coming[name]["pronto"] = dict(orden=roc_auc_score(y[use], P[use]), mejora=compare(fair(P[use]), fair(np.full(use.sum(), w.mean_soon)), t),
                                      partes=(fair(P[use]), fair(np.full(use.sum(), w.mean_soon)), t))
        base_lead = np.mean([k["lead"] for o in bouts if o != name for k in kicks_of(bouts[o]) if k["lead"] is not None])
        base_kind = np.bincount([k["kind"] for o in bouts if o != name for k in kicks_of(bouts[o]) if k["kind"] is not None], minlength=3) + 1.
        for k in kicks_of(b):
            for d in seconds:
                i = k["i"] - round(d * 30)
                rows.append((d, k["lead"], k["kind"], k["zone"], s["lead"][i, k["j"]], s["kind"][i, k["j"]], s["zone"][i, k["j"]], base_lead, base_kind / base_kind.sum(), w.usual))
    detail = {}
    for d in seconds:
        R, out = [r for r in rows if r[0] == d and not np.isnan(r[4])], {}
        L = [r for r in R if r[1] is not None]
        y, p, u = (np.array([float(r[c]) for r in L]) for c in (1, 4, 7))
        out["pierna"] = dict(n=len(L), aciertos=((p > .5) == (y > .5)).mean(), costumbre=max(y.mean(), 1 - y.mean()), mejora=compare(np.where(y > .5, p, 1 - p), np.where(y > .5, u, 1 - u)))
        for what, c, pc, uc in (("tipo", 2, 5, 8), ("altura", 3, 6, 9)):
            L = [r for r in R if r[c] is not None]
            y = np.array([r[c] for r in L])
            p, u, n = np.stack([r[pc] for r in L]), np.stack([r[uc] for r in L]), np.arange(len(L))
            out[what] = dict(n=len(L), aciertos=(p.argmax(1) == y).mean(), costumbre=np.bincount(y).max() / len(y), mejora=compare(p[n, y], u[n, y]))
        detail[d] = out
    return coming, detail, said
