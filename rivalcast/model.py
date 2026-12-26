"""Predicción que pondera tres fuentes: el propio peleador, los similares y la red general.

    logit p(acción | instante) = red(instante) + theta_peleador · phi(instante)

1. GENERAL. Una red aprende con todos los peleadores a anticipar el siguiente segundo.
   La etiqueta la pone el vídeo: lo que pasó después.
2. SIMILARES. Cada peleador tiene una corrección `theta` sobre la red. El punto de partida de uno
   es la media de las de quienes pelean como él, ponderada por parecido.
3. PROPIO. Su tape mueve esa corrección tanto como la evidencia permita: con poco tape se queda
   cerca de los similares; con mucho tape en situaciones parecidas a la actual, manda él.

`kappa` (cuánta evidencia propia hace falta), `rho` (cuánto se cree a los similares) y `tau`
(cómo de parecidos deben ser) y `trust` (cuánto alejarse de su frecuencia habitual) se eligen solos: los que mejor predicen peleas de validación.
"""
import itertools
import pickle
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .kinematics import I_DIST, I_HANDS

EPS = 1e-4
OVERLAP = 6.0     # muestras cada 1/6 s con horizonte de 1 s: unas 6 comparten respuesta


def log_loss(Y, P):
    P = np.clip(P, EPS, 1 - EPS)
    return -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean(0)


def style_profile(ms, fid):
    """Huella del peleador: qué hace, desde qué distancia y qué encadena después de qué."""
    NA, VARIANTS = ms[0].sport.n, ms[0].sport.variants
    counts, trans, resp, secs, geo = np.zeros(NA), np.zeros((NA, NA)), np.zeros((NA, NA)), 0.0, []
    var = [np.zeros(len(v)) for v in VARIANTS]
    for m in ms:
        for i in (0, 1):
            if m.fighters[i] != fid:
                continue
            secs += m.T / m.fps
            o = m.ordered(i)
            geo.append([m.dist.mean(), o[:, 2].mean(), o[:, 11].mean()])
            mine, opp = m.events[i], m.events[1 - i]
            for _, _, k, v in mine:
                counts[k] += 1
                var[k][v] += 1
            for src, M in ((mine, trans), (opp, resp)):
                for _, p, a, _ in src:
                    for o, _, b, _ in mine:
                        if p < o < p + 1.8 * m.fps:
                            M[a, b] += 1
    rate = np.log((counts + 1) / (secs / 60 + 1))
    share = lambda M: ((M + 2 * (counts + 1) / (counts + 1).sum()) / (M.sum(1, keepdims=True) + 2)).ravel()
    return np.concatenate([rate * 2, np.sqrt(share(trans)), np.sqrt(share(resp)), np.mean(geo, 0),
                           *[2 * np.sqrt((c + 0.5) / (c + 0.5).sum()) for c in var]])


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class RivalModel:
    def __init__(self, seed=0):
        self.seed = seed

    # ---------- red general ----------
    def fit(self, train, val, step=5, max_rows=110_000, verbose=True):
        self.sport = train[0].sport
        rng = np.random.default_rng(self.seed)
        X, Y = self._stack(train, step)
        pick = rng.permutation(len(X))[:max_rows]
        self.scaler = StandardScaler().fit(X[pick])
        self.net = MLPClassifier((64, 32), alpha=1.0, batch_size=512, learning_rate_init=5e-4,
                                 max_iter=1, warm_start=True, random_state=self.seed)
        Xv, Yv = self._stack(val, step * 3)
        Xs, best, state, wait = self.scaler.transform(X[pick]), 9.0, None, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for epoch in range(25):   # se para cuando deja de mejorar en peleas de validación
                self.net.fit(Xs, Y[pick])
                loss = log_loss(Yv, _sigmoid(self._forward(Xv)[1])).mean()
                if verbose:
                    print(f"  época {epoch + 1}: pérdida en validación {loss:.4f}", flush=True)
                if loss < best - 1e-5:
                    best, wait = loss, 0
                    state = ([w.copy() for w in self.net.coefs_], [b.copy() for b in self.net.intercepts_])
                else:
                    wait += 1
                    if wait == 3:
                        break
        self.net.coefs_, self.net.intercepts_ = state
        H = self._forward(X[pick])[0]
        self.pca = PCA(10, whiten=True, random_state=self.seed).fit(H)
        g = X[pick][:, I_HANDS + [I_DIST]]
        self.gmean, self.gstd = g.mean(0), g.std(0)
        self.learn_fighters(train, step)
        self._tune(val, step * 3, verbose)
        self._tune_variants(val, verbose)
        return self

    @staticmethod
    def _stack(ms, step):
        X = [m.X(i)[m.valid(step)] for m in ms for i in (0, 1)]
        Y = [m.Y(i)[m.valid(step)] for m in ms for i in (0, 1)]
        return np.concatenate(X), np.concatenate(Y)

    def _forward(self, X):
        a = self.scaler.transform(X).astype(np.float64)
        W, b = self.net.coefs_, self.net.intercepts_
        for j in range(len(W) - 1):
            a = np.maximum(a @ W[j] + b[j], 0)
        return a, a @ W[-1] + b[-1]

    def _encode(self, X):
        """phi: lo que resume el instante; y el logit de la red.

        sesgo · 10 componentes de la capa interna · historial reciente de ambos (16) ·
        manos y distancia (2) · historial propio x altura de manos (8)
        """
        h, logit = self._forward(X)
        g = (X[:, I_HANDS + [I_DIST]] - self.gmean) / self.gstd
        hands, dist = np.clip(-g[:, :2].mean(1), -2, 2), np.clip(g[:, 2], -3, 3)
        hist = 2 * X[:, -4 * self.sport.n:-2 * self.sport.n]
        return np.concatenate([np.ones((len(X), 1)), np.clip(self.pca.transform(h), -4, 4), hist,
                               hands[:, None], dist[:, None], hist[:, :self.sport.n] * hands[:, None]], 1), logit

    # ---------- correcciones por peleador ----------
    def learn_fighters(self, ms, step=5):
        """Resume el tape de cada peleador. Se puede repetir con tape nuevo sin reentrenar la red."""
        self.ids = sorted({f for m in ms for f in m.fighters})
        self.base, self.evidence, self.memory = {}, {}, {}
        for f in self.ids:
            P, L, Y, ref = [], [], [], []
            for m in ms:
                for i in (0, 1):
                    if m.fighters[i] == f:
                        idx = m.valid(step)
                        phi, logit = self._encode(m.X(i)[idx])
                        P.append(phi), L.append(logit), Y.append(m.Y(i)[idx])
                        ref += [(m.tape.order, int(t)) for t in idx]
            P, L, Y = np.concatenate(P), np.concatenate(L), np.concatenate(Y).astype(float)
            self.base[f] = Y.mean(0)
            self.memory[f] = (P.astype(np.float32), Y.astype(np.uint8), ref)
            self.evidence[f] = [self._laplace(P, L[:, a], Y[:, a]) for a in range(self.sport.n)]
        S = np.stack([style_profile(ms, f) for f in self.ids])
        S = (S - S.mean(0)) / (S.std(0) + 1e-3)
        D = ((S[:, None] - S[None]) ** 2).mean(-1)
        self.style_d = D / np.median(D[D > 0])
        self._learn_variants(ms)

    @staticmethod
    def _laplace(P, offset, y, ridge=8.0):
        """Ajuste propio y su información H: cuánto sabe el tape en cada dirección de phi.

        Los fotogramas vecinos cuentan casi lo mismo, así que la evidencia se divide por OVERLAP.
        """
        th = np.zeros(P.shape[1])
        for _ in range(6):
            p = _sigmoid(offset + P @ th)
            H = (P * (p * (1 - p))[:, None]).T @ P / OVERLAP
            th = th - np.linalg.solve(H + ridge * np.eye(len(th)), P.T @ (p - y) / OVERLAP + ridge * th)
        p = _sigmoid(offset + P @ th)
        H = (P * (p * (1 - p))[:, None]).T @ P / OVERLAP
        return th, H, H @ th + P.T @ (y - p) / OVERLAP

    def _posterior(self, j, a, kappa, rho, tau, trust=1.0):
        """theta final del peleador j para la acción a, matriz de duda restante y punto de partida."""
        w = np.exp(-self.style_d[j] / tau)
        w[j] = 0
        w /= w.sum() + 1e-9
        prior = rho * sum(wk * self.evidence[f][a][0] for wk, f in zip(w, self.ids))
        _, H, Hth = self.evidence[self.ids[j]][a]
        cov = np.linalg.inv(H + kappa * np.eye(len(prior)))
        return cov @ (Hth + kappa * prior), kappa * cov, prior

    def _base_logit(self, j):
        p = np.clip(self.base[self.ids[j]], 1e-3, .95)
        return np.log(p / (1 - p))

    def _tune(self, val, step, verbose):
        rows = []
        for m in val:
            for i in (0, 1):
                if m.fighters[i] in self.ids:
                    idx = m.valid(step)
                    rows.append((self.ids.index(m.fighters[i]), *self._encode(m.X(i)[idx]), m.Y(i)[idx]))
        Y = np.concatenate([r[3] for r in rows])
        B = np.concatenate([np.repeat(self._base_logit(j)[None], len(L), 0) for j, _, L, _ in rows])
        self.params = []
        for a in range(self.sport.n):        # cada acción tiene su propio reparto de confianza
            best = (9, None)
            for kappa, rho, tau in itertools.product((5, 15, 40, 120, 400, 1500), (0, .5, 1), (.05, .1, .25, .5)):
                Z = np.concatenate([L[:, a] + phi @ self._posterior(j, a, kappa, rho, tau)[0] for j, phi, L, _ in rows])
                for trust in (.25, .5, .7, .85, 1):
                    loss = log_loss(Y[:, a], _sigmoid(B[:, a] + trust * (Z - B[:, a])))
                    if loss < best[0]:
                        best = (loss, dict(kappa=float(kappa), rho=rho, tau=tau, trust=trust))
            self.params.append(best[1])
            if verbose:
                print(f"  {self.sport.families[a]}: {best[1]}")

    # ---------- variantes: qué patada, qué gancho ----------
    def _variant_events(self, ms):
        """Una fila por técnica lanzada: familia, peleador, situación 0,2 s antes de empezar y variante."""
        rows = []
        for m in ms:
            for i in (0, 1):
                ev = [e for e in m.events[i] if e[0] > 1.6 * m.fps]
                if not ev or m.fighters[i] not in self.ids:
                    continue
                t = np.array([e[0] - int(0.2 * m.fps) for e in ev])
                ctx = self._variant_context(m.X(i)[t])
                rows += [(e[2], self.ids.index(m.fighters[i]), c, e[3]) for e, c in zip(ev, ctx)]
        return rows

    def _variant_context(self, X):
        """Distancia, altura de las manos del rival, guardias iguales o cruzadas y qué acaba de pasar."""
        now = X[:, :46]
        c = np.concatenate([now[:, [44]] / 0.10, now[:, [24, 33]] / 0.08, now[:, [45]] * 1.5, 1.5 * X[:, -4 * self.sport.n:-2 * self.sport.n]], 1)
        return c

    def _learn_variants(self, ms):
        rows = self._variant_events(ms)
        self.vmem = []
        for a in range(self.sport.n):
            r = [x for x in rows if x[0] == a]
            nv = len(self.sport.variants[a])
            f = np.array([x[1] for x in r], int)
            c = np.array([x[2] for x in r]).reshape(len(r), -1)
            y = np.eye(nv)[[x[3] for x in r]] if r else np.zeros((0, nv))
            cnt = np.zeros((len(self.ids), nv))
            np.add.at(cnt, f, y)
            self.vmem.append((f, c, y, cnt))

    def _variant_probs(self, a, j, C, h, prior, tau):
        """P(variante | familia, situación): cada técnica pasada vota según lo parecida que fue la situación
        y lo parecido que es quien la lanzó. Sus propias técnicas pesan 1."""
        f, c, y, cnt = self.vmem[a]
        nv = y.shape[1]
        w = np.exp(-self.style_d[j] / tau) * 0.5
        w[j] = 1.0
        pool = cnt.sum(0) + 1.0
        sim = (w[:, None] * cnt).sum(0) + 4 * pool / pool.sum()
        q = sim / sim.sum()
        if nv == 1 or len(f) == 0:
            return np.repeat(q[None], len(C), 0)
        d = ((C[:, None] - c[None]) ** 2).mean(-1)
        W = np.exp(-d / h) * w[f][None]
        return (W @ y + prior * q) / (W.sum(1, keepdims=True) + prior)

    def _tune_variants(self, val, verbose):
        rows, self.vparams = self._variant_events(val), []
        for a in range(self.sport.n):
            r = [x for x in rows if x[0] == a]
            best = (99, dict(h=1.0, prior=5.0, tau=0.25))
            for h, prior, tau in itertools.product((.1, .3, 1, 3), (1, 3, 10, 30), (.1, .25, .5, 1)):
                if len(self.sport.variants[a]) == 1 or len(r) < 10:
                    break
                L = -np.mean([np.log(self._variant_probs(a, j, c[None], h, prior, tau)[0, v] + 1e-6) for _, j, c, v in r])
                if L < best[0]:
                    best = (L, dict(h=h, prior=prior, tau=tau))
            self.vparams.append(best[1])

    def predict_variants(self, m, i, frames):
        """Lista por familia de P(variante | esa familia) en cada fotograma."""
        C, j = self._variant_context(m.X(i)[frames]), self.ids.index(m.fighters[i])
        return [np.concatenate([self._variant_probs(a, j, C[k:k + 256], **self.vparams[a]) for k in range(0, len(C), 256)])
                for a in range(self.sport.n)]

    def usual_variants(self, fid):
        j = self.ids.index(fid)
        return [(mem[3][j] + 0.5) / (mem[3][j] + 0.5).sum() for mem in self.vmem]

    def evaluate_variants(self, test):
        """Acierto al decir qué variante será, frente a decir siempre la favorita del peleador."""
        out = {}
        for a in range(self.sport.n):
            r = [x for x in self._variant_events(test) if x[0] == a]
            if len(self.sport.variants[a]) == 1 or not r:
                continue
            cnt = self.vmem[a][3]
            P = np.stack([self._variant_probs(a, j, c[None], **self.vparams[a])[0] for _, j, c, _ in r])
            y = np.array([x[3] for x in r])
            B = np.stack([(cnt[j] + .5) / (cnt[j] + .5).sum() for _, j, _, _ in r])
            ll = lambda Q: float(-np.log(Q[np.arange(len(y)), y] + 1e-6).mean())
            out[self.sport.families[a]] = dict(n=len(y), acierto=round(float((P.argmax(1) == y).mean()), 3),
                                   acierto_favorita=round(float((B.argmax(1) == y).mean()), 3),
                                   perdida=round(ll(P), 3), perdida_favorita=round(ll(B), 3))
        return out

    # ---------- uso ----------
    def predict(self, m, i, frames):
        """Probabilidades (n, 5) y peso del tape propio (n, 5). El resto, 1 - peso, son los similares."""
        phi, logit = self._encode(m.X(i)[frames])
        P, own = np.empty((len(phi), self.sport.n)), np.empty((len(phi), self.sport.n))
        for a, q in enumerate(self.params):
            th, K, _ = self._posterior(self.ids.index(m.fighters[i]), a, **q)
            b = self._base_logit(self.ids.index(m.fighters[i]))[a]
            P[:, a] = _sigmoid(b + q["trust"] * (logit[:, a] + phi @ th - b))
            left = np.einsum("ni,ij,nj->n", phi, K, phi) / (phi ** 2).sum(1)   # duda que el tape propio no resuelve
            own[:, a] = 1 - left
        return P, own

    def similar_moments(self, m, i, t, k=5):
        """Los k momentos del propio peleador más parecidos a este: (pelea, fotograma, qué hizo después)."""
        P, Y, ref = self.memory[m.fighters[i]]
        phi = self._encode(m.X(i)[[t]])[0]
        out, seen = [], []
        for j in np.argsort(((P - phi) ** 2).sum(1)):
            o, fr = ref[j]
            if all(o != o2 or abs(fr - f2) > 2 * m.fps for o2, f2 in seen):
                seen.append((o, fr))
                out.append((o, fr, [self.sport.families[a] for a in np.flatnonzero(Y[j])]))
            if len(out) == k:
                return out
        return out

    def similar_to(self, fid, n=3):
        j = self.ids.index(fid)
        return [(self.ids[k], float(self.style_d[j, k])) for k in np.argsort(self.style_d[j]) if k != j][:n]

    def evaluate(self, test, step=5):
        """Pérdida logarítmica en peleas no vistas de cada fuente por separado y de la mezcla."""
        P, Y = {k: [] for k in ("frecuencia_habitual", "general", "general+similares", "solo_propio", "mezcla")}, []
        for m in test:
            idx = m.valid(step)
            for i in (0, 1):
                f = m.fighters[i]
                if f not in self.ids:
                    continue
                phi, L = self._encode(m.X(i)[idx])
                j = self.ids.index(f)
                post = [self._posterior(j, a, **q) for a, q in enumerate(self.params)]
                alone = [self._posterior(j, a, q["kappa"], 0, q["tau"]) for a, q in enumerate(self.params)]
                P["frecuencia_habitual"].append(np.repeat(self.base[f][None], len(idx), 0))
                P["general"].append(_sigmoid(L))
                P["general+similares"].append(_sigmoid(L + phi @ np.stack([q[2] for q in post], 1)))
                P["solo_propio"].append(_sigmoid(L + phi @ np.stack([q[0] for q in alone], 1)))
                b, g = self._base_logit(j), np.array([q["trust"] for q in self.params])
                P["mezcla"].append(_sigmoid(b + g * (L + phi @ np.stack([q[0] for q in post], 1) - b)))
                Y.append(m.Y(i)[idx])
        Y = np.concatenate(Y)
        return {k: log_loss(Y, np.concatenate(v)) for k, v in P.items()}, np.concatenate(P["mezcla"]), Y

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        """Un pickle ejecuta código al abrirse: carga solo modelos entrenados por vosotros."""
        with open(path, "rb") as f:
            return pickle.load(f)


def conditions(m, i):
    """Situaciones que se revisan por fotograma (causales): qué acaba de pasar y cómo están las manos."""
    from .kinematics import DETECT_DELAY, ema
    T, fps, c, NA = m.T, m.fps, {}, m.sport.n
    for who, evs in (("propio", m.events[i]), ("rival", m.events[1 - i])):
        for a in range(NA):
            mask = np.zeros(T, bool)
            for _, p, k, _ in evs:
                if k == a:
                    s = p + int(DETECT_DELAY * fps)
                    mask[s:s + int(1.2 * fps)] = True
            c[f"{who}:{a}"] = mask
    o = m.ordered(i)
    hands, hip = ema(o[:, [2, 11]].mean(1), fps, 0.1), ema(o[:, 18], fps, 0.1)
    low = (hands < np.median(hands) - 0.07) & (hip > 0.85 * np.median(hip))     # agachado no es guardia baja
    c["guardia"] = low
    for a in range(NA):
        c[f"propio:{a}+guardia"] = c[f"propio:{a}"] & low
    d = ema(m.dist, fps, 0.2)
    c["lejos"], c["cerca"] = d > np.quantile(d, .8), d < np.quantile(d, .2)
    return c


def discover_patterns(ms, fid, min_n=12):
    """Hábitos del peleador: qué situación multiplica qué técnica, con su muestra y su margen.

    Se prueban muchas situaciones, así que el margen es exigente (99%) para no contar casualidades.
    """
    NA, VARIANTS = ms[0].sport.n, ms[0].sport.variants
    acts, tot, n_all, vars_ = {}, np.zeros(NA), 0, {}
    for m in ms:
        for i in (0, 1):
            if m.fighters[i] != fid:
                continue
            Y, idx = m.Y(i), m.valid(int(m.fps // 6))
            tot += Y[idx].sum(0)
            n_all += len(idx)
            for name, mask in conditions(m, i).items():
                a = acts.setdefault(name, [np.zeros(NA), 0, 0])
                on = mask[idx]
                a[0] += Y[idx][on].sum(0)
                a[1] += on.sum()
                a[2] += int(np.sum(np.diff(mask.astype(int)) == 1))             # veces distintas, no fotogramas
                for o, _, k, v in m.events[i]:
                    if mask[max(0, o - int(0.2 * m.fps))]:
                        vars_.setdefault((name, k), np.zeros(len(VARIANTS[k])))[v] += 1
    base, out = tot / max(n_all, 1), []
    for name, (hit, n, runs) in acts.items():
        if runs < min_n or n == 0:
            continue
        p = hit / n
        for a in range(NA):
            se = np.sqrt(max(p[a] * (1 - p[a]), 1e-4) / runs)
            low = p[a] - 2.58 * se
            if low > base[a] * 1.1:
                cnt = vars_.get((name, a), np.zeros(len(VARIANTS[a])))
                out.append(dict(cond=name, action=a, variant=int(cnt.argmax()), variant_share=float(cnt.max() / max(cnt.sum(), 1)),
                                p=float(p[a]), low=float(low), high=float(min(1, p[a] + 2.58 * se)), base=float(base[a]),
                                n=runs, lift=float(p[a] / base[a])))
    return sorted(out, key=lambda d: -(d["low"] / d["base"]))


def describe(cond, sport):
    if cond in ("guardia", "lejos", "cerca"):
        return dict(guardia="Con las manos bajas", lejos="En larga distancia", cerca="En corta distancia")[cond]
    head, plus = (cond.split("+") + [None])[:2]
    who, a = head.split(":")
    name = sport.families[int(a)].lower()
    fem = name in ("patada", "rodilla")
    txt = f"Tras su {name}" if who == "propio" else f"Tras un{'a' if fem else ''} {name} del rival"
    return txt + (" con las manos bajas" if plus else "")
