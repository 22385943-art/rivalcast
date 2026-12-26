"""Modo automático: descubre los movimientos de cualquier duelo sin que nadie diga de qué deporte se trata.

1. Trocea el movimiento: cada arranque brusco del cuerpo respecto a sí mismo o al rival es un gesto.
2. Describe el gesto con su trayectoria 3D en el eje hacia el rival (no en la pantalla).
3. Agrupa los gestos que se parecen. Cuántos grupos hay lo deciden los datos.
Cada grupo pasa a ser una acción más para el modelo, igual que un jab. Los nombres describen lo que hace el cuerpo.
"""
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .kinematics import BODY, SIDE, Moments
from .schema import Sport

POINTS = np.linspace(-0.35, 0.25, 8)       # instantes del gesto que se comparan, en segundos desde el pico
USED = [k for k, n in enumerate(SIDE) if n != "reach"]


def _signals(m, i):
    o = np.concatenate([m.ordered(i)[:, [s * 9 + k for s in (0, 1) for k in USED]], m.body[:, i, :2], m.dist[:, None]], 1)
    w = max(5, int(round(0.2 * m.fps)) | 1)
    return savgol_filter(o, w, 2, axis=0)


def gestures(m, i, thr=None):
    """[(inicio, pico, descriptor)] de cada gesto."""
    S = _signals(m, i)
    v = np.abs(np.gradient(S, axis=0)) * m.fps
    rest = np.median(S, 0)
    away = np.sqrt(((S - rest) ** 2)[:, :16].sum(1))                     # cuánto se aparta de su postura de base
    speed = np.sqrt((v ** 2)[:, :16].sum(1))
    thr = thr or np.median(away) + 1.2 * np.median(np.abs(away - np.median(away)))
    out = []
    for p in find_peaks(away, height=thr, prominence=0.07, distance=int(0.25 * m.fps))[0]:
        o = p
        while o > max(0, p - int(0.6 * m.fps)) and away[o] > rest_level(away) + 0.25 * (away[p] - rest_level(away)):
            o -= 1
        t = np.clip(p + np.round(POINTS * m.fps).astype(int), 0, m.T - 1)
        if speed[o:p + 1].max(initial=0) > 0.5:
            out.append((int(o), int(p), (S[t] - rest).ravel()))
    return out


def rest_level(away):
    return np.median(away)


_PART = {"hand_f": ("la mano {s}", "adelante", "atrás"), "hand_o": ("la mano {s}", "hacia fuera", "cruzada"),
         "hand_u": ("la mano {s}", "arriba", "abajo"), "elbow_u": ("el codo {o}", "alto", "bajo"),
         "foot_f": ("la pierna {s}", "adelante", "atrás"), "foot_o": ("la pierna {s}", "abierta", "cruzada"),
         "foot_h": ("la pierna {s}", "alta", "baja"), "knee_u": ("la rodilla {s}", "alta", "baja")}


def _name(c):
    """Describe un grupo por las dos señales que más se apartan de la postura de base en el pico."""
    peak = c.reshape(len(POINTS), -1)[4]
    order, words, limb = np.argsort(-np.abs(peak)), [], None
    for k in order:
        if k < 16:
            s, sig = divmod(int(k), 8)
            part, up, down = _PART[SIDE[USED[sig]]]
            part = part.format(s=("delantera", "trasera")[s], o=("delantero", "trasero")[s])
            w = f"{part} {up if peak[k] > 0 else down}"
            limb = limb or f"{('lead', 'rear')[s]}_{'hand' if 'mano' in part or 'codo' in part else 'leg'}"
        elif k == 16:
            w = "la cadera " + ("alta" if peak[k] > 0 else "baja")
        elif k == 17:
            w = "el tronco " + ("adelante" if peak[k] > 0 else "atrás")
        else:
            w = "más lejos del rival" if peak[k] > 0 else "más cerca del rival"
        words.append(w)
        if len(words) == 2:
            break
    s = " y ".join(words)
    return s[0].upper() + s[1:], limb or "body"


class Vocabulary:
    """Catálogo de movimientos aprendido. `sport()` lo convierte en un deporte que el motor entiende."""

    def fit(self, tapes, kmin=4, kmax=24, seed=0, verbose=True):
        blank = Sport("blank", ["x"], [[("x", "x", "body")]], lambda m, i: [])
        G = []
        for t in tapes:
            m = Moments(t, blank)
            for i in (0, 1):
                G += [g[2] for g in gestures(m, i)]
        G = np.array(G)
        self.pca = PCA(min(14, G.shape[1]), random_state=seed).fit(G)
        Z = self.pca.transform(G)
        Z = Z[np.random.default_rng(seed).permutation(len(Z))[:6000]]
        best = None
        for k in range(kmin, kmax + 1, 2):
            g = GaussianMixture(k, covariance_type="full", reg_covar=2e-4, random_state=seed, n_init=1, max_iter=200).fit(Z)
            b = g.bic(Z)
            if best is None or b < best[0]:
                best = (b, g)
        self.gmm = best[1]
        lab = self.gmm.predict(self.pca.transform(G))
        self.count = np.bincount(lab, minlength=self.gmm.n_components)
        self.names, self.limbs = [], []
        for k in range(self.gmm.n_components):
            n, l = _name(G[lab == k].mean(0)) if self.count[k] else ("Sin uso", "body")
            while n in self.names:
                n += " (otra forma)"
            self.names.append(n), self.limbs.append(l)
        if verbose:
            print(f"{len(G)} gestos, {self.gmm.n_components} movimientos distintos")
        return self

    def detect(self, m, i):
        g = gestures(m, i)
        if not g:
            return []
        lab = self.gmm.predict(self.pca.transform(np.array([x[2] for x in g])))
        return [(o, p, int(k), 0) for (o, p, _), k in zip(g, lab)]

    def sport(self, name="auto"):
        return Sport(name, self.names, [[("only", n, l)] for n, l in zip(self.names, self.limbs)], self.detect)
