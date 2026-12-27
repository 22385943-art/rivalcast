"""Patadas medidas en laboratorio en 3D: con cuánta antelación se sabe cuál es, desde cualquier cámara.

Datos: «Optical motion capture dataset of selected techniques in beginner and advanced Kyokushin karate athletes»
(Szczęsna, Błaszczyszyn y Pawlyta, Scientific Data 2021, https://doi.org/10.6084/m9.figshare.c.4981073). 37 karatekas, archivos C3D a 250 Hz.
No se incluyen aquí. Son técnicas sueltas, no combate: sirven para reconocer una patada, no para saber cuándo la lanzará alguien.
"""
import re
from pathlib import Path

import numpy as np

FPS = 30
TECHNIQUES = {"S01": "Puño", "S02": "Frontal", "S03": "Circular baja", "S04": "Circular alta", "S05": "Giratoria"}
KICKS = ["S02", "S03", "S04", "S05"]
NAME = re.compile(r"(B\d{4}).*?(S0\d).*?(E0\d).*?(T\d+)", re.I)
MARKERS = {0: ("LFHD", "RFHD"), 1: ("LFHD",), 2: ("RFHD",), 3: ("LBHD",), 4: ("RBHD",), 5: ("LSHO",), 6: ("RSHO",), 7: ("LELB",), 8: ("RELB",),
           9: ("LWRA", "LWRB"), 10: ("RWRA", "RWRB"), 11: ("LASI", "LPSI"), 12: ("RASI", "RPSI"), 13: ("LKNE",), 14: ("RKNE",), 15: ("LANK",), 16: ("RANK",)}


def hip_joints(J, drop=0.195):
    """Los marcadores van en la cresta de la pelvis; un lector de vídeo marca la articulación, más abajo siguiendo el tronco.

    `drop`, en troncos: iguala la proporción entre pierna y tronco de la gente de pie en vídeo (1,46). Sin esto el laboratorio
    enseña alturas que en vídeo significan otra cosa.
    """
    J = J.copy()
    J[:, [11, 12]] -= drop * (J[:, [5, 6]].mean(1) - J[:, [11, 12]].mean(1))[:, None]
    return J


def joints(points, labels, rate):
    """{persona: (T, 17, 3)} en metros a 30 por segundo, con z hacia arriba. `points`: (3, marcadores, T) en milímetros."""
    P = np.where(np.abs(points).sum(0, keepdims=True) < 1e-6, np.nan, points)        # un marcador perdido se guarda como cero
    at, out = {}, {}
    for i, l in enumerate(labels):
        who, _, m = l.rpartition(":")
        at.setdefault(who, {})[m.upper()] = i
    t = np.arange(points.shape[2]) / rate
    new = np.arange(0, t[-1], 1 / FPS)
    for who, m in at.items():
        if not all(any(n in m for n in names) for names in MARKERS.values()):
            continue                                                                # la diana, por ejemplo
        J = np.empty((len(new), 17, 3))
        for k, names in MARKERS.items():
            one = [P[:, m[n]] for n in names if n in m]
            for c in range(3):
                q = np.stack([v[c] for v in one])
                seen = ~np.isnan(q).all(0)
                J[:, k, c] = np.interp(new, t[seen], np.nanmean(q[:, seen], 0)) / 1000 if seen.mean() > 0.6 else np.nan
        if not np.isnan(J).any():
            out[who] = hip_joints(J)
    return out


def read(path):
    import ezc3d
    c = ezc3d.c3d(str(path))
    return joints(c["data"]["points"][:3], c["parameters"]["POINT"]["LABELS"]["value"], float(c["parameters"]["POINT"]["RATE"]["value"][0]))


def forward(J, rival=None):
    """(2,): hacia dónde ataca, en el suelo. Hacia el rival si lo hay; si no, hacia donde mira la cadera en el primer medio segundo."""
    if rival is not None:
        f = (rival[:15, [11, 12], :2].mean(1) - J[:15, [11, 12], :2].mean(1)).mean(0)
    else:
        side = (J[:15, 12, :2] - J[:15, 11, :2]).mean(0)                           # de izquierda a derecha
        f = np.array([-side[1], side[0]])
    return f / np.linalg.norm(f)


def strikes(J, punch=False, apart=1.0):
    """[(fotograma, lado 0 izq / 1 der)] en que la mano o el pie llega más lejos. Uno por repetición."""
    if punch:
        far = np.linalg.norm(J[:, [9, 10], :2] - J[:, [11, 12], :2].mean(1, keepdims=True), axis=-1)
        reach, least = far.max(1), 0.5
    else:
        far = J[:, [15, 16], 2] - np.percentile(J[:, [15, 16], 2], 10)
        reach, least = np.where(far.max(1) > 0.25, np.linalg.norm(J[:, 15] - J[:, 16], axis=-1), 0), 0.4
    out, r = [], reach.copy()
    while r.max() > max((0.8 if punch else 0.6) * reach.max(), least):
        t = int(r.argmax())
        out.append((t, int(far[t].argmax())))
        r[max(t - int(apart * FPS), 0):t + int(apart * FPS) + 1] = 0
    return sorted(out)


def camera(J, yaw, pitch=0.1, noise=0.0, rng=None, f=None):
    """(T, 17, 2) como lo vería una cámara lejana girada `yaw` respecto a su costado: x hacia el rival, y hacia arriba, en troncos."""
    f = forward(J) if f is None else f
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ f
    x = J[..., :2] @ turn
    deep = J[..., :2] @ np.array([-turn[1], turn[0]])
    p = np.stack([x, J[..., 2] * np.cos(pitch) + deep * np.sin(pitch)], -1)
    hip, chest = p[:, [11, 12]].mean(1), p[:, [5, 6]].mean(1)
    trunk = np.median(np.linalg.norm(chest - hip, axis=-1)[:10])                   # solo con lo primero que se ve
    p = (p - hip[:, None]) / trunk
    if noise:
        p = p + rng.normal(0, noise, p.shape)
    return p * np.array([np.sign(np.cos(yaw)) or 1, 1])


def look(p, t, back=(0, 3, 6, 9)):
    """Lo que se sabe en el fotograma t: postura y cómo ha cambiado. Va primero la pierna que sube.

    Sin brazos: cada disciplina los lleva a una altura distinta y no dicen a dónde va la pierna.
    """
    q = np.stack([p[max(t - b, 0)] for b in back])
    leg = int(q[0, 16, 1] + 0.5 * q[0, 14, 1] > q[0, 15, 1] + 0.5 * q[0, 13, 1])
    arm = int(q[0, 6, 0] > q[0, 5, 0])
    q = q[:, [0] + [k + (v if s == 0 else 1 - v) for k, v in ((5, arm), (11, leg), (13, leg), (15, leg)) for s in (0, 1)]]
    return np.concatenate([q[0].ravel(), (q[:1] - q[1:]).ravel()])


def dataset(folder, codes=tuple(TECHNIQUES)):
    """[(persona, técnica, condición, puntos 3D alrededor del golpe, fotograma del golpe, lado, hacia dónde ataca)]

    La misma grabación guardada en las carpetas de los dos cuenta una vez.
    """
    out, had = [], set()
    for f in sorted(Path(folder).rglob("*.c3d")):
        m = NAME.search(f.name)
        if not m or m[2].upper() not in codes:
            continue
        code, two = m[2].upper(), read(f)
        if not two:
            continue
        name, other = m[1].upper(), [w for w in two if w.upper() != m[1].upper()]
        who = next((w for w in two if w.upper() == name), next(iter(two)))
        if m[3].upper() == "E04":                     # E04: el de la carpeta se defiende; golpea el otro
            if not other:
                continue
            who = other[0]
        found = strikes(two[who], code == "S01")
        J, rival = two[who], next((v for w, v in two.items() if w != who), None)
        key = (len(J), *np.round(J[len(J) // 2, 0], 4))
        if not found or key in had:
            continue
        had.add(key)
        for t, k in found:
            if t >= 36:
                a = t - 36
                out.append((who or m[1].upper(), codes.index(code), "rival" if rival is not None else "aire" if m[3].upper() == "E01" else "escudo",
                            J[a:t + 10], t - a, k, forward(J[a:], None if rival is None else rival[a:])))
    return out


def exam(data, before=(24, 18, 15, 12, 9, 6, 3, 0), yaws=(-0.7, 0.0, 0.7), noise=0.04, folds=6, seed=0):
    """Por antelación (fotogramas antes de la máxima extensión): aciertos y error en personas que no ha visto, con intervalo por personas."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    who, y = np.array([d[0] for d in data]), np.array([d[1] for d in data])
    people = rng.permutation(np.unique(who))
    fold = {p: i % folds for i, p in enumerate(people)}
    part, K, out = np.array([fold[w] for w in who]), y.max() + 1, {}
    seen = [[camera(d[3], v + rng.uniform(-0.3, 0.3), rng.uniform(0, 0.3), noise, rng, d[6]) for v in yaws] for d in data]
    for b in before:
        X = np.stack([np.stack([look(p, d[4] - b) for p in s]) for d, s in zip(data, seen)])
        P, B = np.zeros((len(y), K)), np.zeros((len(y), K))
        for f in range(folds):
            t = part != f
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=400)).fit(X[t].reshape(-1, X.shape[-1]), np.repeat(y[t], len(yaws)))
            P[~t] = m.predict_proba(X[~t][:, rng.integers(len(yaws))])
            B[~t] = np.bincount(y[t], minlength=K) / t.sum()
        i = np.arange(len(y))
        a, c = -np.log(np.maximum(P[i, y], 1e-6)), -np.log(B[i, y])
        hit = P.argmax(1) == y
        idx = [np.flatnonzero(who == p) for p in people]
        boot = [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(500)]
        out[b] = dict(n=len(y), personas=len(people), aciertos=hit.mean(), aciertos_entre=np.percentile([hit[q].mean() for q in boot], [2.5, 97.5]),
                      frecuencia=(B.argmax(1) == y).mean(), mejora=100 * (1 - a.sum() / c.sum()),
                      entre=np.percentile([100 * (1 - a[q].sum() / c[q].sum()) for q in boot], [2.5, 97.5]), P=P, y=y)
    return out
