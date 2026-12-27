"""Lee peleas de televisión largas en un ordenador normal: encuentra los asaltos y sigue a los dos, sin ayuda.

1. Mira un fotograma por segundo y se queda con los tramos largos en que hay dos personas de cuerpo entero cerca.
2. Separa los combates por el tiempo que pasa entre unos tramos y otros.
3. En cada combate aprende cómo viste cada uno y lee 15 fotogramas por segundo, ampliando la zona donde están.

Es más rápido y menos fino que `pose.py`, que da puntos 3D. Los puntos son los mismos que en `skeletons.py`.
"""
import subprocess
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .blaze import MODELS
from .pose import group_people, look_of
from .schema import LEL, LHIP, LSH, LWR, REL, RHIP, RSH, RWR

READ_FPS, WIDTH = 15, 448


class Fast:
    """MoveNet a una sola escala: hasta seis personas en unos 70 ms."""

    def __init__(self, threads=1):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(MODELS / "movenet_multipose.onnx"), opt, providers=["CPUExecutionProvider"])

    def __call__(self, rgb, region=None, min_score=0.12):
        """(N, 17, 3) en píxeles de `rgb`, mirando solo `region` (x0, y0, x1, y1) si se da."""
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = (0, 0, w, h) if region is None else [int(v) for v in np.clip(region, 0, [w, h, w, h])]
        crop = rgb[y0:y1, x0:x1]
        k = min(WIDTH / crop.shape[1], 384 / crop.shape[0])
        small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        H, W = (int(np.ceil(v / 32) * 32) for v in small.shape[:2])
        x = np.zeros((1, H, W, 3), np.int32)
        x[0, :small.shape[0], :small.shape[1]] = small
        out = [p[:51].reshape(17, 3)[:, [1, 0, 2]] * (W / k, H / k, 1) + (x0, y0, 0) for p in self.net.run(None, {"input": x})[0][0] if p[55] >= min_score]
        kept = []
        for p in out:                                 # la red a veces repite a la misma persona
            if all(np.abs(p[:, :2] - q[:, :2]).mean() > 0.12 * height(q) for q in kept):
                kept.append(p)
        return np.array(kept).reshape(-1, 17, 3)


def height(p):
    """Alto del cuerpo estimado con el tronco, que no cambia al agacharse ni al levantar los brazos."""
    return 3.2 * np.linalg.norm(p[..., [LSH, RSH], :2].mean(-2) - p[..., [LHIP, RHIP], :2].mean(-2), axis=-1) + 1e-3


def size_of(path):
    s = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True).stdout.replace("\n", ",").split(",")
    return int(s[0]), int(s[1]), float(s[2])


def frames(path, fps, start=0, end=None, width=720):
    """(segundo, imagen RGB) a `fps` constantes."""
    w, h, _ = size_of(path)
    W, H = width, int(round(h * width / w / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path)] + (["-t", str(end - start)] if end else [])
    p = subprocess.Popen(cmd + ["-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    k = 0
    try:
        while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
            yield start + k / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            k += 1
    finally:                                          # también si quien pide deja de pedir
        p.kill()
        p.stdout.close()
        p.wait()


def facing(P, h_img):
    """¿Hay dos personas de pie, grandes, de tamaño parecido y a menos de cuerpo y medio una de otra?"""
    if len(P) < 2:
        return False
    H, c = height(P), P[..., 2]
    good = (H > 0.28 * h_img) & (c[:, [LSH, RSH]].mean(1) > 0.3) & (c[:, [LHIP, RHIP]].mean(1) > 0.3)
    hip = P[:, [LHIP, RHIP], :2].mean(1)
    return any(good[i] and good[j] and 0.55 < H[i] / H[j] < 1.8 and abs(hip[i] - hip[j])[0] < 1.5 * max(H[i], H[j]) and abs(hip[i] - hip[j])[1] < 0.5 * max(H[i], H[j])
               for i, j in combinations(range(len(P)), 2))


def find_rounds(live, gap=14, shortest=150, between_bouts=170):
    """[[(inicio, fin), ...] por combate], en segundos. `live`: por segundo, si se ve a dos enfrentados.

    Un asalto es un tramo largo en que casi siempre se les ve.
    """
    dense = np.convolve(live, np.ones(21) / 21, "same") > 0.42
    runs, t = [], 0
    while t < len(dense):
        if dense[t]:
            e = t
            while e < len(dense) and dense[e:e + gap].any():
                e += 1
            if e - t >= shortest:
                runs.append((t, e))
            t = e
        t += 1
    bouts = []
    for r in runs:
        if bouts and r[0] - bouts[-1][-1][1] < between_bouts:
            bouts[-1].append(r)
        else:
            bouts.append([r])
    return bouts


class Uniforms:
    """Cómo viste cada peleador. Se aprende mirando un combate entero antes de leerlo.

    Los peleadores se reconocen por lo que hacen, no por el color: tienen las manos en guardia y están uno frente a otro.
    Un árbitro lleva los brazos abajo. Cada peleador puede tener varios aspectos (de frente, de espaldas, con otra luz).
    """

    def __init__(self, path, rounds, net, samples=120):
        self.seen = self.sample(path, rounds, net, samples)
        self.choose(*self.seen)

    @staticmethod
    def sample(path, rounds, net, samples):
        total = sum(b - a for a, b in rounds)
        looks, frame, guard, where = [], [], [], []
        k = 0
        for a, b in rounds:
            for _, f in frames(path, samples / total, a, b):
                P = net(f)
                H = height(P)
                for p, h in zip(P, H):
                    if h > 0.6 * H.max() and p[[LSH, RSH, LHIP, RHIP], 2].mean() > 0.35:
                        up = [(p[e, 1] - p[w, 1]) / h for e, w in ((LEL, LWR), (REL, RWR)) if min(p[e, 2], p[w, 2]) > 0.2]
                        looks.append(look_of(f, p)), frame.append(k), guard.append(np.mean(up) > 0.02 if up else np.nan), where.append(p[[LHIP, RHIP], 0].mean() / h)
                k += 1
        return np.stack(looks), np.array(frame), np.array(guard, float), np.array(where), k

    def choose(self, F, frame, guard, where, k):
        lab = group_people(F, frame, 0.42)
        groups = []
        for c in np.unique(lab):
            i = np.flatnonzero(lab == c)
            m = F[i].mean(0)
            g = guard[i][~np.isnan(guard[i])]
            groups.append(dict(look=m / np.linalg.norm(m), at=dict(zip(frame[i], where[i])), n=len(i), guard=(g.sum() + 1) / (len(g) + 3)))
        groups.sort(key=lambda g: -g["n"])
        best = (0, None)
        for a, b in combinations([g for g in groups if g["n"] >= 0.08 * k], 2):
            both = set(a["at"]) & set(b["at"])
            if not both:
                continue
            near = np.median([abs(a["at"][t] - b["at"][t]) for t in both])
            s = np.sqrt(a["n"] * b["n"]) / k * (0.3 + len(both) / min(a["n"], b["n"])) * (a["guard"] * b["guard"]) ** 1.5 / (0.4 + near)
            if s > best[0]:
                best = s, (a, b)
        if best[1] is None:
            raise ValueError("No distingo a dos peleadores en este combate")
        sides = [[best[1][0]], [best[1][1]]]
        rest = [g for g in groups if g is not best[1][0] and g is not best[1][1]]
        for g in rest:                                # otro aspecto de uno de los dos: en guardia, visto con el otro y nunca con él
            if g["n"] < 3 or g["guard"] < 0.45:
                continue
            met = [sum(len(set(g["at"]) & set(o["at"])) for o in side) for side in sides]
            for i in (0, 1):
                if met[1 - i] >= 2 and met[i] <= 0.15 * met[1 - i]:
                    sides[i].append(g)
        self.look = [np.stack([g["look"] for g in side]) for side in sides]
        mine = [id(g) for side in sides for g in side]
        self.others = np.array([g["look"] for g in rest if id(g) not in mine and g["n"] >= 2 and g["guard"] < 0.4])
        self.info = [(g["n"], round(float(g["guard"]), 2), next((i for i in (0, 1) if any(g is o for o in sides[i])), "-")) for g in groups[:9]]

    def match(self, f, P, last=None):
        """Índice en P de cada peleador, o -1. `last`: dónde estaban, para desempatar cuando el color no basta."""
        if not len(P):
            return [-1, -1]
        H = height(P)
        L = np.stack([look_of(f, p) for p in P])
        other = (L @ self.others.T).max(1) if len(self.others) else np.zeros(len(P))
        C = np.full((2, len(P) + 2), 0.75)
        for i in (0, 1):
            like = (L @ self.look[i].T).max(1)
            C[i, :len(P)] = 1 - like + 1.5 * np.maximum(other - like, 0) + 0.8 * (H < 0.6 * H.max()) + 0.8 * (P[:, [LSH, RSH, LHIP, RHIP], 2].mean(1) < 0.2)
            if last is not None and not np.isnan(last[i, 0, 0]):
                C[i, :len(P)] += 0.35 * np.minimum(np.abs(P[..., :2] - last[i, :, :2]).mean((1, 2)) / H, 1)
        # se eligen como pareja: entre dos parecidos gana el que está junto al otro peleador y con las manos en guardia
        hip, up = P[:, [LHIP, RHIP], :2].mean(1), np.zeros(len(P))
        for e, w in ((LEL, LWR), (REL, RWR)):
            up += (P[:, w, 1] > P[:, e, 1] + 0.05 * H) & (P[:, w, 2] > 0.3)       # mano colgando
        C[:, :len(P)] += 0.18 * up
        best = (np.inf, (-1, -1))
        for a in range(len(P) + 1):
            for b in range(len(P) + 1):
                one, two = a < len(P), b < len(P)
                if one and two and a == b:
                    continue
                c = C[0, a] + C[1, b]
                if one and two:
                    c += 0.35 * max(np.linalg.norm(hip[a] - hip[b]) / max(H[a], H[b]) - 1.0, 0)
                if c < best[0]:
                    best = c, (a if one else -1, b if two else -1)
        return list(best[1])


def no_teleport(X, cut, patience=20):
    """Quita a quien aparece donde no ha podido llegar: casi siempre es el árbitro. Solo mira hacia atrás; pasado un rato, acepta."""
    X = X.copy()
    for j in (0, 1):
        last, age = None, 0
        for t in range(len(X)):
            if cut[t]:
                last = None
            if np.isnan(X[t, j, 0, 0]):
                age += 1
                continue
            hip, tall = X[t, j, [LHIP, RHIP], :2].mean(0), height(X[t, j][None])[0]
            if last is not None and age < patience and np.linalg.norm(hip - last[0]) > (0.35 + 0.1 * age) * max(tall, last[1]):
                X[t, j] = np.nan
                age += 1
            else:
                last, age = (hip, tall), 0
    return X


def read_round(path, start, end, uniforms, net, fps=READ_FPS):
    """Puntos (T, 2, 17, 3) en unidades de alto de imagen, NaN si no se ve; qué fotogramas siguen a un corte de plano; y su segundo."""
    X, cut, at, last, prev, alone = [], [], [], None, None, 0
    for t, f in frames(path, fps, start, end):
        h, w = f.shape[:2]
        tiny = cv2.resize(f, (48, 27), interpolation=cv2.INTER_AREA).astype(np.int16)
        jump = prev is not None and np.abs(tiny - prev).mean() > 26
        prev = tiny
        region = None
        if jump:
            last = None
        if last is not None and not np.isnan(last).any():
            q = last[..., :2].reshape(-1, 2)
            (x0, y0), (x1, y1) = q.min(0), q.max(0)
            m = 0.35 * height(last).max()
            cx, half = (x0 + x1) / 2, max((x1 - x0) / 2 + m, 0.62 * (y1 - y0 + 2 * m))
            region = (cx - half, y0 - m, cx + half, y1 + m)
        P = net(f, region)
        m = uniforms.match(f, P, last)
        alone = alone + 1 if min(m) < 0 else 0
        if alone % 5 == 1 and region is not None:     # falta uno en la zona ampliada: de vez en cuando se mira la imagen entera
            Q = net(f)
            n = uniforms.match(f, Q, last)
            if sum(v >= 0 for v in n) > sum(v >= 0 for v in m):
                P, m = Q, n
        now = np.full((2, 17, 3), np.nan)
        for i in (0, 1):
            if m[i] >= 0:
                now[i] = P[m[i]]
        last = now if last is None else np.where(np.isnan(now), last, now)
        X.append(now / (h, h, 1)), cut.append(jump), at.append(t)
    return np.array(X, np.float32), np.array(cut), np.array(at)


def read_video(path, out, threads=2):
    """Lee un programa entero y guarda un archivo por asalto: `<vídeo>_<combate>_<asalto>.npz`. Si se corta, sigue donde iba."""
    path, out, net = Path(path), Path(out), Fast(threads)
    out.mkdir(exist_ok=True)
    live = [facing(net(f), f.shape[0]) for _, f in frames(path, 1)]
    bouts = find_rounds(np.array(live, float))
    if not bouts:
        raise SystemExit("No encuentro ningún asalto en este vídeo")
    clock = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
    for k, rounds in enumerate(bouts):
        print(f"Combate {k}: " + ", ".join(f"{clock(a)}-{clock(b)}" for a, b in rounds), flush=True)
        todo = [(i, r) for i, r in enumerate(rounds) if not (out / f"{path.stem}_{k}_{i}.npz").exists()]
        if not todo:
            continue
        uniforms = Uniforms(path, rounds, net)
        for i, (a, b) in todo:
            X, cut, at = read_round(path, a, b, uniforms, net)
            both = ~np.isnan(X[:, :, 0, 0]).any(1)
            np.savez_compressed(out / f"{path.stem}_{k}_{i}.npz", X=X, cut=cut, at=at)
            print(f"  asalto {i}: los dos a la vista el {100 * both.mean():.0f}% del tiempo", flush=True)
