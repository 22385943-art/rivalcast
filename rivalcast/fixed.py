"""Lee un combate de taekwondo grabado con cámara fija: peto azul y peto rojo, a 30 imágenes por segundo.

YOLOX encuentra a la gente unas veces por segundo; entre medias BlazePose sigue a cada uno desde donde estaba. Cada lectura se
comprueba en la imagen: el color del pecho dice quién es y el pantalón blanco descarta al árbitro. Solo mira hacia atrás.
"""
import cv2
import numpy as np

from .blaze import BlazePose
from .broadcast import frames
from .kicks import FPS, HIP, SIDE

LOOK, WIDTH = 6, 1024                 # cada cuántos fotogramas se busca de nuevo a la gente


def blue(c):
    return c[..., 2] < 112


def red(c):
    return (c[..., 1] > 146) & (c[..., 2] > 112)                    # un azul muy vivo también sube este canal


def pale(c):
    return (c[..., 0] > 105) & (np.abs(c[..., 1:] - 128).max(-1) < 20)


def pick(lab, p):
    h, w = lab.shape[:2]
    return lab[np.clip(p[:, 1], 0, h - 1).astype(int), np.clip(p[:, 0], 0, w - 1).astype(int)].astype(int)


DISC = np.array([(x, y) for x in np.linspace(-1, 1, 7) for y in np.linspace(-1, 1, 7) if x * x + y * y <= 1])


def colours(lab, q):
    """Pecho (azul, rojo), casco (azul, rojo) y pantalón blanco, de 0 a 1. `q`: puntos (17, 3) en píxeles."""
    s, b = q[SIDE, :2].mean(0), q[HIP, :2].mean(0)
    d = b - s
    chest = pick(lab, np.array([s + u * d + v * np.array([-d[1], d[0]]) for u in np.linspace(.1, .85, 9) for v in np.linspace(-.26, .26, 7)]))
    head = pick(lab, q[:5, :2].mean(0) + (0, -.12 * np.linalg.norm(d)) + DISC * .17 * np.linalg.norm(d))
    legs = pick(lab, np.concatenate([q[HIP, :2] * (1 - u) + q[[13, 14], :2] * u for u in (.5, .75, 1)] + [q[[13, 14], :2] * .5 + q[[15, 16], :2] * .5]))
    return np.array([blue(chest).mean(), red(chest).mean()]), np.array([blue(head).mean(), red(head).mean()]), pale(legs).mean()


def find_mat(video, start, end, shots=40):
    """Por columna, la fila donde empieza el tapiz (y el alto si no lo hay), de la imagen sin nadie: la mediana de muchos instantes."""
    seen = [f for _, f in frames(video, shots / (end - start), start, end, WIDTH)]
    back = cv2.cvtColor(np.median(seen, 0).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(int)
    h, w = back.shape[:2]
    low = back[int(.6 * h):int(.9 * h), int(.2 * w):int(.8 * w), 1:].reshape(-1, 2)
    main = np.median(low, 0)                                                         # el color que más ocupa abajo
    mask = (np.abs(back[..., 1:] - main).max(-1) < 22).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    big = label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return np.where(big.any(0), big.argmax(0), h)


class Pair:
    """Sigue al azul (0) y al rojo (1)."""

    def __init__(self, mat, threads=1):
        from .team import Detector
        self.pose, self.find = BlazePose("heavy", threads), Detector(threads)
        self.mat, xs = mat, np.flatnonzero(mat < mat.max())
        self.region = (xs[0] - 60, mat.min() - 200, xs[-1] + 60, mat.min() + 440)
        self.last, self.trunk, self.age = [None, None], [[], []], [99, 99]

    def read(self, f, c, trunk, min_score=.4):
        best = None
        for scale in (1.15, 1.4):
            p = self.pose.landmarks(f, self.pose.roi_from(c, c + np.array([0, -1.9 * trunk]), scale), min_score)
            if p is not None and (best is None or p.score > best.score):
                best = p
            if best is not None and best.score > .8:
                break
        return best

    def fits(self, lab, q, j, trunk):
        chest, head, white = colours(lab, q)
        size = np.linalg.norm(q[SIDE, :2].mean(0) - q[HIP, :2].mean(0))
        mine = max(chest[j], head[j] / 2)
        return mine > .12 and mine > 1.5 * max(chest[1 - j], head[1 - j] / 2) and white > .35 and .5 * trunk < size < 1.7 * trunk

    def boxes(self, f, lab):
        """Un cuerpo por color: la caja sobre el tapiz con más de él en el casco y el pecho."""
        out = [None, None]
        for x0, y0, x1, y1, _ in self.find(f, 640, region=self.region):
            w, h = x1 - x0, y1 - y0
            if h < 70 or w > 1.3 * h or y1 < self.mat[int(np.clip((x0 + x1) / 2, 0, len(self.mat) - 1))] + 4:
                continue
            part = lambda a, b: lab[int(max(y0 + a * h, 0)):int(y0 + b * h), int(max(x0 + .15 * w, 0)):int(x1 - .15 * w)].reshape(-1, 3).astype(int)
            top, legs = part(.0, .5), part(.55, .8)
            if not len(top) or not len(legs):
                continue
            white = pale(legs).mean()
            for j, v in enumerate((blue(top).mean(), red(top).mean())):
                if v > .06 and white > .15 and (out[j] is None or v * white > out[j][0]):
                    out[j] = (v * white, np.array([(x0 + x1) / 2, y0 + .5 * h]), .27 * h)
        return out

    def step(self, t, f):
        lab, now = cv2.cvtColor(f, cv2.COLOR_RGB2LAB), np.full((2, 17, 6), np.nan, np.float32)
        for j in (0, 1):
            if self.age[j] < 5:
                size = float(np.median(self.trunk[j][-30:]))
                p = self.read(f, self.last[j], size)
                if p is not None and self.fits(lab, p.px, j, size) and np.linalg.norm(p.px[HIP, :2].mean(0) - self.last[j]) < .9 * size:
                    now[j] = np.concatenate([p.px, p.m], 1)
        if t % LOOK == 0 and np.isnan(now[:, 0, 0]).any():
            for j, b in enumerate(self.boxes(f, lab)):
                if b is not None and np.isnan(now[j, 0, 0]):
                    p = self.read(f, b[1], b[2])
                    if p is not None and self.fits(lab, p.px, j, b[2]):
                        if self.age[j] >= 5:
                            self.trunk[j] = []
                        now[j] = np.concatenate([p.px, p.m], 1)
        for j in (0, 1):
            if np.isnan(now[j, 0, 0]):
                self.age[j] += 1
            else:
                self.age[j], self.last[j] = 0, now[j, HIP, :2].mean(0)
                self.trunk[j].append(np.linalg.norm(now[j, SIDE, :2].mean(0) - now[j, HIP, :2].mean(0)))
        return now


def read_fixed(video, start, end, threads=1, show=None, mat=None):
    """(X, M, at): puntos (T, 2, 17, 3) en altos de imagen, azul y rojo, NaN donde no se ve a alguien; lo mismo en 3D, en metros; y segundos."""
    who, X, at = Pair(find_mat(video, start, end) if mat is None else mat, threads), [], []
    for i, (t, f) in enumerate(frames(video, FPS, start, end, WIDTH)):
        X.append(who.step(i, f)), at.append(t)
        h = f.shape[0]
        if show and i % 1800 == 1799:
            print(f"{show} {t:.0f} s, vistos {np.mean(~np.isnan(np.array(X)[:, :, 0, 0]), 0).round(2)}", flush=True)
    X = np.array(X, np.float32)
    return X[..., :3] / np.float32([h, h, 1]), X[..., 3:], np.array(at)
