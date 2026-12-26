"""Pose 3D de varias personas con BlazePose (MediaPipe, licencia Apache 2.0). Funciona sin GPU.

Por persona devuelve 17 puntos en píxeles, los mismos en metros (x derecha, y abajo, z hacia el fondo,
origen en la cadera), la silueta y la confianza.
"""
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
# BlazePose (33 puntos) -> COCO (17 puntos)
TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def _interpreter(path, threads):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(str(path), num_threads=threads)
    it.allocate_tensors()
    return it


def _anchors():
    a = []
    for size, n in ((28, 2), (14, 2), (7, 6)):
        c = (np.arange(size) + 0.5) / size
        y, x = np.meshgrid(c, c, indexing="ij")
        a.append(np.repeat(np.stack([x, y], -1).reshape(-1, 2), n, 0))
    return np.concatenate(a)


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


class Person:
    __slots__ = ("px", "m", "score", "roi", "mask", "box", "skin")

    def __init__(self, px, m, score, roi, mask, box):
        self.px, self.m, self.score, self.roi, self.mask, self.box = px, m, score, roi, mask, box
        self.skin = 1.0


class BlazePose:
    def __init__(self, quality="heavy", threads=4):
        self.det = _interpreter(MODELS / "pose_detection.tflite", threads)
        self.lm = _interpreter(MODELS / f"pose_landmark_{quality}.tflite", threads)
        self.anchors = _anchors()
        self.out = {tuple(d["shape"][1:]): d["index"] for d in self.lm.get_output_details()}

    # ---------- detección ----------
    def _detect_tile(self, rgb, x0, y0, size, thr):
        tile = np.zeros((size, size, 3), np.uint8)
        h, w = rgb.shape[:2]
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
        tile[ya - y0:yb - y0, xa - x0:xb - x0] = rgb[ya:yb, xa:xb]
        x = cv2.resize(tile, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
        self.det.set_tensor(self.det.get_input_details()[0]["index"], x[None])
        self.det.invoke()
        o = {d["shape"][-1]: self.det.get_tensor(d["index"])[0] for d in self.det.get_output_details()}
        s = _sig(o[1][:, 0])
        keep = s > thr
        raw = o[12][keep] / 224.0
        an = self.anchors[keep]
        hip, top = raw[:, 4:6] + an, raw[:, 6:8] + an
        off = np.array([x0, y0])
        return [(float(q), a * size + off, b * size + off) for q, a, b in zip(s[keep], hip, top)]

    def detect(self, rgb, thr=0.35):
        """Personas en la imagen, a varias escalas. Cada una como (nota, centro, punto que marca tamaño y giro)."""
        h, w = rgb.shape[:2]
        tiles = [(int((w - max(h, w)) / 2), int((h - max(h, w)) / 2), max(h, w))]
        for x0 in np.linspace(0, max(w - h, 0), 3 if w > 1.3 * h else 1):
            tiles.append((int(x0), 0, h))
        s2 = int(h * 0.66)
        for x0 in np.linspace(0, w - s2, 4):
            tiles.append((int(x0), h - s2, s2))
        found = sorted((d for t in tiles for d in self._detect_tile(rgb, *t, thr)), key=lambda d: -d[0])
        kept = []
        for d in found:
            r = np.linalg.norm(d[2] - d[1])
            if all(np.linalg.norm(d[1] - k[1]) > 0.35 * max(r, np.linalg.norm(k[2] - k[1])) for k in kept):
                kept.append(d)
        return kept

    # ---------- puntos ----------
    @staticmethod
    def roi_from(hip, top, scale=1.25):
        v = top - hip
        return np.array([hip[0], hip[1], 2 * np.linalg.norm(v) * scale, np.arctan2(v[0], -v[1])])

    def landmarks(self, rgb, roi, min_score=0.5):
        cx, cy, size, ang = roi
        c, s = np.cos(ang), np.sin(ang)
        k = size / 256
        M = np.array([[c * k, -s * k, cx - 128 * k * (c - s)], [s * k, c * k, cy - 128 * k * (s + c)]])   # recorte -> imagen
        crop = cv2.warpAffine(rgb, M, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self.lm.set_tensor(self.lm.get_input_details()[0]["index"], crop[None].astype(np.float32) / 255)
        self.lm.invoke()
        g = lambda shape: self.lm.get_tensor(self.out[shape])[0]
        score = float(g((1,))[0])
        if score < min_score:
            return None
        P = g((195,)).reshape(39, 5)
        W = g((117,)).reshape(39, 3).copy()
        xy = P[:, :2] @ M[:, :2].T + M[:, 2]
        W[:, :2] = W[:, :2] @ np.array([[c, s], [-s, c]])
        conf = _sig(P[:, 3]) * _sig(P[:, 4])
        px = np.concatenate([xy[TO_COCO], conf[TO_COCO, None]], 1).astype(np.float32)
        nxt = self.roi_from(xy[33], xy[34])
        vis = conf[:33] > 0.4
        pts = xy[:33][vis] if vis.sum() > 4 else xy[:33]
        box = np.concatenate([pts.min(0), pts.max(0)])
        return Person(px, W[TO_COCO].astype(np.float32), score, nxt, (g((256, 256, 1))[..., 0], M), box)

    def people(self, rgb, max_people=6):
        """Detecta y afina a todas las personas visibles."""
        out = []
        for _, hip, top in self.detect(rgb)[:max_people]:
            p = self.landmarks(rgb, self.roi_from(hip, top))
            if p is not None:
                q = self.landmarks(rgb, p.roi)             # segunda pasada, ya centrada
                p = q or p
                if all(np.abs(p.px[:, :2] - o.px[:, :2]).mean() > 0.12 * p.roi[2] for o in out):
                    out.append(p)
        return out

    @staticmethod
    def full_mask(person, shape):
        m, M = person.mask
        out = cv2.warpAffine(_sig(m), M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
        return out
