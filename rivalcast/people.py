"""Encuentra a todas las personas de la imagen (MoveNet MultiPose, licencia Apache 2.0) y afina su pose 3D.

MoveNet ve a varias personas a la vez aunque estén lejos; BlazePose da después los puntos 3D y la silueta de cada una.
"""
import cv2
import numpy as np

from .blaze import MODELS, BlazePose
from .schema import LAN, LEL, LHIP, LKN, LSH, LWR, RAN, REL, RHIP, RKN, RSH, RWR

SCALES = (320, 416, 512)          # anchos de lectura: los pequeños favorecen a quien está en primer plano


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def bare_skin(rgb, px):
    """Cuánta piel enseña, de 0 a 1. Mandan las espinillas: el árbitro lleva pantalón largo aunque vaya de manga corta."""
    h, w = rgb.shape[:2]

    def look(pairs):
        got = []
        for a, b in pairs:
            for k in (.2, .35, .5, .65, .8):
                x, y = (px[a, :2] * (1 - k) + px[b, :2] * k).astype(int)
                if 2 <= x < w - 2 and 2 <= y < h - 2:
                    r, g, bl = rgb[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(0)
                    s = r + g + bl + 1e-6
                    # piel de cualquier tono: manda el rojo y el azul queda bajo, sin ser rojo ni amarillo puros
                    got.append(s > 75 and 0.36 < r / s < 0.60 and 0.26 < g / s < 0.37 and bl / s > 0.12)
        return float(np.mean(got)) if len(got) > 2 else None

    arms = look(((LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR)))
    legs = look(((LKN, LAN), (RKN, RAN)))
    if arms is None or legs is None:
        return arms or legs or 0.0
    return 0.35 * arms + 0.65 * legs


class PeopleFinder:
    def __init__(self, quality="heavy", threads=4):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(MODELS / "movenet_multipose.onnx"), opt, providers=ort.get_available_providers())
        self.blaze = BlazePose(quality, threads)
        self.full_mask = self.blaze.full_mask

    def landmarks(self, rgb, roi, min_score=0.5):
        return self.blaze.landmarks(rgb, roi, min_score)

    def coarse(self, rgb, min_score=0.12):
        """[(nota, puntos (17, 3) en píxeles, caja)] de todas las escalas, sin repetidos."""
        h, w = rgb.shape[:2]
        found = []
        for W in SCALES:
            k = W / w
            H = int(np.ceil(h * k / 32) * 32)
            x = np.zeros((1, H, W, 3), np.int32)
            small = cv2.resize(rgb, (W, int(h * k)), interpolation=cv2.INTER_AREA)
            x[0, :small.shape[0]] = small
            for p in self.net.run(None, {"input": x})[0][0]:
                if p[55] >= min_score:
                    kp = p[:51].reshape(17, 3)[:, [1, 0, 2]] * (W / k, H / k, 1)
                    found.append((float(p[55]), kp, np.array([p[52] * W / k, p[51] * H / k, p[54] * W / k, p[53] * H / k])))
        found.sort(key=lambda f: -f[0])
        kept = []
        for f in found:
            if all(_iou(f[2], g[2]) < 0.55 for g in kept):
                kept.append(f)
        return kept

    def _refine(self, rgb, kp, box):
        """Puntos 3D de una persona ya localizada. Prueba varios encuadres por si el primero se va a otra."""
        hip, sh = kp[[LHIP, RHIP], :2].mean(0), kp[[LSH, RSH], :2].mean(0)
        up = (sh - hip) / (np.linalg.norm(sh - hip) + 1e-6)
        r = max(np.linalg.norm(kp[kp[:, 2] > 0.08][:, :2] - hip, axis=1).max(initial=0), 1.7 * np.linalg.norm(sh - hip))
        core, best = [LSH, RSH, LHIP, RHIP, LKN, RKN], None
        for scale in (1.15, 0.95, 1.4):
            p = self.landmarks(rgb, self.blaze.roi_from(hip, hip + up * r, scale), 0.3)
            if p is None:
                continue
            off = np.linalg.norm(p.px[core, :2].mean(0) - kp[core, :2].mean(0)) / (box[3] - box[1])
            if off < 0.18 and (best is None or p.score > best.score):
                best = p
            if best is not None and best.score > 0.9:
                break
        if best is not None:
            best.box = box
        return best

    def _keep(self, rgb, found, out, limit):
        for _, kp, box in found:
            if len(out) >= limit:
                break
            if any(_iou(box, o.box) > 0.5 for o in out):
                continue
            p = self._refine(rgb, kp, box)
            if p is not None and all(np.abs(p.px[:, :2] - o.px[:, :2]).mean() > 0.10 * (box[3] - box[1]) for o in out):
                p.skin = bare_skin(rgb, p.px)
                out.append(p)

    def beside(self, rgb, one, others=(), min_skin=0.38):
        """Busca al rival de `one` probando el lector de puntos a su lado, a su mismo tamaño y a su misma altura del suelo.

        Las cuerdas, la valla o el propio rival hacen fallar a cualquier detector de cuerpo entero; aquí no hace falta
        detectarlo, porque ya se sabe cuánto mide y dónde pisa.
        """
        tall, w = one.box[3] - one.box[1], rgb.shape[1]
        apart = lambda p, q: np.abs(p.px[:, :2] - q.px[:, :2]).mean() > 0.12 * tall
        best = None
        for dx in (.3, -.3, .5, -.5, .7, -.7, .9, -.9, 1.1, -1.1):
            x = one.roi[0] + dx * tall
            if not 0 < x < w:
                continue
            p = self.landmarks(rgb, np.array([x, one.roi[1], one.roi[2], 0.0]), 0.3)
            p = p and self.landmarks(rgb, p.roi, 0.5)
            if p is None or not 0.75 < (p.box[3] - p.box[1]) / tall < 1.3 or abs(p.box[3] - one.box[3]) > 0.2 * tall:
                continue
            if not apart(p, one) or not all(apart(p, q) for q in others):
                continue
            p.skin = bare_skin(rgb, p.px)
            note = p.score * float(p.px[:, 2].mean())
            if p.skin > min_skin and (best is None or note > best[0]):
                best = note, p
        return best and best[1]

    def people(self, rgb, max_people=6):
        found = [f for f in self.coarse(rgb) if f[1][[LSH, RSH, LHIP, RHIP], 2].mean() > 0.12]
        if not found:
            return []
        tall = lambda f: f[2][3] - f[2][1]
        big = max(map(tall, found))
        found = sorted((f for f in found if tall(f) > 0.6 * big), key=lambda f: -tall(f) * (0.3 + f[0]))   # el público es más pequeño
        out = []
        self._keep(rgb, found, out, max_people)
        fighters = [p for p in out if p.skin > 0.4]
        if len(fighters) == 1:                                       # falta uno: se busca con zoom alrededor del otro
            b = fighters[0].box
            s, cx, cy = 1.25 * (b[3] - b[1]), (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0, y0 = int(max(cx - s, 0)), int(max(cy - .6 * s, 0))
            crop = rgb[y0:int(cy + .6 * s), x0:int(cx + s)]
            more = []
            for q, kp, bx in self.coarse(np.ascontiguousarray(crop), 0.10):
                if bx[3] - bx[1] > 0.6 * (b[3] - b[1]):
                    more.append((q, kp + (x0, y0, 0), bx + (x0, y0, x0, y0)))
            self._keep(rgb, more, out, max_people)
        sure = [p for p in out if p.skin > 0.6]
        if len(sure) == 1:                                           # sigue faltando, o el otro candidato puede ser el árbitro
            p = self.beside(rgb, sure[0], [q for q in out if q is not sure[0]])
            out += [p] if p is not None else []
        return out
