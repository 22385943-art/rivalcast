"""Lee un deporte de equipo directamente del vídeo: pista, jugadores, equipos y balón.

Nada de esto necesita posiciones de fuera. Detector: YOLOX-s, entrenado con COCO (Megvii, licencia Apache 2.0).
"""
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .blaze import MODELS

PERSON, BALL = 0, 32
COURT_3X3 = (15.0, 11.0)                             # ancho y fondo, en metros


class Detector:
    """Personas y balón. Mira la imagen por trozos ampliados: a lo lejos un jugador mide 50 píxeles y el balón, 10."""

    def __init__(self, threads=2):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(MODELS / "yolox_s.onnx"), opt, providers=ort.get_available_providers())
        self.name, self.S = self.net.get_inputs()[0].name, self.net.get_inputs()[0].shape[2]
        grid, stride = [], []
        for s in (8, 16, 32):
            y, x = np.mgrid[:self.S // s, :self.S // s]
            grid.append(np.stack([x, y], -1).reshape(-1, 2))
            stride.append(np.full((x.size, 1), s))
        self.grid, self.stride = np.concatenate(grid), np.concatenate(stride)

    def _tile(self, whole, x0, y0, size, min_score):
        rgb = whole[y0:y0 + size, x0:x0 + size]
        h, w = rgb.shape[:2]
        k = min(self.S / h, self.S / w)
        x = np.full((self.S, self.S, 3), 114, np.uint8)
        small = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_CUBIC)
        x[:small.shape[0], :small.shape[1]] = small[..., ::-1]          # la red espera BGR
        o = self.net.run(None, {self.name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        c, s = (o[:, :2] + self.grid) * self.stride / k + (x0, y0), np.exp(o[:, 2:4]) * self.stride / k
        out = {}
        for kind in (PERSON, BALL):
            score = o[:, 4] * o[:, 5 + kind]
            i = score > min_score
            d = np.concatenate([c[i] - s[i] / 2, c[i] + s[i] / 2, score[i, None]], 1)
            H, W = whole.shape[:2]                    # lo que corta el borde de un trozo sale entero en el de al lado
            cut = (d[:, 0] < x0 + 2) & (x0 > 0) | (d[:, 1] < y0 + 2) & (y0 > 0) | (d[:, 2] > x0 + w - 2) & (x0 + w < W) | (d[:, 3] > y0 + h - 2) & (y0 + h < H)
            out[kind] = d[~cut]
        return out

    def __call__(self, rgb, size, region=None, kind=PERSON, min_score=0.25, overlap=0.25):
        """(N, 5) con caja y nota, mirando `region` (x0, y0, x1, y1) en cuadrados de `size` píxeles."""
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = (0, 0, W, H) if region is None else [int(v) for v in np.clip(region, 0, [W, H, W, H])]
        step = int(size * (1 - overlap))
        starts = lambda a, b, top: sorted({int(np.clip(min(v, b - size), 0, max(top - size, 0))) for v in range(a, max(b - int(size * overlap), a + 1), step)})
        d = np.concatenate([self._tile(rgb, x, y, size, min_score)[kind] for y in starts(y0, y1, H) for x in starts(x0, x1, W)])
        if not len(d):
            return d
        wh = np.concatenate([d[:, :2], d[:, 2:4] - d[:, :2]], 1)
        return d[np.asarray(cv2.dnn.NMSBoxes(wh.tolist(), d[:, 4].tolist(), min_score, 0.6), int).reshape(-1)]


def feet(boxes):
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)


def whole_bodies(people):
    """Alarga hasta los pies las cajas de quien los tiene tapados, según lo que mide la gente a esa altura de la imagen."""
    b = np.concatenate(people)
    top, tall = b[:, 1], b[:, 3] - b[:, 1]
    i, j = np.random.default_rng(0).integers(0, len(b), (2, 400))
    ok = np.abs(top[i] - top[j]) > 0.15 * np.ptp(top)
    if ok.sum() < 20:
        return people
    k = (tall[i] - tall[j])[ok] / (top[i] - top[j])[ok]
    lines = np.stack([k, tall[i][ok] - k * top[i][ok]], 1)
    k, c = lines[np.argmax((np.abs(lines[:, :1] * top + lines[:, 1:] - tall) < 0.08 * tall).sum(1))]
    out = []
    for p in people:
        p, usual = p.copy(), k * p[:, 1] + c
        short = p[:, 3] - p[:, 1] < 0.75 * usual      # agacharse no baja tanto
        p[short, 3] = p[short, 1] + 0.95 * usual[short]
        wh = np.concatenate([p[:, :2], p[:, 2:4] - p[:, :2]], 1)
        out.append(p[np.asarray(cv2.dnn.NMSBoxes(wh.tolist(), p[:, 4].tolist(), 0.0, 0.6), int).reshape(-1)])   # medio cuerpo y cuerpo entero son el mismo
    return out


def shirt(rgb, box):
    """Color (a, b de LAB) de la camiseta: la mitad más viva del centro del pecho, sin dorsal, brazos ni suelo."""
    x0, y0, x1, y1 = box[:4]
    w, h = x1 - x0, y1 - y0
    p = rgb[max(int(y0 + .20 * h), 0):int(y0 + .45 * h) + 1, max(int(x0 + .36 * w), 0):int(x1 - .36 * w) + 1]
    if not p.size:
        return np.full(2, 128.0)
    ab = cv2.cvtColor(cv2.blur(p, (3, 3)), cv2.COLOR_RGB2LAB).reshape(-1, 3)[:, 1:].astype(float)
    vivid = np.linalg.norm(ab - 128, axis=1)
    return ab[vivid >= np.median(vivid)].mean(0)


def find_court(rgb, boxes):
    """Las 4 esquinas de la pista: (lejos-derecha, cerca-derecha, lejos-izquierda, cerca-izquierda).

    Prueba los colores de suelo que hay bajo los pies de la gente y se queda con el que forma un cuadrilátero
    casi lleno, con más gente dentro y sin salirse de la imagen.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.int16)
    H, W = lab.shape[:2]
    spots = []
    for b in boxes:
        x, y, w = int((b[0] + b[2]) / 2), int(b[3]), int(b[2] - b[0])
        for dx in (-w, w):
            if 3 < x + dx < W - 3 and 3 < y < H - 3:
                spots.append(np.median(lab[y - 3:y + 4, x + dx - 3:x + dx + 4].reshape(-1, 3), 0))
    left, best = np.array(spots), (0, None)
    while len(left):
        near = np.linalg.norm((left[:, None] - left[None])[..., 1:], axis=-1) < 14
        i = near.sum(1).argmax()
        color, left = left[near[i]].mean(0), left[~near[i]]
        mask = (np.linalg.norm(lab[..., 1:] - color[1:], axis=-1) < 25).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        hidden = np.zeros_like(mask)                  # detrás de la gente no se sabe: une los trozos de suelo, pero no marca borde
        for x0, y0, x1, y1 in boxes[:, :4].astype(int):
            hidden[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3] = 1
        n, lb = cv2.connectedComponents(mask | hidden)
        size = np.bincount(lb[(mask > 0) & (hidden == 0)], minlength=n)
        if size[1:].max(initial=0) < 0.03 * H * W:
            continue
        floor = (lb == 1 + size[1:].argmax()) & (mask > 0) & (hidden == 0)
        hull = cv2.convexHull(np.argwhere(floor)[:, ::-1].astype(np.int32))
        if len(hull) < 4:
            continue
        q = cv2.approxPolyN(hull, 4).reshape(-1, 2).astype(np.float32)
        if len(q) != 4:
            continue
        full = size[1:].max() / cv2.contourArea(q)
        outside = np.maximum(np.maximum(-q, q - [W, H]), 0).max() / W
        inside = sum(cv2.pointPolygonTest(q.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0 for x, y in feet(boxes))
        score = inside * full ** 2 * (outside < 0.05) * (q[:, 1].min() > 0.05 * H)      # un suelo no llega al borde de arriba
        if score > best[0]:
            best = score, q
    if best[1] is None:
        raise ValueError("No encuentro la pista entera en la imagen. Da sus 4 esquinas con `corners`")
    q = best[1][best[1][:, 1].argsort()]
    (a, b), (c, d) = q[:2][q[:2, 0].argsort()], q[2:][q[2:, 0].argsort()]
    return np.float32([b, d, a, c])


def court_plane(corners, size=COURT_3X3):
    """Matriz de píxeles a metros. La canasta queda en el lado lejano, con la cámara detrás del ataque."""
    W, D = size
    return cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [0, D], [W, 0], [W, D]]))


def project(M, p):
    return cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), M).reshape(-1, 2).astype(float)


def scout(seen, fps, reach=0.9):
    """Une las detecciones de unos fotogramas en trozos de seguimiento: [{fotograma: detección}]. `seen`: [(xy, colores)]."""
    tracks = []
    for t, (xy, color) in enumerate(seen):
        live = [k for k in tracks if t - max(k) <= 0.3 * fps]
        free = set(range(len(xy)))
        if live and len(xy):
            D = np.array([np.linalg.norm(xy - seen[max(k)][0][k[max(k)]], axis=1) + np.linalg.norm(color - seen[max(k)][1][k[max(k)]], axis=1) / 60 for k in live])
            for i, j in zip(*linear_sum_assignment(np.minimum(D, 5))):
                if D[i, j] < reach:
                    live[i][t] = j
                    free.discard(j)
        tracks += [{t: j} for j in sorted(free)]
    return tracks


def lineup(seen, fps, size=COURT_3X3, each=3):
    """Quién juega y en qué equipo, mirando todos los fotogramas de `seen` a la vez: (fotograma, detecciones, colores).

    Pesan que se les vea casi siempre y dentro de las líneas, que un equipo vista igual, que los dos vistan distinto y que cada jugador tenga cerca a su par. Lo último
    deja fuera al árbitro, que puede vestir parecido pero no marca a nadie.
    """
    tracks = sorted((k for k in scout(seen, fps) if len(k) > 0.35 * len(seen)), key=len, reverse=True)[:12]
    color = np.array([np.mean([seen[t][1][j] for t, j in k.items()], 0) for k in tracks]).reshape(-1, 2)
    where = np.array([np.median([seen[t][0][j] for t, j in k.items()], 0) for k in tracks]).reshape(-1, 2)
    C, D = (np.linalg.norm(v[:, None] - v[None], axis=-1) for v in (color, where))
    odd = [2 * (1 - len(k) / len(seen)) + 2 * bool((w < 0).any() or (w > size).any()) for k, w in zip(tracks, where)]
    trios, best = [(g, sum(C[i, j] for i, j in combinations(g, 2))) for g in combinations(range(len(tracks)), each)], (np.inf, None)
    for (a, ca), (b, cb) in combinations(trios, 2):
        if set(a) & set(b) or not any(all(k in tracks[i] for i in a + b) for k in tracks[a[0]]):
            continue
        mark = D[np.ix_(a, b)]
        gap = np.linalg.norm(color[list(a)].mean(0) - color[list(b)].mean(0))
        note = (ca + cb) / 12 + mark[linear_sum_assignment(mark)].sum() / 3 - min(gap, 40) / 12 + sum(odd[i] for i in a + b)
        if note < best[0]:
            best = note, a + b
    if best[1] is None:
        raise ValueError("Al empezar no se ve entero a los dos equipos")
    t = next(k for k in sorted(tracks[best[1][0]]) if all(k in tracks[i] for i in best[1]))
    return t, np.array([tracks[i][t] for i in best[1]]), color[list(best[1])]


class Roster:
    """Sigue en metros a los jugadores de la alineación. Solo usa el pasado.

    Si a uno lo tapan, su sitio espera donde se le perdió y nadie más puede quedárselo.
    """

    def __init__(self, fps, t, xy, colors, reach=1.0):
        self.fps, self.reach, self.color = fps, reach, np.array(colors, float)
        self.xy, self.v, self.t = np.array(xy, float), np.zeros_like(xy, float), np.full(len(xy), float(t))

    def step(self, t, xy, colors):
        """Qué detección es cada jugador (-1 si no se le ve)."""
        n, dt = len(self.xy), np.abs(t - self.t) / self.fps
        D = np.linalg.norm((self.xy + self.v * np.minimum(dt, .3)[:, None])[:, None] - xy[None], axis=-1)
        C = np.linalg.norm(self.color[:, None] - colors[None], axis=-1) / 24
        D = D / (self.reach + 3 * (dt - 1 / self.fps)[:, None])        # cuanto más tiempo sin verlo, más lejos puede estar
        cost = np.concatenate([np.where(D < 1, D + np.minimum(C, 2), 99), np.full((n, n), 1.6)], 1)
        out = np.full(n, -1)
        for i, j in zip(*linear_sum_assignment(cost)):
            if j < len(xy):
                self.v[i] += 0.35 * ((xy[j] - self.xy[i]) / dt[i] - self.v[i])
                self.xy[i], self.t[i], out[i] = xy[j], t, j
        return out


class Ball:
    """Balón y quién lo tiene. En las manos casi no se ve: entonces sigue siendo del último que lo tocó."""

    def __init__(self, fps):
        self.fps, self.at, self.t, self.owner = fps, None, None, None

    def step(self, t, found, boxes):
        """`found`: (N, 5) candidatos. `boxes`: (6, 4) de los jugadores. Devuelve (posición o None, dueño o None)."""
        best, height = None, np.median(boxes[:, 3] - boxes[:, 1])
        for b in found:
            c, d = (b[:2] + b[2:4]) / 2, b[2:4] - b[:2]
            if not 0.08 < d.max() / height < 0.35 or d.min() / d.max() < 0.6:
                continue                              # un balón es redondo y mide una fracción conocida de un jugador
            far = 0 if self.at is None else np.linalg.norm(c - self.at) / height / max((t - self.t) / self.fps, 1e-3)
            score = b[4] - 0.02 * max(far - 12, 0)
            if score > (0.08 if self.at is not None and t - self.t < 0.3 * self.fps and far < 14 else 0.22) and (best is None or score > best[0]):
                best = score, c
        if best is not None:
            self.at, self.t = best[1], t
            out = np.maximum(np.maximum(boxes[:, :2] - self.at, self.at - boxes[:, 2:4]), 0)
            gap = np.linalg.norm(out, axis=1) / height
            if gap.min() < 0.12:
                self.owner = int(gap.argmin())
            elif gap.min() > 0.35:
                self.owner = None
        return (None if best is None else best[1]), self.owner


def color_name(ab):
    """Nombre en español del color de una camiseta, dado en (a, b) de LAB."""
    a, b = np.asarray(ab, float) - 128
    if np.hypot(a, b) < 9:
        return "neutro"
    h = np.degrees(np.arctan2(b, a))
    for top, name in ((-140, "azul"), (-75, "azul"), (-38, "morado"), (12, "rosa"), (45, "rojo"), (72, "naranja"), (105, "amarillo"), (170, "verde")):
        if h < top:
            return name
    return "azul"


def _tint(rgb):
    """Cuánto tira cada píxel a verde puro y a magenta puro."""
    r, g, b = [rgb[..., k].astype(np.int16) for k in range(3)]
    return g - np.maximum(r, b), np.minimum(r, b) - g


def clean_marks(rgb):
    """Borra los puntos y recuadros de color puro que traen dibujados los clips de TrackID3x3. No sabe dónde hay jugadores."""
    green, pink = _tint(rgb)
    m = ((green > 90) | (pink > 80)).astype(np.uint8)
    return cv2.inpaint(rgb, cv2.dilate(m, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)


def clean_frames(rgb, boxes, reach=11):
    """Borra lo que queda de los recuadros: busca una línea teñida cerca de cada lado de las cajas ya leídas. Solo para enseñar."""
    H, W = rgb.shape[:2]
    m = np.zeros((H, W), np.uint8)
    for v in _tint(rgb):
        v = v.astype(np.float32)
        for flip in (False, True):
            u, out = (v.T, m.T) if flip else (v, m)
            ridge = u - np.maximum(np.roll(u, 3, 1), np.roll(u, -3, 1))          # más teñido que lo que tiene a los lados
            hit = np.clip(ridge, 0, 40)
            for x0, y0, x1, y1 in boxes:
                if flip:
                    x0, y0, x1, y1 = y0, x0, y1, x1
                lo, hi = max(int(y0) - 6, 0), min(int(y1) + 6, u.shape[0])
                for x in (x0, x1):
                    a, b = max(int(x) - reach, 3), min(int(x) + reach + 1, u.shape[1] - 3)
                    if b - a < 3 or hi - lo < 10:
                        continue
                    line = hit[lo:hi, a:b].mean(0)
                    k = int(line.argmax())
                    if line[k] > 7 and line[k] > 2.5 * np.median(line):
                        out[lo:hi, a + k - 1:a + k + 2] = 1
    return cv2.inpaint(rgb, m, 3, cv2.INPAINT_TELEA)


class Reading:
    """Lo leído en un vídeo: `boxes` (T, 6, 4) en píxeles, `xy` (T, 6, 2) en metros, equipo de cada uno, balón y dueño."""


def read(frames, fps, detector=None, size=COURT_3X3, corners=None):
    det, T = detector or Detector(), len(frames)
    H, W = frames[0].shape[:2]
    people = [det(f, H) for f in frames]
    r = Reading()
    r.fps, r.frames = fps, frames
    r.corners = find_court(frames[0], people[0]) if corners is None else np.float32(corners)
    r.to_court = court_plane(r.corners, size)
    inside = []
    for f, b in zip(frames, whole_bodies(people)):
        xy = project(r.to_court, feet(b))
        ok = (xy > -.4).all(1) & (xy < np.array(size) + .4).all(1)
        inside.append((xy[ok], np.array([shirt(f, q) for q in b[ok]]).reshape(-1, 2), b[ok, :4]))
    s, first, r.colors = lineup([k[:2] for k in inside[:int(1.5 * fps)]], fps, size)
    r.team, r.boxes, r.xy, r.seen = np.repeat([0, 1], 3), np.full((T, 6, 4), np.nan), np.full((T, 6, 2), np.nan), np.zeros((T, 6), bool)
    for way in (range(s, -1, -1), range(s, T)):
        roster = Roster(fps, s, inside[s][0][first], r.colors)
        for t in way:
            xy, c, b = inside[t]
            got = first if t == s else roster.step(t, xy, c)
            r.seen[t] = got >= 0
            r.boxes[t, r.seen[t]], r.xy[t, r.seen[t]] = b[got[got >= 0]], xy[got[got >= 0]]
    r.start = int(np.argmax((~np.isnan(r.xy[..., 0])).cumsum(0).min(1) > 0))   # desde aquí se ha visto ya a los seis
    for t in range(1, T):                              # tapado: donde se le vio por última vez
        gone = np.isnan(r.xy[t, :, 0])
        r.boxes[t, gone], r.xy[t, gone] = r.boxes[t - 1, gone], r.xy[t - 1, gone]
    ball, r.ball, r.owner = Ball(fps), [], []
    region = [r.corners[:, 0].min(), r.corners[:, 1].min() - .25 * H, r.corners[:, 0].max(), r.corners[:, 1].max()]
    r.ball, r.owner = [None] * r.start, [None] * r.start
    for t, f in enumerate(frames[r.start:], r.start):
        at, owner = ball.step(t, det(f, H * 2 // 3, region, BALL, 0.05), r.boxes[t])
        r.ball.append(at), r.owner.append(owner)
    return r
