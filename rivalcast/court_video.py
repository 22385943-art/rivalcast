"""Pinta sobre el clip real de TrackID3x3 lo que cada jugador está a punto de hacer.

El clip es del partido 104, que queda fuera del entrenamiento entero: el modelo no lo ha visto nunca.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .court import AHEAD, FPS, MOVES_ES, CourtModel, Possession, axes, context, dataset, load, moves
from .render import GOLD, H, SOFT, W, WHITE, box, pct, text, width

GAME, START = 104, 117                               # partido del clip y fotograma en que empieza la posesión
CLIP_FROM, CLIP_STEP, CLIP_FPS = 105, 89 / 49, 16    # correspondencia medida entre el clip y las posiciones
WINDOW = (100, 88, 640, 360)                         # parte del clip que se ve
PLAYERS = {1: (10, True), 3: (6, False), 4: (4, True), 5: (12, True), 6: (9, False), 8: (11, False)}
CORNERS = np.float32([[2698.841, 1172.363], [3749.903, 1726.613], [875.716, 1237.863], [108.424, 1970.321]])
COURT = np.float32([[0, 0], [0, 11], [15, 0], [15, 11]])
MARGIN = 60                                          # fotogramas de pasado antes del clip
GREEN, RED = (120, 220, 150), (240, 130, 120)
OUT_FPS = 48


class Scene:
    """Cajas, posiciones, porcentajes y lo que pasó de verdad, por fotograma."""

    def __init__(self, folder):
        folder = Path(folder)
        rows = np.loadtxt(folder / f"ground_truth/Outdoor/MOT/IMG_0{GAME}.txt", delimiter=",")
        ids, self.first = list(PLAYERS), CLIP_FROM - MARGIN
        n = int(CLIP_FROM + CLIP_STEP * 60) + AHEAD + 5 - self.first
        self.boxes = np.full((n, 6, 4), np.nan)
        for r in rows[(rows[:, 0] >= self.first) & (rows[:, 0] < self.first + n)]:
            if int(r[1]) in ids:
                self.boxes[int(r[0]) - self.first, ids.index(int(r[1]))] = r[2:6]
        assert not np.isnan(self.boxes).any()
        self.order = np.argsort(-self.boxes[:, :, 1].mean(0))
        to_court = cv2.getPerspectiveTransform(CORNERS, COURT)
        self.to_image = np.linalg.inv(to_court)
        foot = self.boxes[..., :2] + self.boxes[..., 2:] * [0.5, 1]
        self.xy = cv2.perspectiveTransform(foot.reshape(-1, 1, 2).astype(np.float32), to_court).reshape(n, 6, 2)
        self.pos = Possession(GAME, self.xy, [PLAYERS[i][0] for i in ids], np.array([PLAYERS[i][1] for i in ids]))
        self.model = CourtModel().fit(dataset([p for p in load(folder) if p.game != GAME]))
        since = np.clip((np.arange(n) + self.first - START) / FPS, 0, 20)
        X = context(self.pos, since).astype(np.float32)
        self.P = np.stack([self.model.predict(X[:, j], np.full(n, self.pos.jersey[j])) for j in range(6)], 1)
        self.did = moves(self.pos)
        k = np.arange(CLIP_FROM, CLIP_FROM + int(52 * CLIP_STEP) + 1) - self.first
        self.hits = float((self.P[k].argmax(-1) == self.did[k]).mean())

    def at(self, A, f):
        """Valor en un fotograma no entero, por interpolación."""
        f = f - self.first
        i = int(f)
        return A[i] + (f - i) * (A[i + 1] - A[i])

    def pixel(self, xy):
        """De metros de la pista a píxeles de salida."""
        p = cv2.perspectiveTransform(np.float32(xy).reshape(-1, 1, 2), self.to_image)[:, 0]
        return screen(p) - [0, 10]                   # la caja sobra un poco por debajo de los pies


def screen(p):
    x, y, w, _ = WINDOW
    return (np.asarray(p) / 4.8 - [x, y]) * W / w


def floor_arrow(img, scene, p, d, share, color):
    """Flecha tumbada en la pista, con su perspectiva; el largo es la probabilidad."""
    n, L = np.array([-d[1], d[0]]), 0.55 + 2.2 * share
    a, tip, neck = p + 0.45 * d, p + L * d, p + max(L - 0.45, 0.46) * d
    s = 0.10
    pts = [a + s * n, neck + s * n, neck + 0.28 * n, tip, neck - 0.28 * n, neck - s * n, a - s * n]
    q = np.round(scene.pixel(pts) * 16).astype(np.int32)
    cv2.fillPoly(img, [q], color, cv2.LINE_AA, 4)


def floor_ring(img, scene, p, r, color, thick):
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    q = np.round(scene.pixel(p + r * np.stack([np.cos(t), np.sin(t)], 1)) * 16).astype(np.int32)
    cv2.polylines(img, [q], True, color, thick, cv2.LINE_AA, 4)


def tags(img, P, boxes, star, lift, order):
    """Etiqueta de cada jugador sobre su cabeza. Si dos se pisan, sube la de quien va después en `order` (fijo, para que no salten)."""
    placed = []
    for j in order:
        top = P[j].argmax()
        s, n, hot = MOVES_ES[top], pct(P[j, top]), j == star
        x, y = screen(boxes[j, :2] + boxes[j, 2:] * [0.5, 0])
        w = width(s, 19, "Medium") + width("100%", 22, "Bold") + 32
        x, y = float(np.clip(x, w / 2 + 12, W - w / 2 - 12)), y - 46
        goal = y
        for a, b, c in sorted(placed, key=lambda q: -q[1]):
            if abs(a - x) < (w + c) / 2 + 8 and abs(goal - b) < 42:
                goal = b - 42
        lift[j] = lift.get(j, goal - y) + 0.35 * (goal - y - lift.get(j, goal - y))
        placed.append((x, goal, w))
        y += lift[j]
        box(img, x - w / 2, y, x + w / 2, y + 36, GOLD if hot else (12, 14, 18), 0.95 if hot else 0.74)
        text(img, s, x - w / 2 + 11, y + 6, 19, (12, 14, 18) if hot else SOFT, "SemiBold" if hot else "Medium")
        text(img, n, x + w / 2 - 10, y + 4, 22, (12, 14, 18) if hot else WHITE, "Bold", "right")


def draw(img, scene, f, star, note, lift):
    P, xy, boxes = scene.at(scene.P, f), scene.at(scene.xy, f), scene.at(scene.boxes, f)
    fwd, right = axes(xy)
    layer = img.copy()
    for j in range(6):
        if star is None or j == star:
            top, dirs = P[j].argmax(), {1: fwd[j], 2: -fwd[j], 3: -right[j], 4: right[j]}
            for c, d in dirs.items():
                if P[j, c] >= (0.05 if j == star else 0.25):
                    floor_arrow(layer, scene, xy[j], d, P[j, c], GOLD if c == top else WHITE)
        floor_ring(layer, scene, xy[j], 0.45, GOLD if j == star else WHITE, 5 if j == star else 2)
    cv2.addWeighted(layer, 0.8, img, 0.2, 0, img)
    tags(img, P, boxes, star, lift, scene.order)
    if star is not None:
        panel(img, scene, f, star, P[star])
    text(img, note, W - 40, 28, 24, WHITE, "SemiBold", "right")
    text(img, "Partido que el modelo no ha visto", W - 40, 60, 20, WHITE, "Medium", "right")
    text(img, "Vídeo y posiciones: TrackID3x3, Yamada et al., CC BY 4.0. Imagen recortada y ampliada.", W - 40, H - 36, 17, WHITE, "Medium", "right")


def panel(img, scene, f, j, p):
    x0, y0, x1, y1 = 40, 28, 592, 370
    box(img, x0, y0, x1, y1, alpha=0.84)
    text(img, f"Dorsal {scene.pos.jersey[j]}", x0 + 24, y0 + 16, 34, WHITE, "Bold")
    text(img, "Atacante" if scene.pos.attack[j] else "Defensor", x0 + 24, y0 + 58, 20, SOFT, "Medium")
    text(img, "Próximo segundo", x1 - 24, y0 + 24, 22, SOFT, "Medium", "right")
    top = p.argmax()
    for c, name in enumerate(MOVES_ES):
        y, hot = y0 + 96 + 38 * c, c == top
        text(img, name, x0 + 24, y, 23, WHITE if hot else SOFT, "SemiBold" if hot else "Medium")
        a, b = x0 + 262, x1 - 96
        box(img, a, y + 9, b, y + 21, (255, 255, 255), 0.14)
        box(img, a, y + 9, a + max((b - a) * p[c], 2), y + 21, GOLD if hot else WHITE, 1.0 if hot else 0.75)
        text(img, pct(p[c]), x1 - 24, y - 3, 27, GOLD if hot else WHITE, "Bold", "right")
    k = int(round(f)) - AHEAD - scene.first
    said, did = scene.P[k, j].argmax(), scene.did[k, j]
    y = y1 - 42
    text(img, f"Hace 1 s: {MOVES_ES[said].lower()}, {pct(scene.P[k, j, said])}", x0 + 24, y, 21, SOFT, "Medium")
    text(img, "Acertó" if said == did else "Falló", x1 - 24, y, 21, GREEN if said == did else RED, "Bold", "right")


def frames_of(folder):
    cap, out = cv2.VideoCapture(str(Path(folder) / "videos/gif/Outdoor.gif")), []
    x, y, w, h = WINDOW
    while True:
        ok, im = cap.read()
        if not ok:
            return out
        im = cv2.fastNlMeansDenoisingColored(im, None, 4, 8, 5, 15)[y:y + h, x:x + w]
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def between(a, b, u, flow):
    """Imagen intermedia de la cámara lenta: mueve los píxeles reales de los dos fotogramas vecinos."""
    if u < 1e-3:
        return a
    (h, w), u = a.shape[:2], np.float32(u)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    A = cv2.remap(a, gx - u * flow[..., 0], gy - u * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    B = cv2.remap(b, gx + (1 - u) * flow[..., 0], gy + (1 - u) * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mix = cv2.addWeighted(A, float(1 - u), B, float(u), 0)
    clash = cv2.dilate(cv2.blur(cv2.absdiff(A, B).max(-1), (5, 5)), np.ones((7, 7), np.uint8)) > 28
    near = a if u < 0.5 else b                       # donde no casan (el balón en un pase), el fotograma real más cercano: sin dobles
    mix[clash] = near[clash]
    return mix


def script(n):
    """(posición en el clip, protagonista, rótulo) de cada fotograma de salida: a velocidad real y luego lento con cada atacante."""
    step = CLIP_FPS / OUT_FPS
    out = [(i, None, "Velocidad real") for i in np.arange(0, n - 1, step)]
    for star in (2, 3, 0):
        out += [(i, star, "Cámara lenta, 0,4x") for i in np.arange(0, n - 1, step * 0.4)]
    return out


def render(folder, out, only=None):
    scene, F = Scene(folder), frames_of(folder)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    flow = [dis.calc(a, b, None) for a, b in zip(g, g[1:])]
    plan, lift = script(len(F)), {}

    def picture(k):
        at, star, note = plan[k]
        i = int(at)
        small = between(F[i], F[i + 1], at - i, flow[i]) if star is not None else F[i]
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        draw(img, scene, CLIP_FROM + CLIP_STEP * (at if star is not None else i), star, note, lift)
        return img

    if only is not None:
        return scene, [picture(int(k * (len(plan) - 1))) for k in only]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for k in range(len(plan)):
        ff.stdin.write(picture(k).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg no pudo escribir el vídeo")
    return scene
