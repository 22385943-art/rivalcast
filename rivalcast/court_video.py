"""Pinta sobre un vídeo real de 3x3 lo que cada jugador está a punto de hacer.

Todo sale del propio vídeo (`team.read`): pista, jugadores, equipos y balón. Las posiciones de TrackID3x3 solo se usan
para aprender en otros partidos y para medir el error; nunca para dibujar ni para predecir en el clip.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .court import AHEAD, FPS, MOVES_ES, CourtModel, Possession, axes, context, dataset, load, moves
from .render import GOLD, H, INK, SOFT, W, WHITE, box, pct, text, width
from .team import clean_frames, clean_marks, color_name, project, read

# clips de TrackID3x3: su partido, su correspondencia con las posiciones medidas (fotograma inicial y paso) y el recorte que se ve
CLIPS = {"Outdoor.gif": dict(game=104, first=105, step=89 / 49, fps=16, window=(100, 88, 640, 360)),
         "Outdoor_minimap_drawn.gif": dict(game=109, first=4280, step=1.5, fps=20, window=(116, 52, 480, 270))}
CORNERS = np.float32([[2698.841, 1172.363], [3749.903, 1726.613], [875.716, 1237.863], [108.424, 1970.321]])
COURT = np.float32([[0, 0], [0, 11], [15, 0], [15, 11]])
GREEN, RED, ORANGE = (120, 220, 150), (240, 130, 120), (255, 140, 50)
OUT_FPS = 48


def frames_of(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, im = cap.read()
        if not ok:
            return out
        out.append(clean_marks(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))


def attackers(owner, team, fps, hold=0.3):
    """Qué equipo ataca en cada fotograma (-1 si aún no se sabe): el del último que ha tenido el balón un momento."""
    out, now, run = [], -1, 0
    for o in owner:
        side = -1 if o is None else team[o]
        run = run + 1 if side >= 0 and side != now else 0
        if run >= (1 if now < 0 else hold * fps):
            now, run = side, 0
        out.append(now)
    return np.array(out)


def forecast(model, r):
    """(T, 6, 5): porcentajes en cada fotograma, solo con los fotogramas hasta ese, y quién atacaba según el balón."""
    T, s = len(r.frames), r.start
    grid = np.arange(int((T - 1 - s) * FPS / r.fps) + 1) * r.fps / FPS + s
    xy = np.stack([np.stack([np.interp(grid, np.arange(s, T), r.xy[s:, j, d]) for d in (0, 1)], 1) for j in range(6)], 1)
    side = attackers(r.owner, r.team, r.fps)
    P = []
    for k in (0, 1):
        X = context(Possession(0, xy, [-1] * 6, r.team == k)).astype(np.float32)
        P.append(np.stack([model.predict(X[:, j], np.full(len(X), -1)) for j in range(6)], 1))
    last = np.clip(((np.arange(T) - s) * FPS / r.fps + 1e-6).astype(int), 0, len(grid) - 1)   # último instante ya visto
    out = np.stack([P[side[t]][last[t]] if side[t] >= 0 else (P[0][last[t]] + P[1][last[t]]) / 2 for t in range(T)])
    did = np.full((T, 6), -1)
    y = moves(Possession(0, xy, [-1] * 6, r.team == 0)) if len(xy) > AHEAD else np.zeros((0, 6), int)
    ok = (last < len(y)) & (np.arange(T) >= s)
    did[ok] = y[last[ok]]
    return out, did, side


class Scene:
    def __init__(self, folder, clip="Outdoor.gif", reading=None):
        folder, self.clip = Path(folder), CLIPS[clip]
        self.r = r = reading or read(frames_of(folder / "videos/gif" / clip), self.clip["fps"])
        self.model = CourtModel().fit(dataset([p for p in load(folder) if p.game not in {c["game"] for c in CLIPS.values()}]))
        self.P, self.did, self.side = forecast(self.model, r)
        self.to_image, self.first = np.linalg.inv(r.to_court), r.start
        self.names = [color_name(r.colors[r.team == k].mean(0)) for k in (0, 1)]
        soft = lambda A: (np.concatenate([A[:1], A[:-1]]) + 2 * A + np.concatenate([A[1:], A[-1:]])) / 4   # solo al dibujar: que no tiemble
        self.boxes, self.xy = soft(r.boxes), soft(r.xy)
        self.order = np.argsort(-r.boxes[r.start:, :, 1].mean(0))

    def at(self, A, f):
        """Valor entre dos fotogramas."""
        i = max(int(f), self.first)
        j = min(i + 1, len(A) - 1)
        return A[i] + (f - int(f)) * (A[j] - A[i])

    def shown(self, f):
        """Porcentajes que se enseñan: van un fotograma por detrás para no usar ninguno que aún no se ha visto."""
        i = int(f)
        a, b = self.P[max(i - 1, self.first)], self.P[max(i, self.first)]
        return a + (f - i) * (b - a)

    def screen(self, p):
        """De píxeles del clip a píxeles de salida."""
        x, y, w, _ = self.clip["window"]
        return (np.asarray(p) - [x, y]) * W / w

    def pixel(self, xy):
        """De metros de la pista a píxeles de salida."""
        return self.screen(project(self.to_image, xy))

    def lost(self, i, j):
        """Lleva más de medio segundo sin ver al jugador: mejor no pintar nada que pintarlo donde no está."""
        return not self.r.seen[max(i - int(self.r.fps / 2), 0):i + 1, j].any()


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


def tags(img, scene, P, boxes, star, lift, hide, owner):
    """Etiqueta de cada jugador sobre su cabeza. Si dos se pisan, sube la de quien va después en `scene.order` (fijo, para que no salten)."""
    placed = []
    for j in scene.order:
        if j in hide:
            continue
        top = P[j].argmax()
        s, n, hot = MOVES_ES[top], pct(P[j, top]), j == star
        x, y = scene.screen([(boxes[j, 0] + boxes[j, 2]) / 2, boxes[j, 1]])
        w = width(s, 19, "Medium") + width("100%", 22, "Bold") + 32 + 22 * (j == owner)
        x, y = float(np.clip(x, w / 2 + 12, W - w / 2 - 12)), y - 46
        goal = y
        for a, b, c in sorted(placed, key=lambda q: -q[1]):
            if abs(a - x) < (w + c) / 2 + 8 and abs(goal - b) < 42:
                goal = b - 42
        lift[j] = lift.get(j, goal - y) + 0.35 * (goal - y - lift.get(j, goal - y))
        placed.append((x, goal, w))
        y += lift[j]
        box(img, x - w / 2, y, x + w / 2, y + 36, GOLD if hot else INK, 0.95 if hot else 0.74)
        if j == owner:                                # lleva el balón
            cv2.circle(img, (int(x - w / 2 + 19), int(y + 18)), 7, (200, 90, 10) if hot else ORANGE, -1, cv2.LINE_AA)
        text(img, s, x - w / 2 + 11 + 22 * (j == owner), y + 6, 19, INK if hot else SOFT, "SemiBold" if hot else "Medium")
        text(img, n, x + w / 2 - 10, y + 4, 22, INK if hot else WHITE, "Bold", "right")


def draw(img, scene, f, star, note, lift):
    r = scene.r
    P, xy, boxes = scene.shown(f), scene.at(scene.xy, f), scene.at(scene.boxes, f)
    owner = r.owner[int(f)]
    hide = [j for j in range(6) if scene.lost(int(f), j)]
    fwd, right = axes(xy)
    layer = img.copy()
    for j in range(6):
        if j in hide:
            continue
        if star is None or j == star:
            top, dirs = P[j].argmax(), {1: fwd[j], 2: -fwd[j], 3: -right[j], 4: right[j]}
            for c, d in dirs.items():
                if P[j, c] >= (0.05 if j == star else 0.25):
                    floor_arrow(layer, scene, xy[j], d, P[j, c], GOLD if c == top else WHITE)
        floor_ring(layer, scene, xy[j], 0.45, GOLD if j == star else WHITE, 5 if j == star else 2)
    cv2.addWeighted(layer, 0.8, img, 0.2, 0, img)
    a, b = r.ball[int(f)], r.ball[min(int(f) + 1, len(r.ball) - 1)]
    if a is not None:
        c = scene.screen(a if b is None else a + (f - int(f)) * (b - a))
        cv2.circle(img, tuple(int(v * 16) for v in c), 24 * 16, ORANGE, 3, cv2.LINE_AA, 4)
    tags(img, scene, P, boxes, star, lift, hide, owner)
    if star is not None:
        panel(img, scene, f, star, P[star])
    text(img, note, W - 40, 28, 24, WHITE, "SemiBold", "right")
    text(img, "Partido que el modelo no ha visto", W - 40, 60, 20, WHITE, "Medium", "right")
    text(img, "Vídeo: TrackID3x3, Yamada et al., CC BY 4.0. Recortado, ampliado y sin sus marcas originales.", W - 40, H - 36, 17, WHITE, "Medium", "right")


def panel(img, scene, f, j, p):
    x0, y0, x1, y1 = 40, 28, 592, 370
    box(img, x0, y0, x1, y1, alpha=0.84)
    r, i = scene.r, int(f)
    role = "Tiene el balón" if r.owner[i] == j else "Aún no se ve el balón" if scene.side[i] < 0 else "Ataca" if scene.side[i] == r.team[j] else "Defiende"
    text(img, f"Jugador {scene.names[r.team[j]]}", x0 + 24, y0 + 16, 34, WHITE, "Bold")
    text(img, role, x0 + 24, y0 + 58, 20, SOFT, "Medium")
    text(img, "Próximo segundo", x1 - 24, y0 + 24, 22, SOFT, "Medium", "right")
    top = p.argmax()
    for c, name in enumerate(MOVES_ES):
        y, hot = y0 + 96 + 38 * c, c == top
        text(img, name, x0 + 24, y, 23, WHITE if hot else SOFT, "SemiBold" if hot else "Medium")
        a, b = x0 + 262, x1 - 96
        box(img, a, y + 9, b, y + 21, (255, 255, 255), 0.14)
        box(img, a, y + 9, a + max((b - a) * p[c], 2), y + 21, GOLD if hot else WHITE, 1.0 if hot else 0.75)
        text(img, pct(p[c]), x1 - 24, y - 3, 27, GOLD if hot else WHITE, "Bold", "right")
    k, y = i - r.fps, y1 - 42                          # un segundo antes
    if k < scene.first or scene.did[k, j] < 0:
        return
    said, did = scene.P[k, j].argmax(), scene.did[k, j]
    text(img, f"Hace 1 s: {MOVES_ES[said].lower()}, {pct(scene.P[k, j, said])}", x0 + 24, y, 21, SOFT, "Medium")
    text(img, "Acertó" if said == did else "Falló", x1 - 24, y, 21, GREEN if said == did else RED, "Bold", "right")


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


def script(scene, n):
    """(posición en el clip, protagonista, rótulo) de cada fotograma: a velocidad real y luego lento con los dos atacantes que más tienen el balón."""
    step, team = scene.r.fps / OUT_FPS, scene.r.team
    out = [(i, None, "Velocidad real") for i in np.arange(0, n - 1, step)]
    known, owner = scene.side[scene.side >= 0], [o for o in scene.r.owner if o is not None]
    attack, held = np.bincount(known).argmax() if len(known) else 0, np.bincount(owner, minlength=6)
    for star in sorted(np.flatnonzero(team == attack), key=lambda j: -held[j])[:2]:
        out += [(i, star, "Cámara lenta, 0,4x") for i in np.arange(0, n - 1, step * 0.4)]
    return out


def pictures(scene, only=None):
    x, y, w, h = scene.clip["window"]
    F = [np.ascontiguousarray(cv2.fastNlMeansDenoisingColored(clean_frames(f, b), None, 4, 8, 5, 15)[y:y + h, x:x + w])
         for f, b in zip(scene.r.frames, scene.r.boxes)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    flow = [dis.calc(a, b, None) for a, b in zip(g, g[1:])]
    plan, lift = script(scene, len(F)), {}
    for k in range(len(plan)) if only is None else [int(v * (len(plan) - 1)) for v in only]:
        at, star, note = plan[k]
        i = int(at)
        small = between(F[i], F[i + 1], at - i, flow[i]) if star is not None else F[i]
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        draw(img, scene, at if star is not None else i, star, note, lift)
        yield img


def render(folder, out, clips=("Outdoor.gif",)):
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for c in clips:
        for img in pictures(Scene(folder, c)):
            ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg no pudo escribir el vídeo")


def check(folder, clip="Outdoor.gif"):
    """Compara lo leído del vídeo con las posiciones medidas, que `read` no ha visto, y los porcentajes que salen de cada una."""
    scene, c = Scene(folder, clip), CLIPS[clip]
    r, s = scene.r, scene.r.start
    rows = np.loadtxt(Path(folder) / f"ground_truth/Outdoor/MOT/IMG_0{c['game']}.txt", delimiter=",")
    past, k = 60, np.round(60 + np.arange(len(r.frames)) * c["step"]).astype(int)
    t = c["first"] - past + np.arange(k[-1] + AHEAD + 5)
    near = rows[(rows[:, 0] >= t[0]) & (rows[:, 0] <= t[-1])]
    ids = [i for i in np.unique(near[:, 1]) if (near[:, 1] == i).sum() > 0.8 * len(t)]
    foot = np.stack([np.stack([np.interp(t, (q := near[near[:, 1] == i])[:, 0], q[:, 2] + q[:, 4] / 2), np.interp(t, q[:, 0], q[:, 3] + q[:, 5])], 1) for i in ids], 1)
    real = project(cv2.getPerspectiveTransform(CORNERS, COURT), foot).reshape(len(t), -1, 2)
    D = np.linalg.norm(r.xy[s:, :, None] - real[k][s:, None], axis=-1)
    who = linear_sum_assignment(np.median(D, 0))[1]   # cada jugador leído es siempre el mismo jugador real: un cambio de identidad cuenta como error
    err, real = D[:, np.arange(6), who], real[:, who]
    y = moves(Possession(0, real, [-1] * 6, r.team == 0))[k][s:]
    known = scene.side[scene.side >= 0]
    attack = r.team == (np.bincount(known).argmax() if len(known) else 0)
    X = context(Possession(0, real, [-1] * 6, attack), np.clip((np.arange(len(t)) - past) / FPS, 0, 20)).astype(np.float32)
    best = np.stack([scene.model.predict(X[:, j], np.full(len(t), -1)) for j in range(6)], 1)[k][s:]
    hit = lambda P: float((P.argmax(-1) == y).mean())
    return dict(error_m=float(np.median(err)), menos_de_medio_metro=float((err < .5).mean()), menos_de_un_metro=float((err < 1).mean()), aciertos=hit(scene.P[s:]),
                aciertos_con_posiciones_medidas=hit(best), siempre_se_queda=float((y == 0).mean()))
