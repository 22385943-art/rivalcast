"""Vídeo real de un combate de patadas. Antes: si viene una, y cuál (pierna, tipo y altura). Después: la que fue, medida."""
import subprocess

import cv2
import numpy as np

from .broadcast import frames
from .kicks import ANKLES, FPS, SIDE, ZONES
from .kinds import KINDS, kicks_of
from .punch_video import follow, ring, tag
from .render import GOLD, H, SOFT, W, WHITE, _i, box, pct, text

LIFTED = .25          # cuánto más alto está un pie que el otro, en troncos, para rodearlo
TALL = 408            # alto de los paneles, desde abajo
ALERT = .25           # a partir de aquí se nombra el golpe junto al peleador
NOTE = "Aprendido en laboratorio y en los otros combates · Marca blanca: lo normal · Rayas: patadas"
COLORS = [(70, 140, 255), (255, 84, 70)]


def name_of(kind, lead, zone):
    """'Circular atrasada a la cabeza'. Lo que no se pudo medir, no se dice."""
    a = ["Patada" if kind is None else KINDS[kind], {None: "", True: "adelantada", False: "atrasada"}[lead], ["a la pierna", "al cuerpo", "a la cabeza"][zone]]
    return " ".join(v for v in a if v)


def likely(lead, kind, zone):
    return name_of(int(np.argmax(kind)), bool(lead > .5), int(np.argmax(zone)))


def row(img, x0, x1, y, title, names, P):
    """Una pregunta: cada respuesta con su barra y su porcentaje. La más probable, en blanco."""
    text(img, title, x0, y + 3, 21, SOFT, "Medium")
    a = x0 + 92
    w = (x1 - a) / len(names)
    for k, (n, p) in enumerate(zip(names, P)):
        x, on = a + w * k, np.isfinite(p) and p == np.nanmax(P)
        text(img, n, x, y, 21, WHITE if on else SOFT, "SemiBold" if on else "Medium")
        text(img, pct(p) if np.isfinite(p) else "–", x + w - 16, y - 2, 23, WHITE if on else SOFT, "Bold" if on else "Medium", "right")
        box(img, x, y + 30, x + w - 16, y + 35, WHITE, .14)
        if np.isfinite(p):
            box(img, x, y + 30, x + max((w - 16) * p, 1), y + 35, WHITE if on else SOFT, 1)


def panel(img, x0, name, color, now, usual, trail, shots, last):
    x1, y0, y1 = x0 + 760, H - TALL, H - 58
    box(img, x0, y0, x1, y1, alpha=.88)
    box(img, x0, y0, x0 + 8, y1, color, 1)
    text(img, name, x0 + 28, y0 + 12, 31, WHITE, "Bold")
    text(img, f"Patea {now['pace']:.1f} veces lo normal".replace(".", ","), x1 - 22, y0 + 18, 22, SOFT, "Medium", "right")
    blank = np.isnan(now["coming"])
    for y, title, p, mark in ((y0 + 60, "Patada en camino", now["coming"], usual[0]), (y0 + 102, "Próximo segundo", now["soon"], usual[1])):
        a0, a1 = x0 + 282, x1 - 120
        text(img, title, x0 + 28, y, 25, WHITE, "SemiBold")
        box(img, a0, y + 9, a1, y + 25, WHITE, .14)
        if np.isnan(p):
            text(img, "Sin localizar" if title.startswith("Patada") else "–", x1 - 22, y, 24, SOFT, "Medium", "right")
            continue
        c = GOLD if p > ALERT else WHITE
        box(img, a0, y + 9, max(a0 + (a1 - a0) * min(p, 1), a0 + 2), y + 25, c, 1)
        box(img, a0 + (a1 - a0) * mark - 1.5, y + 3, a0 + (a1 - a0) * mark + 1.5, y + 31, WHITE, 1)
        text(img, pct(p), x1 - 22, y - 5, 32, c, "Bold", "right")
    y0 += 42
    row(img, x0 + 28, x1, y0 + 108, "Pierna", ["Adelantada", "Atrasada"], [np.nan] * 2 if blank else [now["lead"], 1 - now["lead"]])
    row(img, x0 + 28, x1, y0 + 154, "Tipo", KINDS, [np.nan] * 3 if blank else now["kind"])
    row(img, x0 + 28, x1, y0 + 200, "Altura", ["Pierna", "Cuerpo", "Cabeza"], now["zone"])
    if last:
        text(img, "Ha lanzado: " + last, x0 + 28, y0 + 258, 25, GOLD, "Bold")
    else:
        base, top, f = y1 - 12, 38, lambda s: x1 - 24 - (x1 - x0 - 52) * s / 8
        cv2.line(img, (int(f(8)), base), (int(f(0)), base), (90, 96, 108), 1)
        pts = [np.array([_i((f(s), base - top * min(q, 1))) for s, q in run], np.int32) for run in trail if len(run) > 1]
        if pts:
            cv2.polylines(img, pts, False, color, 3, cv2.LINE_AA, 4)
        for s in shots:
            cv2.line(img, (int(f(s)), base - top - 2), (int(f(s)), base), GOLD, 3, cv2.LINE_AA)


def calm(P, keep=.35):
    """El número respira en vez de parpadear; solo con el pasado."""
    out = P.copy()
    for t in range(1, len(P)):
        out[t] = np.where(np.isnan(out[t - 1]), P[t], np.where(np.isnan(P[t]), np.nan, out[t - 1] * keep + P[t] * (1 - keep)))
    return out


class Shot:
    """Un tramo de un combate, listo para dibujar. `said`: de `What`. El encuadre sigue a los dos."""

    def __init__(self, video, bout, said, start, end, names, credit, usual=(.04, .06), width=1024, closest=.42):
        self.video, self.b, self.start, self.end, self.names, self.credit, self.usual, self.width = video, bout, start, end, names, credit, usual, width
        self.S, self.K = {k: calm(v) for k, v in said.items()}, kicks_of(bout)
        self.cam = follow(bout.X, bout.at, np.zeros(len(bout.at), bool), start, end, (width * 9 // 16, width), .44, closest)

    def draw(self, n, a, f, note, slow=0):
        b, S = self.b, self.S
        k = W / self.cam[n, 2]
        left, up, h = self.cam[n, 0] * k - W / 2, self.cam[n, 1] * k - H / 2, f.shape[0]
        img = cv2.warpAffine(f, np.array([[k, 0, -left], [0, k, -up]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        xy, bright = b.X[a, ..., :2] * h * k - (left, up), []
        for j in (0, 1):
            p = S["coming"][a, j]
            if np.isnan(p) or np.isnan(xy[j, 0, 0]):
                continue
            unit, hot, foot = b.trunk[a, j] * h * k, GOLD if p > ALERT else WHITE, int(b.foot[a, j].argmax())
            if p > .12 and np.ptp(b.foot[a, j]) > LIFTED:
                ring(img, xy[j, ANKLES[foot]], float(np.clip(.26 * unit, 20, 56)), p * .3, hot)
            bright.append((j, p, xy[j, SIDE, 0].mean(), xy[j, SIDE, 1].mean() - 1.05 * unit, hot))
        if len(bright) == 2 and abs(bright[0][2] - bright[1][2]) < 600:              # que un rótulo no pise al otro
            low = max(bright, key=lambda v: v[3])
            bright = [v if v[0] == low[0] else (*v[:3], min(v[3], max(low[3], 72) - 52), v[4]) for v in bright]
        for j, p, x, y, hot in bright:
            what = f"Patada {pct(p)} · {likely(S['lead'][a, j], S['kind'][a, j], S['zone'][a, j])}" if p > ALERT and np.isfinite(S["lead"][a, j]) else None
            tag(img, what or pct(S["coming"][a, j]), x, max(y, 20), hot, 30 if what else 32)
        for j, x0 in ((0, 40), (1, W - 800)):
            runs, run = [], []
            for u in range(max(a - 8 * FPS, 0), a + 1):
                if np.isnan(S["coming"][u, j]):
                    runs, run = runs + [run], []
                else:
                    run.append(((a - u) / FPS, S["coming"][u, j]))
            mine = [e for e in self.K if e["j"] == j and e["i"] <= a]
            last = mine[-1] if mine and a - mine[-1]["i"] <= 30 else None
            panel(img, x0, self.names[j], COLORS[j], {q: S[q][a, j] for q in S}, self.usual, runs + [run], [(a - e["i"]) / FPS for e in mine if a - e["i"] <= 8 * FPS],
                  name_of(last["kind"], last["lead"], last["zone"]).lower() if last else None)
        box(img, 0, H - 48, W, H, alpha=.82)
        text(img, self.credit, 40, H - 38, 20, WHITE, "Medium")
        text(img, note, W - 40, H - 38, 20, WHITE, "Medium", "right")
        if slow:
            box(img, W / 2 - 150, H - TALL, W / 2 + 150, H - TALL + 60, alpha=.88)
            text(img, f"Repetición a 1/{slow}", W / 2, H - TALL + 12, 28, GOLD, "Bold", "center")
        return img


def film(shots, out, note, replays=(), slow=4, still=()):
    """`shots`: [Shot]. `replays`: [(qué Shot, inicio, fin)], detrás de él y más despacio. `still`: segundos del vídeo final que se devuelven."""
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                           "-preset", "fast", "-b:v", "7M", "-maxrate", "10M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    n, seen, want = 0, {}, {round(s * 30) for s in still}

    def put(img, times=1):
        nonlocal n
        for _ in range(times):
            ff.stdin.write(img.tobytes())
            if n in want:
                seen[n / 30] = img.copy()
            n += 1

    for m, s in enumerate(shots):
        again = [r[1:] for r in replays if r[0] == m]
        keep = []
        for i, (t, f) in enumerate(frames(s.video, FPS, s.start, s.end, s.width)):
            a = int(np.abs(s.b.at - t).argmin())
            if i >= len(s.cam):
                break
            put(s.draw(i, a, f, note))
            if any(lo <= t <= hi for lo, hi in again):
                keep.append((i, a, f.copy()))
        for i, a, f in keep:
            put(s.draw(i, a, f, note, slow), slow)
    ff.stdin.close()
    ff.wait()
    return seen
