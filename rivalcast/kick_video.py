"""Vídeo real de un combate de patadas: antes, la probabilidad de que llegue; después, a dónde fue y con qué pierna."""
import subprocess

import cv2
import numpy as np

from .broadcast import frames
from .kicks import ANKLES, FPS, SIDE, ZONES
from .punch_video import follow, ring, tag
from .render import GOLD, H, SOFT, W, WHITE, _i, box, pct, text


LIFTED = .25           # cuánto más alto está un pie que el otro, en troncos, para rodearlo


def said(k):
    return f"{['A la pierna', 'Al cuerpo', 'A la cabeza'][k[3]]}, {'adelantada' if k[4] else 'atrasada'}"


def panel(img, x0, name, color, p, usual, trail, shots, done, last):
    x1, y0, y1 = x0 + 700, H - 300, H - 58
    box(img, x0, y0, x1, y1, alpha=.86)
    box(img, x0, y0, x0 + 8, y1, color, 1)
    text(img, name, x0 + 28, y0 + 12, 32, WHITE, "Bold")
    text(img, last or "Próximas 4 décimas", x1 - 22, y0 + 18, 22, GOLD if last else SOFT, "Bold" if last else "Medium", "right")
    y = y0 + 62
    text(img, "Patada en camino", x0 + 28, y, 25, WHITE, "SemiBold")
    a0, a1 = x0 + 282, x1 - 120
    box(img, a0, y + 9, a1, y + 25, WHITE, .14)
    if p is None:
        text(img, "Sin localizar", x1 - 22, y, 24, SOFT, "Medium", "right")
    else:
        c = GOLD if p > .3 else WHITE
        box(img, a0, y + 9, max(a0 + (a1 - a0) * min(p, 1), a0 + 2), y + 25, c, 1)
        box(img, a0 + (a1 - a0) * usual - 1.5, y + 3, a0 + (a1 - a0) * usual + 1.5, y + 31, WHITE, 1)
        text(img, pct(p), x1 - 22, y - 5, 32, c, "Bold", "right")
    n = sum(done)
    text(img, f"Lanzadas: {n}", x0 + 28, y + 48, 25, WHITE, "SemiBold")
    for k, z in enumerate(ZONES):
        x = x0 + 282 + 140 * k
        text(img, z, x, y + 50, 21, SOFT, "Medium")
        text(img, f"{done[k]}", x + 88, y + 47, 26, GOLD if done[k] else SOFT, "Bold")
    base, top, f = y1 - 14, 52, lambda s: x1 - 24 - (x1 - x0 - 52) * s / 10
    cv2.line(img, (int(f(10)), base), (int(f(0)), base), (90, 96, 108), 1)
    pts = [np.array([_i((f(s), base - top * min(q, 1))) for s, q in run], np.int32) for run in trail if len(run) > 1]
    if pts:
        cv2.polylines(img, pts, False, color, 3, cv2.LINE_AA, 4)
    for s in shots:
        cv2.line(img, (int(f(s)), base - top - 4), (int(f(s)), base), GOLD, 3, cv2.LINE_AA)


def render(video, bout, P, usual, out, names, colors, credit, note, replays=(), slow=4, width_px=1024, still=()):
    """`replays`: [(inicio, fin)] en segundos del vídeo, que se repiten al final `slow` veces más despacio."""
    X, at, K = bout.X, bout.at, bout.events()
    shown = P.copy()
    for t in range(1, len(P)):
        shown[t] = np.where(np.isnan(P[t - 1]), P[t], P[t - 1] * .35 + P[t] * .65)      # respira, solo con el pasado
    cam = follow(X, at, np.zeros(len(at), bool), at[0], at[-1], (width_px * 9 // 16, width_px), .6)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                           "-preset", "fast", "-b:v", "7M", "-maxrate", "10M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    stills = {}

    def draw(a, f, replay=False):
        k = W / cam[a, 2]
        left, up, h = cam[a, 0] * k - W / 2, cam[a, 1] * k - H / 2, f.shape[0]
        img = cv2.warpAffine(f, np.array([[k, 0, -left], [0, k, -up]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        xy = X[a, ..., :2] * h * k - (left, up)
        for j in (0, 1):
            p = shown[a, j]
            if np.isnan(p) or np.isnan(xy[j, 0, 0]):
                continue
            unit = bout.trunk[a, j] * h * k
            hot = GOLD if p > .3 else WHITE
            foot = int(bout.foot[a, j].argmax())
            if p > .15 and np.ptp(bout.foot[a, j]) > LIFTED:
                ring(img, xy[j, ANKLES[foot]], float(np.clip(.26 * unit, 20, 60)), p * .3, hot)
            tag(img, pct(p), xy[j, SIDE, 0].mean(), xy[j, SIDE, 1].mean() - 1.05 * unit, hot, 34)
        for j, x0 in ((0, 40), (1, W - 740)):
            runs, run = [], []
            for u in range(max(a - 10 * FPS, 0), a + 1):
                if np.isnan(shown[u, j]):
                    runs, run = runs + [run], []
                else:
                    run.append(((a - u) / FPS, shown[u, j]))
            mine = [e for e in K if e[1] == j and e[0] <= a]
            new = [e for e in mine if a - e[0] <= 24]
            panel(img, x0, names[j], colors[j], None if np.isnan(shown[a, j]) else shown[a, j], usual, runs + [run], [(a - e[0]) / FPS for e in mine if a - e[0] <= 10 * FPS],
                  [sum(e[3] == z for e in mine) for z in range(3)], said(new[-1]) if new else None)
        box(img, 0, H - 48, W, H, alpha=.82)
        text(img, credit, 40, H - 38, 20, WHITE, "Medium")
        text(img, note, W - 40, H - 38, 20, WHITE, "Medium", "right")
        if replay:
            box(img, W / 2 - 250, 40, W / 2 + 250, 100, alpha=.86)
            text(img, f"Repetición, {slow} veces más lenta", W / 2, 50, 30, GOLD, "Bold", "center")
        return img

    keep = {}
    for a, (t, f) in enumerate(frames(video, FPS, at[0], at[-1] + .1, width_px)):
        if a >= len(at):
            break
        img = draw(a, f)
        ff.stdin.write(img.tobytes())
        if a in still:
            stills[a] = img
        if any(s <= at[a] <= e for s, e in replays):
            keep[a] = f.copy()
    for s, e in replays:
        for a in [a for a in sorted(keep) if s <= at[a] <= e]:
            b = draw(a, keep[a], True).tobytes()
            for _ in range(slow):
                ff.stdin.write(b)
    ff.stdin.close()
    ff.wait()
    return stills


def make(video, bout, r, out, names, credit, still=()):
    """`r`: de `exam`. Al final repite despacio la primera patada clara de cada uno, acierte o no el modelo."""
    P, (y, use) = r["P"].copy(), bout.truth()
    P[bout.gap < 1] = np.nan
    first = [next(bout.at[e[0]] for e in bout.events() if e[1] == j) for j in (0, 1) if any(e[1] == j for e in bout.events())]
    cuts = []
    for s in sorted(first):
        if cuts and s - .7 < cuts[-1][1]:
            cuts[-1] = (cuts[-1][0], s + .5)
        else:
            cuts.append((s - .7, s + .5))
    return render(video, bout, P, float(y[use].mean()), out, names, [(70, 140, 255), (255, 84, 70)], credit,
                  "Aprendido de kárate en laboratorio, ajustado con el resto del combate · Rayas: patadas", cuts, still=still)
