"""Vídeo de una pelea real con la probabilidad de cada mano pegada a su guante, fotograma a fotograma."""
import subprocess

import cv2
import numpy as np

from .broadcast import frames
from .punches import CLASSES_ES, FPS, SHOULDERS, WRISTS, size, usable
from .render import GOLD, H, INK, SOFT, W, WHITE, _i, box, pct, text, width

ROWS = CLASSES_ES + ["Patada"]
FULL = 0.3                                            # probabilidad que llena la barra o el aro


def steady(X, cut, longest=5):
    """Solo para dibujar: une huecos cortos y quita el temblor mirando a los dos lados. Los porcentajes no usan esto."""
    X = np.array(X, float)
    T, start = len(X), np.flatnonzero(np.r_[True, cut[1:], True])
    out = np.full_like(X, np.nan)
    w = np.array([1, 3, 4, 3, 1], float)
    for a, b in zip(start[:-1], start[1:]):
        for j in (0, 1):
            see = np.flatnonzero(~np.isnan(X[a:b, j, 0, 0]))
            if len(see) < 2:
                continue
            for run in np.split(see, np.flatnonzero(np.diff(see) > longest) + 1):
                if len(run) < 2:
                    continue
                t = np.arange(run[0], run[-1] + 1)
                Y = np.stack([np.interp(t, run, c) for c in X[a + run, j].reshape(len(run), -1).T], 1)
                Z = np.pad(Y, ((2, 2), (0, 0)), "edge")
                out[a + t, j] = sum(k * Z[i:i + len(t)] for i, k in enumerate(w / w.sum())).reshape(-1, 17, 3)
    return out


def ring(img, c, r, p, color):
    cv2.ellipse(img, _i(c), _i((r, r)), 0, 0, 360, INK, max(4, int(r * .30)), cv2.LINE_AA, 4)
    cv2.ellipse(img, _i(c), _i((r, r)), 0, 0, 360, (120, 126, 138), max(2, int(r * .12)), cv2.LINE_AA, 4)
    cv2.ellipse(img, _i(c), _i((r, r)), -90, 0, 360 * min(p / FULL, 1), color, max(3, int(r * .22)), cv2.LINE_AA, 4)


def tag(img, s, x, y, color, px=30):
    w = width(s, px, "Bold") + 18
    x, y = float(np.clip(x, w / 2 + 6, W - w / 2 - 6)), float(np.clip(y, 6, H - 300))
    box(img, x - w / 2, y, x + w / 2, y + px * 1.3 + 4, alpha=.82)
    text(img, s, x, y + 1, px, color, "Bold", "center")


def panel(img, x0, d):
    """d: name, color, p (3 o 4,) o None, usual, trail [(hace s, p)], shots [(hace s, clase)], now. La cuarta es la patada."""
    x1, y0, y1 = x0 + 660, H - 268 - 46 * (len(d["usual"]) - 3), H - 58
    box(img, x0, y0, x1, y1, alpha=.86)
    box(img, x0, y0, x0 + 8, y1, d["color"], 1)
    text(img, d["name"], x0 + 28, y0 + 12, 32, WHITE, "Bold")
    text(img, d["now"] or d["note"], x1 - 22, y0 + 18, 22, GOLD if d["now"] else SOFT, "Bold" if d["now"] else "Medium", "right")
    if d["p"] is None:
        text(img, d["missing"], x0 + 28, y0 + 78, 26, SOFT, "Medium")
    else:
        for k in range(1, len(d["usual"])):
            y, p, u = y0 + 62 + 46 * (k - 1), d["p"][k], d["usual"][k]
            c = GOLD if p > 1.5 * u else WHITE
            a0, a1 = x0 + 262, x1 - 112
            f = lambda v: a0 + (a1 - a0) * min(v / FULL, 1)
            text(img, ROWS[k], x0 + 28, y, 25, WHITE, "SemiBold")
            box(img, a0, y + 9, a1, y + 25, WHITE, .14)
            box(img, a0, y + 9, max(f(p), a0 + 2), y + 25, c, 1)
            box(img, f(u) - 1.5, y + 3, f(u) + 1.5, y + 31, WHITE, 1)
            text(img, pct(p), x1 - 22, y - 5, 32, c, "Bold", "right")
    # los últimos diez segundos: lo que decía y los golpes que de verdad hubo
    base, top, f = y1 - 14, 40, lambda s: x1 - 24 - (x1 - x0 - 52) * s / 10
    cv2.line(img, (int(f(10)), base), (int(f(0)), base), (90, 96, 108), 1)
    pts = [np.array([_i((f(s), base - top * min(p / (1.5 * FULL), 1))) for s, p in run], np.int32) for run in d["trail"] if len(run) > 1]
    if pts:
        cv2.polylines(img, pts, False, d["color"], 3, cv2.LINE_AA, 4)
    for s, k in d["shots"]:
        cv2.line(img, (int(f(s)), base - top - 4), (int(f(s)), base), GOLD, 3, cv2.LINE_AA)


def follow(X, at, cut, start, end, shape=(1080, 1920), fill=0.52, closest=0.42):
    """(n, 3): centro y ancho del encuadre en cada fotograma a 30 por segundo, para acercarse a dos peleadores lejanos sin brusquedad."""
    h, w = shape
    S = steady(X, cut)
    t = np.arange(int(round((end - start) * 30)) + 2) / 30 + start
    q = np.concatenate([S[:, j][:, [0, 15, 16], :2] for j in (0, 1)], 1) * h
    ok = ~np.isnan(q).any((1, 2)) & (at > start - 2) & (at < end + 2)
    lo, hi = q[ok].min(1), q[ok].max(1)
    want = np.stack([(lo + hi)[:, 0] / 2, (lo + hi)[:, 1] / 2, np.maximum((hi - lo)[:, 1] / fill * w / h, (hi - lo)[:, 0] / 0.6)], 1)
    C = np.stack([np.interp(t, at[ok], c) for c in want.T], 1)
    k = np.hanning(75) / np.hanning(75).sum()
    C = np.stack([np.convolve(np.pad(c, 37, "edge"), k, "valid") for c in C.T], 1)
    C[:, 2] = np.clip(C[:, 2], closest * w, w)
    half = C[:, 2:] / 2 * np.array([1, h / w])
    C[:, 1] += 0.16 * C[:, 2] * h / w                 # deja sitio abajo para los paneles
    C[:, :2] = np.clip(C[:, :2], half, np.array([w, h]) - half)
    return C


def render(video, r, P, out, start, end, names, colors, usual, credit, note, still=(), camera=None, width_px=720):
    """`r`: Round · `P`: (T, 2, 3) de `PunchModel.predict` · start, end: segundos del vídeo. Devuelve los fotogramas pedidos en `still`."""
    X = steady(r.X, r.cut)
    S = size(np.nan_to_num(X))
    shown = np.where(r.ok[:, None, None], P, np.nan)
    said = shown.copy()
    for t in range(1, len(said)):                     # el número respira, no parpadea; solo con el pasado
        if not np.isnan(said[t - 1]).any() and not r.jump[t]:
            said[t] = said[t - 1] + 0.45 * (shown[t] - said[t - 1])
    n = int(round((end - start) * 30))
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                           "-ss", str(start), "-t", str(end - start), "-i", str(video), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "fast",
                           "-b:v", "7M", "-maxrate", "10M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    stills = {}
    for i, (t, f) in enumerate(frames(video, 30, start, end, width_px)):
        k, left, cropped = W / f.shape[1], 0, 0
        if camera is None:
            img = cv2.resize(f, (W, round(f.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
            cropped = (img.shape[0] - H) // 2
            img = img[cropped:cropped + H].copy()
        else:
            cx, cy, wide = camera[min(i, len(camera) - 1)]
            k = W / wide
            left, cropped = cx * k - W / 2, cy * k - H / 2
            img = cv2.warpAffine(f, np.array([[k, 0, -left], [0, k, -cropped]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        a = int(np.clip(np.searchsorted(r.at, t + 1e-4) - 1, 0, len(r.at) - 1))
        b = min(a + 1, len(r.at) - 1)
        w = 0.0 if r.cut[b] else float(np.clip((t - r.at[a]) * FPS, 0, 1))
        now = X[a] * (1 - w) + X[b] * w
        now = np.where(np.isnan(now), X[a], now)
        now[..., :2] = now[..., :2] * f.shape[0] * k - (left, cropped)
        p = said[a]
        for j in (0, 1):
            if np.isnan(p[j, 0]) or np.isnan(now[j, 0, 0]):
                continue
            unit = S[a, j] * f.shape[0] * k
            chest = now[j, SHOULDERS, :2].mean(0)
            tags = []
            for h in (0, 1):
                q = now[j, WRISTS[h]]
                if q[2] < 0.2 or not unit > 10:
                    continue
                c = 1 if h == r.lead[j] else 2
                g = q[:2] + 0.35 * (q[:2] - now[j, WRISTS[h] - 2, :2])      # el guante queda un poco más allá de la muñeca
                hot = GOLD if p[j, c] > 1.5 * usual[j][c] else WHITE
                rad = float(np.clip(0.24 * unit, 15, 52))
                ring(img, g, rad, p[j, c], hot)
                low = g[1] > chest[1] + 0.35 * unit
                tags.append([g[0], g[1] + (rad + 6 if low else -rad - 50), pct(p[j, c]), hot])
            px = int(np.clip(0.26 * unit, 24, 34))
            if len(tags) == 2 and abs(tags[0][1] - tags[1][1]) < 1.6 * px:   # que un número no tape al otro
                tags.sort(key=lambda v: v[0])
                need = (width(tags[0][2], px, "Bold") + width(tags[1][2], px, "Bold")) / 2 + 24
                lack = max(need - (tags[1][0] - tags[0][0]), 0) / 2
                tags[0][0], tags[1][0] = tags[0][0] - lack, tags[1][0] + lack
                tags[0][1] = tags[1][1] = min(tags[0][1], tags[1][1])
            for x, y, label, hot in tags:
                tag(img, label, x, y, hot, px)
        for x0, j in ((40, 0), (W - 700, 1)):          # cada uno en su sitio siempre, aunque cambien de lado
            back = max(a - 10 * FPS, 0)
            runs, run = [], []
            for u in range(back, a + 1):
                if np.isnan(said[u, j, 0]):
                    runs, run = runs + [run], []
                else:
                    run.append(((a - u) / FPS, 1 - said[u, j, 0]))
            shots = [((a - e[0]) / FPS, e[2]) for e in r.events if e[1] == j and back <= e[0] <= a]
            new = [e for e in r.events if e[1] == j and 0 <= a - e[0] <= 9]
            say = f"{CLASSES_ES[new[-1][2]].replace('Mano a', 'A')} {'a la cabeza' if new[-1][3] else 'al cuerpo'}" if new else None
            panel(img, x0, dict(name=names[j], color=colors[j], p=None if np.isnan(p[j, 0]) else p[j], usual=usual[j], trail=runs + [run], shots=shots,
                                now=say, note="Próximo segundo", missing="Sin localizar"))
        box(img, 0, H - 48, W, H, alpha=.82)
        text(img, credit, 40, H - 38, 20, WHITE, "Medium")
        text(img, note, W - 40, H - 38, 20, WHITE, "Medium", "right")
        ff.stdin.write(img.tobytes())
        if i in still:
            stills[i] = img
        if i >= n:
            break
    ff.stdin.close()
    ff.wait()
    return stills


def from_bout(model, rounds, n, video, out, start, end, credit="", colors=((70, 140, 255), (255, 205, 50)), still=()):
    """El vídeo del asalto `n` de un combate. La marca blanca es su media en los asaltos anteriores o, en el primero, la general."""
    P = model.predict(rounds[n], rounds[:n])
    before = [np.concatenate([model.predict(r, rounds[:i])[usable(r), j] for i, r in enumerate(rounds[:n])]).mean(0) if n else model.base for j in (0, 1)]
    note = f"No visto al entrenar · Marca blanca: {'su media en los asaltos anteriores' if n else 'la media general'} · Rayas doradas: golpes que detecta"
    return render(video, rounds[n], P, out, start, end, [w.split("-")[0].capitalize() for w in rounds[n].who], colors, before, credit, note, still)
