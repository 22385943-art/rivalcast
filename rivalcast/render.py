"""Gráficos sobre la imagen real de la pelea. Nada tapa a los peleadores ni sustituye al vídeo."""
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .kinematics import DETECT_DELAY, ema
from .model import conditions, describe
from .schema import (LAN, LEL, LHIP, LKN, LSH, LWR, RAN, REL, RHIP, RKN, RSH, RWR)

W, H = 1920, 1080
INK, WHITE, SOFT = (12, 14, 18), (255, 255, 255), (196, 202, 212)
GOLD = (255, 196, 61)
FONTS = Path(__file__).resolve().parent.parent / "assets"
CHAIN = {("L", "hand"): (LSH, LEL, LWR), ("R", "hand"): (RSH, REL, RWR),
         ("L", "leg"): (LHIP, LKN, LAN), ("R", "leg"): (RHIP, RKN, RAN)}


@lru_cache(8192)
def _sprite(s, size, weight):
    f = ImageFont.truetype(str(FONTS / f"Inter-{weight}.otf"), size)
    im = Image.new("L", (int(f.getlength(s)) + 4, int(size * 1.3)), 0)
    ImageDraw.Draw(im).text((0, 0), s, font=f, fill=255)
    return np.asarray(im)


def width(s, size, weight="SemiBold"):
    return _sprite(s, size, weight).shape[1]


def text(img, s, x, y, size, color=WHITE, weight="SemiBold", align="left", alpha=1.0):
    m = _sprite(s, size, weight)
    h, w = m.shape
    x, y = int(x - (w if align == "right" else w / 2 if align == "center" else 0)), int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 > x0 and y1 > y0:
        a = (m[y0 - y:y1 - y, x0 - x:x1 - x, None] * alpha).astype(np.uint16)
        roi = img[y0:y1, x0:x1]
        roi[:] = ((roi * (255 - a) + np.array(color, np.uint16) * a) // 255).astype(np.uint8)


def box(img, x0, y0, x1, y1, color=INK, alpha=0.78):
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), img.shape[1]), min(int(y1), img.shape[0])
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0, roi)


def _i(p):
    return tuple(int(round(v * 16)) for v in p)


def pct(p):
    return "<1%" if p < 0.01 else f"{100 * p:.0f}%"


@lru_cache(2)
def _bottom_shade(h):
    g = np.ones((H, 1, 1), np.float32)
    g[H - h:, 0, 0] = np.linspace(1, 0.12, h) ** 0.8
    return (np.repeat(np.repeat(g, W, 1), 3, 2) * 255).astype(np.uint8)


class Graphics:
    """Dibuja un fotograma. Guarda solo lo necesario para que nada salte de sitio."""

    def __init__(self):
        self.spot, self.at, self.wait = None, None, 0

    @staticmethod
    def _samples(p):
        """Puntos repartidos por todo el cuerpo, para no taparlo."""
        k = np.linspace(0, 1, 5)[:, None]
        seg = [(LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR), (LHIP, LKN), (LKN, LAN), (RHIP, RKN), (RKN, RAN), (LSH, LHIP), (RSH, RHIP), (0, LSH), (0, RSH)]
        return np.concatenate([p[a, :2] * (1 - k) + p[b, :2] * k for a, b in seg])

    def draw(self, rgb, me, opp, mask, d):
        """me, opp: (17, 3) en píxeles del lienzo · mask: silueta 0-1 o None · d: datos (ver `render`)."""
        img = rgb
        clean = rgb.copy() if mask is not None else None
        hip, ohip = me[[LHIP, RHIP], :2].mean(0), opp[[LHIP, RHIP], :2].mean(0)
        size = np.linalg.norm(me[[LSH, RSH], :2].mean(0) - hip) / 0.29              # altura aproximada en píxeles
        rows = d["rows"] if d["readable"] else []
        # ---- aro en el suelo, por detrás del peleador
        feet = me[[LAN, RAN]]
        if rows and feet[:, 2].min() > 0.3 and np.ptp(feet[:, 1]) < 0.16 * size and feet[:, 1].max() < H - 150:
            c = feet[:, :2].mean(0) + (0, 0.03 * size)
            r = max(np.ptp(feet[:, 0]) * 0.8, 0.20 * size)
            cv2.ellipse(img, _i(c), _i((r, r * 0.24)), 0, 0, 360, GOLD, max(2, int(size * .008)), cv2.LINE_AA, 4)
            if mask is not None:                                          # las piernas quedan por delante del aro
                k = np.clip((mask - 0.4) / 0.2, 0, 1)[..., None]
                np.copyto(img, (img * (1 - k) + clean * k).astype(np.uint8))
        # ---- el miembro que más probablemente va a usar se ilumina
        if rows and rows[0]["limb"] and rows[0]["p"] >= 0.06:
            pts = np.array([_i(me[j, :2]) for j in CHAIN[rows[0]["limb"]]], np.int32)
            glow = np.zeros((H // 4, W // 4), np.uint8)
            cv2.polylines(glow, [pts // 4], False, 255, max(3, int(size * .075 / 4)), cv2.LINE_AA, 4)
            glow = cv2.GaussianBlur(glow, (0, 0), max(1.5, size * .022 / 4))
            glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                glow = cv2.multiply(glow, cv2.convertScaleAbs(np.clip((mask - 0.3) / 0.3, 0, 1), alpha=255), scale=1 / 255)
            k = min(0.20 + 1.6 * rows[0]["p"], 0.75)
            tint = cv2.merge([cv2.convertScaleAbs(glow, alpha=k * c / 255) for c in GOLD])
            cv2.add(img, tint, img)
        if clean is not None:
            hard = np.clip((cv2.GaussianBlur(mask, (0, 0), max(1.0, size * .004)) - 0.45) / 0.2, 0, 1)
            # borde dorado fino: separa al peleador analizado del otro
            edge = cv2.dilate(hard, np.ones((3, 3), np.uint8), iterations=max(1, int(size * .004))) - hard
            e = cv2.GaussianBlur(edge, (0, 0), 1.2)[..., None] * 0.85
            np.copyto(img, (img * (1 - e) + np.array(GOLD) * e).astype(np.uint8))
        # ---- fichas junto al peleador, en el lado contrario al rival
        cw, ch = 372, 296
        body = np.concatenate([self._samples(me), self._samples(opp)])
        back = -1 if ohip[0] > hip[0] else 1
        near = (me[:, 0].min() if back < 0 else me[:, 0].max()) + back * 0.10 * size - (cw if back < 0 else 0)
        level = me[[LSH, RSH], 1].mean() - 0.12 * size
        lo, hi = 40, H - 180 - ch
        spots = {"near": (np.clip(near, 24, W - cw - 24), np.clip(level, lo, hi))}
        for sx, x in (("l", 24), ("r", W - cw - 24)):
            for sy, y in (("t", lo), ("b", hi)):
                spots[sx + sy] = (x, y)

        def cost(k):                                                   # cuánto cuerpo taparía, y cuánto se aleja de él
            x, y = spots[k]
            inside = (body[:, 0] > x - 20) & (body[:, 0] < x + cw + 20) & (body[:, 1] > y - 20) & (body[:, 1] < y + ch + 20)
            return 3 * inside.sum() + (0 if k == "near" else 2 + 2 * abs(x + cw / 2 - hip[0]) / W)

        best = min(spots, key=cost)
        self.wait = self.wait + 1 if best != self.spot and cost(best) + 2 < cost(self.spot or best) else 0
        if self.spot is None or self.wait > 12:                       # solo se muda si compensa durante un rato
            self.spot, self.wait = best, 0
        goal = np.array(spots[self.spot], float)
        self.at = goal if self.at is None else self.at + 0.12 * (goal - self.at)
        x0, self.top = int(self.at[0]), self.at[1]
        for n, r in enumerate(rows[:3]):
            big = n == 0
            y = self.top + (0 if big else 128 + (n - 1) * 84)
            h = 116 if big else 72
            box(img, x0, y, x0 + cw, y + h, alpha=.82)
            bar = GOLD if big else SOFT
            cv2.rectangle(img, (x0, int(y + h) - 5), (int(x0 + cw * min(r["p"] / 0.6, 1)), int(y + h) - 1), bar, -1)
            if big:
                text(img, pct(r["p"]), x0 + 20, y + 6, 58, GOLD, "Bold")
                if r["base"] > 0.004 and r["p"] / r["base"] > 1.5:
                    text(img, f"×{r['p'] / r['base']:.1f} de lo normal".replace(".", ","), x0 + cw - 18, y + 32, 19, WHITE, align="right")
                text(img, r["name"], x0 + 20, y + 74, 24)
            else:
                text(img, pct(r["p"]), x0 + 20, y + 15, 32, WHITE, "Bold")
                text(img, r["name"], x0 + cw - 18, y + 22, 21, SOFT, align="right")
        # ---- faldón
        cv2.multiply(img, _bottom_shade(300), img, 1 / 255)
        base = H - 128
        cv2.rectangle(img, (64, base), (70, base + 84), GOLD, -1)
        text(img, d["name"], 90, base - 8, 46, WHITE, "Bold")
        text(img, d.get("subtitle", "Qué hará en el próximo segundo"), 90, base + 52, 24, SOFT, "Regular")
        if not d["readable"]:
            text(img, "Plano sin lectura fiable", W / 2, base + 24, 26, SOFT, align="center")
        elif d.get("done"):
            q = d["done"]
            text(img, "Lo ha hecho", W / 2, base - 8, 22, GOLD, align="center", alpha=q["alpha"])
            text(img, f"{q['name']}. Le dábamos un {pct(q['p'])}", W / 2, base + 24, 32, WHITE, "SemiBold", "center", q["alpha"])
        elif d.get("habit"):
            q = d["habit"]
            text(img, f"{q['when']}: {q['what']}", W / 2, base - 4, 30, WHITE, "SemiBold", "center")
            text(img, f"{q['p']} de las veces. Visto {q['n']} veces, lo normal es {q['base']}", W / 2, base + 42, 23, SOFT, "Regular", "center")
        if rows:
            xr, bw, w = W - 64, 300, rows[0]["own"]
            text(img, "Peso de cada fuente", xr - bw, base - 4, 22, SOFT, "Regular")
            mid = int(xr - bw + bw * w)
            cv2.rectangle(img, (xr - bw, base + 32), (mid - 2, base + 44), GOLD, -1)
            cv2.rectangle(img, (mid + 2, base + 32), (xr, base + 44), SOFT, -1)
            text(img, f"Él {100 * w:.0f}%", xr - bw, base + 56, 22, GOLD)
            text(img, f"Similares {100 - round(100 * w)}%", xr, base + 56, 22, SOFT, align="right")
        return img


def limb_of(tag, lead_is_left):
    """'rear_leg' + guardia -> ('L'|'R', 'leg')"""
    if tag == "body":
        return None
    s, part = tag.split("_")
    return ("L" if (s == "lead") == lead_is_left else "R"), part


def render(m, i, model, patterns, video, out, t0=0.0, t1=None, name=None, pose=None, crf=17):
    """Escribe el vídeo original con los gráficos encima. `m`: Moments de la pelea · `i`: a quién se analiza."""
    fps, f0 = m.fps, int(t0 * m.fps)
    VARIANTS, FAMILIES = m.sport.variants, m.sport.families
    f1 = min(m.T, int((t1 or 1e9) * fps))
    warm = max(0, f0 - int(2 * fps))
    fr = np.arange(warm, f1)
    P, own = model.predict(m, i, fr)
    VP = model.predict_variants(m, i, fr)
    base = model.base[m.fighters[i]]
    fam_of = [(a, v) for a in range(len(VARIANTS)) for v in range(len(VARIANTS[a]))]
    Q = ema(np.stack([P[:, a] * VP[a][:, v] for a, v in fam_of], 1), fps, 0.12)
    fav = model.usual_variants(m.fighters[i])
    B = np.array([base[a] * fav[a][v] for a, v in fam_of])
    own = ema(own, fps, 0.25)
    conds, readable = conditions(m, i), m.readable(np.arange(m.T))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No puedo abrir {video}")
    vw, vh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    sc = min(W / vw, H / vh)
    off = np.array([(W - vw * sc) / 2, (H - vh * sc) / 2])
    seg = str(Path(out).with_suffix(".mp4"))
    a0 = m.tape.frames[f0] / (cap.get(cv2.CAP_PROP_FPS) or fps)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.5f}",
                           "-i", "-", "-ss", f"{a0:.3f}", "-t", f"{(f1 - f0) / fps:.3f}", "-i", str(video), "-map", "0:v", "-map", "1:a?",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-c:a", "aac",
                           "-movflags", "+faststart", seg], stdin=subprocess.PIPE)
    g, order, hold, habit, habit_until, done = Graphics(), [], 0, None, 0, None
    xy = ema(m.xy, fps, 0.03)
    pos = -1
    for t in range(f0, f1):
        want = int(m.tape.frames[t])
        if want != pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
        ok, bgr = cap.read()
        pos = want
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas = np.zeros((H, W, 3), np.uint8)
        big = cv2.resize(rgb, (int(vw * sc), int(vh * sc)), interpolation=cv2.INTER_LINEAR if sc >= 1 else cv2.INTER_AREA)
        ox, oy = off.astype(int)
        canvas[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
        k = t - warm
        kp = [np.concatenate([xy[t, j] * sc + off, m.tape.px[t, j, :, 2:]], 1) for j in (0, 1)]
        mask = None
        if pose is not None and readable[t]:
            p, q = (pose.landmarks(rgb, _roi(m.tape.px[t, j])) for j in (i, 1 - i))
            if p is not None:
                mask = pose.full_mask(p, rgb.shape)
                if q is not None:                                 # lo que es más del rival que suyo, fuera
                    rival = pose.full_mask(q, rgb.shape)
                    mask = np.where(rival > mask, 0, mask).astype(np.float32)
                mask = cv2.resize(mask, (big.shape[1], big.shape[0]))
                mask = cv2.copyMakeBorder(mask, oy, H - oy - big.shape[0], ox, W - ox - big.shape[1], cv2.BORDER_CONSTANT, value=0)
        new = list(np.argsort(-Q[k])[:3])
        hold -= 1
        if not order or (new != order and hold <= 0 and (Q[k][new[0]] > 1.12 * Q[k][order[0]] or set(new) != set(order))):
            order, hold = new, int(0.35 * fps)
        lead_left = m.stance[t, i] == 0
        rows = [dict(name=VARIANTS[fam_of[c][0]][fam_of[c][1]][1], p=float(Q[k, c]), base=float(B[c]), own=float(own[k, fam_of[c][0]]),
                     limb=limb_of(VARIANTS[fam_of[c][0]][fam_of[c][1]][2], lead_left)) for c in order]
        for o, pk, a, v in m.events[i]:                       # lo que ha hecho y lo que le dábamos justo antes
            if pk + int(DETECT_DELAY * fps) == t:
                c, q = fam_of.index((a, v)), max(0, o - int(0.2 * fps) - warm)
                done = (t, dict(name=VARIANTS[a][v][1], p=float(Q[q, c])))
        shown = None
        if done and t - done[0] < 1.4 * fps:
            shown = dict(done[1], alpha=float(np.clip(min((t - done[0] + 1) / (.12 * fps), (1.4 * fps - (t - done[0])) / (.25 * fps)), 0, 1)))
        live = next((d for d in patterns if conds[d["cond"]][t]), None)
        if live:
            habit, habit_until = live, t + int(0.7 * fps)
        h = None
        if habit and t < habit_until:
            h = dict(when=describe(habit["cond"], m.sport), what=VARIANTS[habit["action"]][habit["variant"]][1].lower() if habit["variant_share"] > .5 else FAMILIES[habit["action"]].lower(),
                     p=f"{100 * habit['p']:.0f}% (entre {100 * habit['low']:.0f} y {100 * habit['high']:.0f})", n=habit["n"], base=pct(habit["base"]))
        g.draw(canvas, kp[i], kp[1 - i], mask, dict(name=name or m.fighters[i], rows=rows, readable=bool(readable[t]), done=shown, habit=h))
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg no pudo escribir el vídeo")


def _roi(px):
    from .blaze import BlazePose
    hip, sh = px[[LHIP, RHIP], :2].mean(0), px[[LSH, RSH], :2].mean(0)
    ext = max(np.linalg.norm(px[:, :2] - hip, axis=1).max(), 1.6 * np.linalg.norm(sh - hip))
    return BlazePose.roi_from(hip, hip + (sh - hip) / (np.linalg.norm(sh - hip) + 1e-6) * ext, 1.2)
