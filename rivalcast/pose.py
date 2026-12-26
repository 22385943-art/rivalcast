"""Vídeo real -> Tape: sigue a los dos peleadores por la retransmisión y guarda su pose 3D."""
import cv2
import numpy as np

from .people import PeopleFinder
from .schema import LAN, LEL, LHIP, LKN, LSH, LWR, RAN, REL, RHIP, RKN, RSH, RWR, Tape

REDETECT = 12             # cada cuántos fotogramas se vuelve a mirar la imagen entera


def look_of(rgb, px):
    """Cómo va vestido, por partes: torso, pantalón, espinillas y guantes. Solo píxeles del cuerpo, sin fondo."""
    sh, hips, knees, ank = (px[list(j), :2] for j in ((LSH, RSH), (LHIP, RHIP), (LKN, RKN), (LAN, RAN)))
    r = max(1, int(0.06 * np.linalg.norm(sh.mean(0) - hips.mean(0))))
    mid = lambda p, q, k: p * (1 - k) + q * k
    parts = [[mid(sh.mean(0), hips.mean(0), k) + (sh[1] - sh[0]) * w for k in (.2, .4, .6, .8) for w in (-.2, 0, .2)],
             [mid(hips[j], knees[j], k) for j in (0, 1) for k in (0, .12, .25, .37, .5)],
             [mid(knees[j], ank[j], k) for j in (0, 1) for k in (.15, .35, .55, .75)],
             [mid(px[e, :2], px[w, :2], k) for e, w in ((LEL, LWR), (REL, RWR)) for k in (1.05, 1.25, 1.45)]]
    out = []
    for pts in parts:
        got = []
        for x, y in np.array(pts).astype(int):
            patch = rgb[max(y - r, 0):max(y + r + 1, 0), max(x - r, 0):max(x + r + 1, 0)]
            if patch.size:
                got.append(patch.reshape(-1, 3))
        if not got:
            out.append(np.full(300, 1 / np.sqrt(300), np.float32))         # parte fuera de cuadro: no opina
            continue
        lab = np.clip(cv2.cvtColor(np.concatenate(got)[None], cv2.COLOR_RGB2LAB), (0, 96, 88), (255, 175, 187)).astype(np.uint8)   # un guante muy vivo cuenta en el borde
        h = cv2.calcHist([lab], [0, 1, 2], None, [6, 10, 5], [0, 256, 96, 176, 88, 188]).ravel()
        h = cv2.GaussianBlur(h.reshape(6, 50), (1, 3), 0.7).ravel() + 1e-4  # tolera cambios de luz
        out.append(np.sqrt(h / h.sum()))
    return np.concatenate(out).astype(np.float32) / np.sqrt(len(parts))


def _height(p):
    return p.box[3] - p.box[1]


def group_people(F, frame, limit=0.36):
    """Junta las apariciones de la misma persona por su aspecto. Dos personas de un mismo fotograma nunca son la misma.

    `F`: (N, D) aspecto normalizado. Devuelve la etiqueta de cada aparición.
    """
    n = len(F)
    D = 1 - F @ F.T
    D[frame[:, None] == frame[None]] = np.inf
    size, lab = np.ones(n), np.arange(n)
    while True:
        i, j = np.unravel_index(D.argmin(), D.shape)
        if not D[i, j] < limit:
            return np.unique(lab, return_inverse=True)[1]
        D[i] = D[:, i] = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])      # distancia media; infinito si comparten fotograma
        D[j] = D[:, j] = np.inf
        D[i, i] = np.inf
        size[i] += size[j]
        lab[lab == j] = i


def fighter_like(skin):
    """De 0 a 1, cuánto se parece a un peleador por la piel que enseña. Un árbitro da unas décimas por cuerdas y reflejos."""
    return float(np.clip((skin - 0.3) / 0.4, 0, 1))


def scout(pose, samples, verbose=True):
    """Aprende cómo es cada uno antes de empezar, con fotogramas repartidos por toda la pelea.

    Agrupa a las personas grandes por su aspecto. Los peleadores son los dos grupos que más piel enseñan y que
    salen juntos; el resto (árbitro, esquinas) se guarda para no confundirlos. Devuelve (los dos, los otros) o None.
    """
    seen = []
    for k, rgb in enumerate(samples):
        ps = pose.people(rgb)
        big = max(map(_height, ps), default=1)
        seen += [(k, p.skin, look_of(rgb, p.px)) for p in ps if _height(p) > 0.65 * big]
    if len(seen) < 6:
        return None
    F, frame = np.stack([s[2] for s in seen]), np.array([s[0] for s in seen])
    lab = group_people(F, frame)
    groups = []
    for c in set(lab):
        idx = np.flatnonzero(lab == c)
        mean = F[idx].mean(0)
        groups.append(dict(look=mean / np.linalg.norm(mean), n=len(idx), skin=float(np.median([seen[i][1] for i in idx])), at=set(frame[idx])))
    best = None
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            together = len(a["at"] & b["at"])
            score = fighter_like(a["skin"]) * fighter_like(b["skin"]) * np.sqrt(a["n"] * b["n"]) * (0.3 + together / min(a["n"], b["n"]))
            if together and score > 0 and (best is None or score > best[0]):
                best = (score, a, b)
    if best is None:
        return None
    others = [g["look"] for g in groups if g is not best[1] and g is not best[2] and (g["n"] > 1 or fighter_like(g["skin"]) < 0.3)]
    if verbose:
        print(f"Peleadores reconocidos: {best[1]['n']} y {best[2]['n']} apariciones en {len(samples)} fotogramas; "
              f"parecido entre ellos {float(best[1]['look'] @ best[2]['look']):.2f}")
    return [best[1]["look"], best[2]["look"]], others


class PairTracker:
    def __init__(self, pose, known=None):
        """`known`: lo que devuelve `scout`. Su orden se fija la primera vez que se ve a los dos."""
        self.pose, self.now, self.age = pose, [None, None], 0
        self.look, self.others = known or ([None, None], [])
        self.ordered = known is None

    def cut(self):
        self.now, self.age = [None, None], 0

    def _assign(self, rgb, people):
        """Quién es quién: por color del pantalón y, dentro de un mismo plano, también por cercanía."""
        people = sorted(people, key=lambda p: _height(p) * (0.4 + min(p.skin, 0.6)), reverse=True)[:5]
        feats = [look_of(rgb, p.px) for p in people]
        if self.look[0] is None:
            if len(people) < 2 or _height(people[1]) < 0.45 * _height(people[0]):
                return
            a, b = sorted((0, 1), key=lambda j: people[j].px[[LHIP, RHIP], 0].mean())
            self.now, self.look = [people[a], people[b]], [feats[a], feats[b]]
            return
        bare = [p for p in people if p.skin > 0.38] or people
        big = max((_height(p) for p in bare), default=1)
        ground = max((p.box[3] for p in bare), default=0)
        cost = np.full((2, len(people) + 2), 0.75)                    # columnas extra: no se le ve
        for i in (0, 1):
            for j, p in enumerate(people):
                like = float(self.look[i] @ feats[j])
                c = 1 - like
                c += 2.0 * max(0, max((float(o @ feats[j]) for o in self.others), default=0) - like)   # es más bien otro
                c += 2.0 * max(0, 0.8 - _height(p) / big)            # el público es más pequeño
                c += 1.0 * max(0, (ground - p.box[3]) / big - 0.2)   # y no pisa donde los peleadores
                c += 1.5 * max(0, 0.38 - p.skin)                     # y el árbitro va vestido
                if self.now[i] is not None:
                    c += 0.5 * np.linalg.norm((self.now[i].px - p.px)[[LHIP, RHIP], :2].mean(0)) / _height(p)
                cost[i, j] = c
        n = cost.shape[1]
        _, a, b = min((cost[0, x] + cost[1, y], x, y) for x in range(n) for y in range(n) if x != y)
        self.now = [people[j] if j < len(people) else None for j in (a, b)]
        if not self.ordered and None not in self.now:                 # el peleador 0 es el de la izquierda al empezar
            self.ordered = True
            if self.now[0].px[[LHIP, RHIP], 0].mean() > self.now[1].px[[LHIP, RHIP], 0].mean():
                self.now.reverse()
                self.look = [self.look[1], self.look[0]]

    def step(self, rgb):
        self.age += 1
        for i in (0, 1):
            old = self.now[i]
            if old is not None:
                p = self.pose.landmarks(rgb, old.roi)
                # si de golpe parece otra persona o cambia de tamaño, se vuelve a buscar
                ok = p is not None and 0.6 < _height(p) / max(_height(old), 1) < 1.6
                if ok:
                    f = look_of(rgb, p.px)
                    like = f @ self.look[i]
                    ok = like > 0.45 and like > max((o @ f for o in self.others), default=0) - 0.12     # no se ha ido al árbitro
                self.now[i] = p if ok else None
        a, b = self.now
        merged = a is not None and b is not None and np.abs(a.px[:, :2] - b.px[:, :2]).mean() < 0.10 * _height(a)
        if merged or a is None or b is None or self.age >= REDETECT:
            self._assign(rgb, self.pose.people(rgb))
            self.age = 0
        for i in (0, 1):
            if self.now[i] is not None and self.look[i] is not None and self.age == 0:
                f = look_of(rgb, self.now[i].px)
                if f @ self.look[i] > 0.7:
                    m = 0.95 * self.look[i] + 0.05 * f
                    self.look[i] = m / np.linalg.norm(m)
        return self.now


def parse_rounds(text):
    """'12:30-17:30,18:35-23:35' -> [(750, 1050), (1115, 1415)]"""
    sec = lambda s: sum(float(v) * 60 ** k for k, v in enumerate(reversed(s.strip().split(":"))))
    return [tuple(sec(x) for x in part.split("-")) for part in text.split(",")]


def extract(video, fighters, order=0, rounds=None, quality="heavy", threads=4, pose=None, verbose=True, discipline="mma"):
    """`rounds` acota los asaltos: así las entradas, los descansos y las repeticiones no cuentan."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No puedo abrir {video}")
    fps0 = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(fps0 / 30))
    pose = pose or PeopleFinder(quality, threads)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps0
    spans = [(a, min(b, total)) for a, b in rounds or [(0, total)]]
    when = np.concatenate([np.linspace(a + .02 * (b - a), b - .02 * (b - a), max(6, 48 // len(spans))) for a, b in spans])
    samples = []
    for t in when:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps0))
        ok, bgr = cap.read()
        if ok:
            samples.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    track = PairTracker(pose, scout(pose, samples, verbose) if hasattr(pose, "coarse") else None)
    px, m, frames, cuts, prev = [], [], [], [], None
    for a, b in rounds or [(0, 1e9)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * fps0))
        f = int(a * fps0)
        track.cut()
        cuts.append(len(px))
        while f < b * fps0:
            ok, bgr = cap.read()
            if not ok:
                break
            if (f - int(a * fps0)) % stride == 0:
                small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev is not None and np.abs(small - prev).mean() > 30:
                    track.cut()
                    cuts.append(len(px))
                prev = small
                P, M = np.zeros((2, 17, 3), np.float32), np.zeros((2, 17, 3), np.float32)
                for i, p in enumerate(track.step(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))):
                    if p is not None:
                        P[i], M[i] = p.px, p.m
                px.append(P), m.append(M), frames.append(f)
                if verbose and len(px) % 1800 == 0:
                    print(f"  {len(px) * stride / fps0 / 60:.0f} min leídos", flush=True)
            f += 1
    if not px:
        raise SystemExit("No he podido leer ningún fotograma en esos tiempos")
    px, m = np.stack(px), np.stack(m)
    if verbose:
        seen = ((px[..., 2] > 0.25).mean(-1) > 0.45).all(1).mean()
        print(f"{len(px)} fotogramas, {len(cuts) - 1} cortes, los dos bien vistos en el {100 * seen:.0f}%")
    return Tape(px, m, fps0 / stride, tuple(fighters), discipline, order, "video", tuple(c for c in cuts if c > 0), np.array(frames))
