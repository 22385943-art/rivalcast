"""Peleas sintéticas en 3D filmadas desde ángulos cualesquiera. Solo para probar el código.

No se dibujan ni se enseñan, y no dicen nada sobre peleadores reales: sus hábitos los inventamos nosotros
para comprobar que el modelo es capaz de encontrarlos.
"""
import numpy as np

from .schema import A, ACTIONS, V, VARIANTS, Tape

FPS, TICK, NA = 30, 0.1, len(ACTIONS)
UP = [0.15, 0.20, 0.22, 0.27, 0.25, 0.32, 0.30, 0.45]
DOWN = [0.18, 0.23, 0.24, 0.27, 0.25, 0.36, 0.32, 0.75]
BASE = np.array([.17, .08, .07, .035, .02, .09, .012, .018])
STYLES = {
    "wrestler": ([.7, .7, .8, 1.6, .7, .5, 1, 2.2], [(("self", A["overhand"]), A["takedown"], 5), (("guard",), A["takedown"], 2)]),
    "boxer": ([1.5, 1.4, 1.5, 1, 1.4, .4, .4, .3], [(("self", A["jab"]), A["straight"], 7), (("self", A["straight"]), A["hook"], 7)]),
    "kicker": ([.8, .7, .5, .6, .4, 2, 1.4, .4], [(("self", A["jab"]), A["kick"], 6), (("opp", A["jab"]), A["kick"], 4)]),
    "counter": ([.6, 1, 1, .9, .8, .9, .8, .7], [(("opp", A["jab"]), A["straight"], 8), (("opp", A["kick"]), A["overhand"], 7)]),
}


def make_roster(n, rng):
    names, out = list(STYLES), []
    kick_style = {s: rng.dirichlet(np.full(len(VARIANTS[A["kick"]]), 0.8)) for s in names}
    for i in range(n):
        style = names[i % 4]
        mult, trig = STYLES[style]
        own = [(("self" if rng.random() < .6 else "opp", int(rng.integers(0, 6))), int(rng.integers(0, NA)), rng.uniform(5, 9))]
        if i == 0:
            own = [(("combo", A["overhand"]), A["takedown"], 3)]
        pref = [rng.dirichlet(np.full(len(v), 1.5)) for v in VARIANTS]
        pref[A["kick"]] = rng.dirichlet(kick_style[style] * 12 + 0.15)
        out.append(dict(id=f"{style}_{i:02d}", rates=BASE * np.array(mult) * np.exp(rng.normal(0, .25, NA)),
                        triggers=[(c, a, m * rng.uniform(.7, 1.3)) for c, a, m in trig] + own,
                        guard=rng.uniform(.1, .22), southpaw=bool(rng.random() < .3), pref=pref))
    return out


def _events(f0, f1, seconds, rng):
    n, F, ev = int(seconds / TICK), (f0, f1), ([], [])
    guard, dist, d = np.zeros((n, 2)), np.zeros(n), 0.62
    busy, last, low_until = [0., 0.], [(-1, -9.), (-1, -9.)], [-1., -1.]
    for k in range(n):
        t = k * TICK
        d = float(np.clip(d + .06 * (.62 - d) + rng.normal(0, .022), .44, .88))
        dist[k] = d
        near = (.62 - d) / .1
        for i in (0, 1):
            f, dt = F[i], t - last[i][1]
            recent = last[i][0] if .3 < dt < 1.6 else -1
            if t > low_until[i] and rng.random() < f["guard"] * TICK * (4 if last[i][0] == A["overhand"] and dt < .6 else 1):
                low_until[i] = t + rng.uniform(1, 2.2)
            low = t < low_until[i]
            guard[k, i] = low
            if t < busy[i]:
                continue
            opp = last[1 - i][0] if .2 < t - last[1 - i][1] < 1.4 else -1
            r = f["rates"].copy()
            r[:5] *= np.exp(.35 * near)
            r[5] *= np.exp(-.35 * near)
            for c, a, m in f["triggers"]:
                if (c[0] == "self" and recent == c[1]) or (c[0] == "opp" and opp == c[1]) or (c[0] == "guard" and low) \
                        or (c[0] == "combo" and low and recent == c[1]):
                    r[a] *= m
            tot = r.sum()
            if rng.random() < 1 - np.exp(-tot * TICK):
                a = int(rng.choice(NA, p=r / tot))
                q = f["pref"][a].copy()
                if a == A["kick"]:                                    # la altura depende de la guardia del rival y la distancia
                    keys = [v[0] for v in VARIANTS[a]]
                    q *= np.array([4. if (guard[k, 1 - i] and "head" in s) else 2. if (near > .6 and "calf" in s) else 1. for s in keys])
                    q /= q.sum()
                ev[i].append((t, a, int(rng.choice(len(q), p=q))))
                last[i] = (a, t + UP[a] + DOWN[a])
                busy[i] = last[i][1]
    return ev, guard, dist


def _ik(a, b, l1, l2, bend):
    v = b - a
    D = np.linalg.norm(v, axis=-1, keepdims=True)
    Dc = np.clip(D, abs(l1 - l2) + 1e-3, (l1 + l2) * .998)
    u = v / np.maximum(D, 1e-6)
    x = (l1 ** 2 - l2 ** 2 + Dc ** 2) / (2 * Dc)
    h = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0))
    p = bend - (bend * u).sum(-1, keepdims=True) * u
    p /= np.linalg.norm(p, axis=-1, keepdims=True) + 1e-6
    return a + u * x + p * h, a + u * Dc


def _smooth(x, w):
    k = np.hanning(w + 2)[1:-1]
    return np.convolve(np.pad(x, w, mode="edge"), k / k.sum(), "same")[w:-w]


def _pose(ev, low, t, south, rng):
    """(n, 17, 3) en (hacia el rival, su izquierda, arriba), alturas de cuerpo. Lado adelantado = izquierda salvo zurdo."""
    n = len(t)
    v3 = lambda f, l, u: np.stack(np.broadcast_arrays(f, l, u), -1).astype(float)
    ph = rng.uniform(0, 6.28)
    bob = .008 * np.sin(2 * np.pi * 1.6 * t + ph)
    hip = v3(.01 * np.sin(2 * np.pi * .7 * t + ph), 0 * t, .485 + bob)
    lean, yaw, push = np.full(n, .035), np.full(n, .60), np.zeros(n)
    H = [v3(.17 - .04 * low, .05 + 0 * t, -.01 - .15 * low), v3(.09 + 0 * t, -.05 + 0 * t, -.02 - .16 * low)]   # manos respecto al cuello
    Ft = [v3(.15 + 0 * t, .05 + 0 * t, .04 + 0 * t), v3(-.15 + 0 * t, -.07 + 0 * t, .04 + 0 * t)]               # pies en el suelo
    elbow = [np.zeros(n), np.zeros(n)]
    ease = lambda x: x * x * (3 - 2 * x)
    for t0, a, v in ev:
        i0, i1 = np.searchsorted(t, [t0, t0 + UP[a] + DOWN[a]])
        tt = t[i0:i1] - t0
        e = ease(np.clip(np.where(tt < UP[a], tt / UP[a], 1 - (tt - UP[a]) / DOWN[a]), 0, 1))
        mid = np.sin(np.pi * np.clip(tt / (UP[a] * 1.15), 0, 1))
        name, var = ACTIONS[a], VARIANTS[a][v][0]
        s = slice(i0, i1)
        ln = lambda p, q: p + (np.asarray(q) - p) * e[:, None]
        if name in ("jab", "straight", "hook", "overhand", "uppercut"):
            k = 0 if name == "jab" or var.startswith("lead") else 1
            out = 1 if k == 0 else -1
            hgt = -.22 if "body" in var else .0
            goal = dict(jab=(.33, 0, hgt), straight=(.34, 0, hgt), hook=(.27, -.02 * out, hgt), overhand=(.32, 0, -.01), uppercut=(.26, 0, -.02))[name]
            yaw[s] += e * dict(jab=.25, straight=-1.0, overhand=-1.0).get(name, .3 if k == 0 and name == "hook" else -.9 if k else .1)
            P = ln(H[k][s], goal)
            if name == "hook":
                P[:, 1] += out * .17 * mid
                elbow[k][s] = np.maximum(elbow[k][s], np.maximum(e, mid))
            if name == "overhand":
                P[:, 2] += .17 * mid
                lean[s] += .06 * e
            if name == "uppercut":
                P[:, 2] -= .27 * np.sin(np.pi * np.clip(tt / UP[a], 0, 1))
            H[k][s] = P
            push[s] += e * (.05 if name == "jab" else .07)
        elif name == "kick":
            k = 0 if var.startswith("lead") else 1
            out = 1 if k == 0 else -1
            lvl = var.split("_")[-1]
            hgt = dict(calf=.17, low=.40, body=.66, head=.90, front=.62, spin=.68)[lvl]
            fwd = .96 * np.sqrt(.49 ** 2 - (hgt - .49) ** 2)
            P = ln(Ft[k][s], (fwd, 0 if lvl != "front" else .05 * out, hgt))
            if lvl != "front":
                P[:, 1] += out * .22 * mid
            if lvl == "spin":
                yaw[s] += -2 * np.pi * np.clip(tt / (UP[a] + DOWN[a]), 0, 1) * out
                yaw[i1:] += -2 * np.pi * out
            elif lvl != "front":
                yaw[s] += e * (-1.0 if k else .7)
            lean[s] -= .11 * e
            Ft[k][s] = P
            push[s] += .03 * e
        elif name == "knee":
            k = 0 if var == "lead" else 1
            Ft[k][s] = ln(Ft[k][s], (.10, .03 if k == 0 else -.03, .40))
            lean[s] -= .05 * e
            push[s] += .12 * e
        else:
            hip[s, 2] -= .20 * e
            lean[s] += .16 * e
            push[s] += .27 * e
            H[0][s] = ln(H[0][s], (.26, .08, -.10))
            H[1][s] = ln(H[1][s], (.26, -.08, -.10))
    neck = hip + v3(lean, 0 * t, np.sqrt(np.maximum(.29 ** 2 - lean ** 2, .01)))
    ax = v3(np.sin(yaw), np.cos(yaw), 0 * t)                              # hacia el hombro adelantado
    hx = v3(np.sin(yaw * .7), np.cos(yaw * .7), 0 * t)
    K = np.zeros((n, 17, 3))
    head = neck + v3(.045, 0 * t, .10 + 0 * t)
    K[:, :5] = head[:, None] + np.array([[.05, 0, 0], [.03, .02, .02], [.03, -.02, .02], [-.01, .05, 0], [-.01, -.05, 0]])
    for k, sg in ((0, 1), (1, -1)):
        sh, hp = neck + sg * .105 * ax, hip + sg * .06 * hx
        down = v3(.2 + 0 * t, sg * (.35 + 1.2 * elbow[k]), -1 + 1.2 * elbow[k])
        el, wr = _ik(sh, neck + H[k], .17, .165, down)
        foot = Ft[k] + v3(hip[:, 0], 0 * t, 0 * t)
        kn, an = _ik(hp, foot, .245, .25, v3(1 + 0 * t, sg * .35 + 0 * t, .3 + 0 * t))
        j = (k if not south else 1 - k)
        for a, p in zip((5, 7, 9, 11, 13, 15), (sh, el, wr, hp, kn, an)):
            K[:, a + j] = p
    if south:
        K[..., 1] *= -1
        K[:, [1, 2, 3, 4]] = K[:, [2, 1, 4, 3]]
    return K, push


def _ar(rng, shape, sd, rho=.8):
    """Ruido con memoria, como el temblor real de un detector."""
    from scipy.signal import lfilter
    return lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], rng.normal(0, sd, shape), axis=0)


def simulate(f0, f1, seconds, order, seed, noise=1.0, azimuth=None):
    """`azimuth`: ángulo fijo de cámara en grados respecto a la línea entre peleadores (90 = lateral)."""
    rng = np.random.default_rng(seed)
    ev, guard, dist = _events(f0, f1, seconds, rng)
    n = int(seconds * FPS)
    t, tick, H = np.arange(n) / FPS, np.arange(len(dist)) * TICK, 1.8
    d = _smooth(np.interp(t, tick, dist), 21)
    K, push = zip(*[_pose(ev[i], _smooth(np.interp(t, tick, guard[:, i]), 9), t, f["southpaw"], rng) for i, f in enumerate((f0, f1))])
    gap = np.maximum(d - push[0] - push[1], .2)
    if azimuth is None:                                                   # la pareja gira por la jaula mientras la cámara sigue
        az = np.radians(90 + 55 * np.sin(2 * np.pi * t / rng.uniform(20, 45) + rng.uniform(0, 6.28)))
    else:
        az = np.full(n, np.radians(azimuth))
    line = np.stack([np.sin(az), np.cos(az)], -1)                         # dirección 0->1 en (derecha, fondo)
    pitch, dist_cam, foc = np.radians(rng.uniform(9, 20)), 7.0, 1900.
    px, m = np.ones((n, 2, 17, 3)), np.zeros((n, 2, 17, 3))
    for i, s in enumerate((1, -1)):
        f = s * line
        left = np.stack([-f[:, 1], f[:, 0]], -1)
        g = K[i][..., 0:1] * f[:, None] + K[i][..., 1:2] * left[:, None] - s * gap[:, None, None] / 2 * line[:, None]
        X, Z, Yu = g[..., 0] * H, g[..., 1] * H, K[i][..., 2] * H - .9
        Yc, Zc = Yu * np.cos(pitch) + Z * np.sin(pitch), Z * np.cos(pitch) - Yu * np.sin(pitch) + dist_cam
        px[:, i, :, 0], px[:, i, :, 1] = 960 + foc * X / Zc, 540 - foc * Yc / Zc
        cam = np.stack([X, -Yc, Zc], -1)
        m[:, i] = cam - cam[:, [11, 12]].mean(1, keepdims=True)
    px[..., :2] += _ar(rng, px[..., :2].shape, 5 * noise)
    m += _ar(rng, m.shape, 1.0) * np.array([.014, .014, .035]) * noise
    px[..., 2] = np.where(rng.random(px.shape[:3]) < .01, 0, .9)
    return Tape(px, m, FPS, (f0["id"], f1["id"]), "mma", order, "simulation"), ev


def make_league(n_fighters=24, n_rounds=6, seconds=480, seed=7):
    rng = np.random.default_rng(seed)
    roster, out, order = make_roster(n_fighters, rng), [], 0
    for r in range(n_rounds):
        perm = rng.permutation(n_fighters)
        for i in range(0, n_fighters, 2):
            a, b = sorted(perm[i:i + 2])
            out.append((r, *simulate(roster[a], roster[b], seconds, order, seed * 1000 + order)))
            order += 1
    return roster, out
