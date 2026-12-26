"""Lectura de peleas de televisión y anticipación de cada mano, con cuerpos inventados."""
import numpy as np

from rivalcast.broadcast import Uniforms, find_rounds
from rivalcast.punches import DELAY, END, FPS, GAP, PunchModel, Round, features, hits, target


def bodies(T, punches=(), seed=0):
    """Dos personas de pie, a 0,5 de distancia. punches: [(fotograma, peleador, mano)]."""
    rng = np.random.default_rng(seed)
    X = np.zeros((T, 2, 17, 3))
    X[..., 2] = 0.9
    for j, (x, s) in enumerate(((0.6, 1), (1.1, -1))):
        P = {0: (.05, .30), 5: (.04, .40), 6: (-.04, .40), 7: (.08, .50), 8: (.02, .50), 9: (.10, .40), 10: (.06, .40),
             11: (.02, .60), 12: (-.02, .60), 13: (.05, .72), 14: (-.05, .72), 15: (.07, .85), 16: (-.07, .85)}
        for k in range(17):
            dx, y = P.get(k, (.04, .3))
            X[:, j, k, 0], X[:, j, k, 1] = x + s * dx, y
        for f, who, h in punches:
            if who == j:
                for d, out in zip(range(-3, 4), (.02, .10, .20, .28, .18, .08, .02)):
                    if 0 <= f + d < T:
                        X[f + d, j, 9 + h, 0] += s * out
    X[..., :2] += rng.normal(0, .001, (T, 2, 17, 2))
    return X


def test_a_hand_that_goes_out_and_back_is_a_punch():
    E = hits(bodies(120, [(30, 0, 0), (70, 1, 1)]), np.zeros(120, bool))
    assert [(j, h) for _, j, h, _ in E] == [(0, 0), (1, 1)]
    assert abs(E[0][0] - 30) <= 1 and abs(E[1][0] - 70) <= 1
    assert all(up for *_, up in E)                    # a la altura del hombro del rival


def test_no_punch_is_invented_across_a_camera_cut():
    cut = np.zeros(120, bool)
    cut[29] = True
    assert not hits(bodies(120, [(30, 0, 0)]), cut)


def test_target_asks_only_about_what_has_not_started():
    y = target([(40, 0, 2, True)], 80)
    assert set(np.flatnonzero(y[:, 0])) == set(range(40 - END, 40 - GAP + 1)) and not y[:, 1].any()


def test_punch_features_never_see_the_future():
    p = [(30, 0, 0), (55, 1, 1), (90, 0, 1), (130, 0, 0), (150, 1, 0)]
    X, Y = bodies(200, p), bodies(200, p)
    t = 100
    Y[t + 1:] = bodies(200, [(110, 1, 1), (125, 0, 1)], seed=5)[t + 1:]
    a, b = (Round(Z, np.zeros(200, bool), np.arange(200) / FPS, lead=[0, 0]) for Z in (X, Y))
    assert np.allclose(features(a)[:t + 1], features(b)[:t + 1])


def test_prediction_with_own_history_is_causal_and_adds_up():
    rng = np.random.default_rng(1)
    def one(seed, tail=None):
        p = [(int(f), int(rng.integers(2)), int(rng.integers(2))) for f in range(20, 880, 25)]
        X = bodies(900, p, seed)
        if tail is not None:
            X[tail + 1:] = bodies(900, [], 99)[tail + 1:]
        return X
    make = lambda X, who=("a", "b"): Round(X, np.zeros(900, bool), np.arange(900) / FPS, who, lead=[0, 0])
    m = PunchModel().fit([make(one(s)) for s in range(4)], own=2)
    rng = np.random.default_rng(2)
    X = one(9)
    Y = X.copy()
    t = 500
    Y[t + 1:] = bodies(900, [], 99)[t + 1:]
    A, B = m.predict(make(X)), m.predict(make(Y))
    assert np.allclose(A.sum(-1), 1) and np.allclose(A[:t + 1], B[:t + 1])


def test_rounds_and_bouts_are_split_by_the_pauses():
    live = np.zeros(1200)
    for a, b in ((100, 280), (340, 520), (900, 1080)):
        live[a:b] = 1
    B = find_rounds(live)
    assert [len(b) for b in B] == [2, 1] and all(abs(x - y) <= 6 for x, y in zip(B[0][0], (100, 280)))


def test_the_referee_is_told_apart_by_the_guard():
    rng = np.random.default_rng(0)
    base = np.eye(6)[:3]                              # tres aspectos: rojo, azul y árbitro
    F, frame, guard, where = [], [], [], []
    for k in range(60):
        for c, (g, x) in enumerate(((.8, 0), (.8, .5), (.05, .3))):
            v = base[c] + rng.normal(0, .02, 6)
            F.append(v / np.linalg.norm(v)), frame.append(k), guard.append(float(rng.random() < g)), where.append(x)
    u = Uniforms.__new__(Uniforms)
    u.choose(np.array(F), np.array(frame), np.array(guard), np.array(where), 60)
    assert {int(l[0].argmax()) for l in u.look} == {0, 1} and int(u.others[0].argmax()) == 2
