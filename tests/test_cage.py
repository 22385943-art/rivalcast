"""Jaula: reloj, lona, postura y seguimiento, con imágenes inventadas."""
import numpy as np

from rivalcast.broadcast import Uniforms, no_teleport
from rivalcast.cage import cameras, mat_edge, on_mat, posture, running, standing_height


def test_the_fight_lasts_while_the_clock_runs():
    rng = np.random.default_rng(0)
    T = np.zeros((300, 40, 60), np.uint8)
    for t in range(300):
        T[t, 5:35, 5:55] = 255 * (np.random.default_rng(t if 80 <= t < 200 else 80).random((30, 50)) > 0.8)
    a, b = running(T)[0]
    assert len(running(T)) == 1 and abs(a - 80) < 6 and abs(b - 200) < 6


def test_the_mat_is_the_smooth_floor_not_the_crowd():
    M = np.random.default_rng(0).integers(0, 255, (540, 960)).astype(np.uint8)
    M[260:] = 70
    e = mat_edge(M)
    assert np.abs(e - 260).max() < 25
    assert len(on_mat(np.array([[400, 100, 440, 220, 1], [400, 200, 460, 400, 1]], float), e)) == 1


def test_posture_from_boxes():
    tall = (0.8, -70.0)                               # de pie en la fila 400 se mide 250
    man = lambda x: [x, 150, x + 80, 400, 1]
    two_down = [600, 310, 760, 400, 1]
    assert posture(np.array([man(100), man(300), man(500)], float), tall)[0] == 0
    assert posture(np.array([man(100), two_down], float), tall)[0] == 1
    assert np.isnan(posture(np.array([man(100)], float), tall)[0])
    clinch = [500, 150, 700, 400, 1]
    assert posture(np.array([man(100), clinch], float), tall)[0] == 0


def test_standing_height_ignores_the_minority():
    rng = np.random.default_rng(0)
    y = rng.uniform(300, 500, 80)
    h = 0.8 * y - 70
    h[:20] = 60
    B = np.stack([np.full(80, 100.), y - h, 100 + h * 0.4, y, np.ones(80)], 1)
    a, c = standing_height(B)
    assert abs(a * 400 + c - 250) < 8


def test_fixed_cameras_are_told_apart():
    rng = np.random.default_rng(0)
    A, B = (rng.integers(0, 255, (54, 96)).astype(np.uint8).repeat(10, 0).repeat(10, 1) for _ in range(2))
    lab = cameras([A] * 30 + [B] * 30 + [A] * 30)
    assert lab[0] == lab[-1] != lab[40] and (lab >= 0).all()


def person(x, hands_up):
    P = np.zeros((17, 3))
    P[:, 2] = 0.9
    for k, (dx, y) in {5: (15, 100), 6: (-15, 100), 7: (25, 140), 8: (-25, 140), 9: (20, 110 if hands_up else 190), 10: (-20, 110 if hands_up else 190),
                       11: (10, 200), 12: (-10, 200), 15: (12, 380), 16: (-12, 380)}.items():
        P[k, :2] = x + dx, y
    return P


def test_someone_who_jumps_across_the_cage_is_the_referee():
    X = np.stack([np.stack([person(300, True), person(500, True)]) for _ in range(40)])
    X[20:25, 1] = person(1400, True)
    Y = no_teleport(X, np.zeros(40, bool))
    assert np.isnan(Y[20:25, 1]).all() and not np.isnan(Y[25:]).any() and not np.isnan(Y[:, 0]).any()


def test_same_shirt_as_the_referee_is_solved_by_being_a_pair():
    f = np.full((400, 1200, 3), 60, np.uint8)
    P = np.stack([person(300, True), person(480, True), person(1100, False)])
    from rivalcast.pose import look_of
    look = look_of(f, P[0])
    u = Uniforms.__new__(Uniforms)
    u.look, u.others = [look[None], look[None]], np.zeros((0, len(look)))
    assert sorted(u.match(f, P)) == [0, 1]
