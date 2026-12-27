"""Del laboratorio al combate, con dos muñecos de marcadores inventados: prueba el código, no el deporte."""
import numpy as np

from rivalcast.kicks import AHEAD, FPS, Bout, right_colour
from rivalcast.lab import camera, joints
from test_lab import recording


def two(high, T=1500):
    """(T, 2, 17, 3) en altos de imagen: el primero, a la izquierda, patea dos veces; el segundo espera."""
    out = []
    for h, x, way in ((high, .35, 1), (.1, .75, -1)):
        p = camera(joints(*recording(h, T=T))[""], 0.0)
        out.append(np.concatenate([p * (.13 * way, -.13) + (x, .5), np.ones((*p.shape[:2], 1))], -1))
    return np.stack(out, 1)


def bout(high):
    X = two(high)
    return Bout(X, np.arange(len(X)) / FPS)


def test_kick_is_broken_down_by_height_on_the_rival():
    for high, zone in ((1.2, 1), (1.75, 2)):
        K = bout(high).events()
        assert [(k[1], k[3]) for k in K] == [(0, zone)] * 2
        assert abs(K[0][0] - 48) <= 1 and abs(K[1][0] - 108) <= 1


def test_label_covers_only_the_moments_before_contact():
    b = bout(1.2)
    y, use = b.truth()
    i = b.events()[0][0]
    assert y[i - AHEAD:i, 0].all() and not y[i - AHEAD - 1, 0] and not y[i, 0] and not y[:, 1].any()
    assert not use[i:i + 8, 0].any()                                               # el propio impacto no cuenta como acierto


def test_context_never_sees_the_future():
    X = two(1.2)
    Z = X.copy()
    Z[80:] += np.random.default_rng(0).normal(0, .1, Z[80:].shape)
    a, b = (Bout(v, np.arange(len(v)) / FPS).F[:80] for v in (X, Z))
    assert np.array_equal(a, b, equal_nan=True) and not np.isnan(a[20:]).any()


def test_blue_goes_first_and_a_stranger_is_dropped(tmp_path):
    import cv2
    X = two(1.2)[:60]
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    for t in range(60):
        f = np.full((360, 640, 3), 200, np.uint8)
        for j, c in ((0, (30, 30, 220)), (1, (220, 60, 20) if t < 30 else (240, 240, 240))):      # BGR: el azul está a la derecha y desde t = 30 es un árbitro de blanco
            q = X[t, j, [5, 6, 11, 12], :2] * 360
            a, b = q.min(0) - 25, q.max(0) + 25
            cv2.rectangle(f, tuple(int(v) for v in a), tuple(int(v) for v in b), c, -1)
        out.write(f)
    out.release()
    Y, swap = right_colour(path, X, np.arange(60) / FPS, 640)
    assert swap
    assert np.allclose(Y[:25, 0], X[:25, 1]) and np.allclose(Y[:25, 1], X[:25, 0])
    assert np.isnan(Y[45:, 0]).all() and not np.isnan(Y[45:, 1]).any()
