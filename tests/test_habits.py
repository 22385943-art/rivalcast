"""Distancia y ritmo propio, con muñecos inventados: prueba el código, no el deporte."""
import numpy as np

from rivalcast.habits import PRIOR, SOON, pace, rate, soon_truth
from rivalcast.kicks import FPS, Bout
from test_kicks import bout, two


def test_starts_as_the_others_and_learns_from_him():
    b = bout(1.2)
    usual = .05
    p, K = pace(b, usual), [e[0] for e in b.events()]
    assert abs(p[0, 0] - 1) < .01                                                 # al empezar, lo normal
    assert p[K[0] + 14, 0] < 1 < p[K[0] + 15, 0] and p[-1, 0] > p[-1, 1]            # sube solo cuando la patada ya ha terminado
    seconds = len(b.X) / FPS
    assert abs(p[-1, 0] - (2 + usual * PRIOR) / (seconds + PRIOR) / usual) < .01
    assert rate([b]) > 0


def test_pace_never_sees_the_future():
    X = two(1.2)
    Z = X.copy()
    Z[100:, 0] = X[0, 0]                                                          # la segunda patada ya no existe
    a, b = (pace(Bout(v, np.arange(len(v)) / FPS), .05)[:100] for v in (X, Z))
    assert np.allclose(a, b)


def test_soon_is_before_the_leg_moves():
    b = bout(1.2)
    y, use = soon_truth(b)
    i = b.events()[0][0]
    lo, hi = SOON
    assert y[i - hi:i - lo, 0].all() and not y[i - hi - 1, 0] and not y[:, 1].any()
    assert not use[i - lo:i + 8, 0].any()                                         # con la patada en marcha no se examina
