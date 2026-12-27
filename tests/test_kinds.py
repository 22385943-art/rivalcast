"""Qué patada es, con los muñecos de marcadores inventados: prueba el código, no el deporte."""
import numpy as np

from rivalcast.kicks import FPS, Bout
from rivalcast.kinds import before, compare, kicks_of, kind_of
from test_kicks import two


def bout(high=1.2, X=None):
    X = two(high) if X is None else X
    return Bout(X, np.arange(len(X)) / FPS)


def test_the_three_answers_of_a_kick():
    for high, zone in ((1.2, 1), (1.75, 2)):
        b = bout(high)
        b.M = np.zeros((len(b.X), 2, 17, 3))
        b.M[:, :, 12, 0] = .3                                                      # la cadera no gira
        K = kicks_of(b)
        assert [(k["j"], k["leg"], k["zone"], k["kind"]) for k in K] == [(0, 1, zone, 0)] * 2


def test_kind_is_how_much_the_hip_turns_and_mirrors_with_the_leg():
    b = bout()
    for degrees, right in ((10, 0), (90, 1), (-200, 2)):
        a = np.radians(np.linspace(0, degrees, 25))
        b.M = np.zeros((25, 2, 17, 3))
        b.M[:, 0, 12, 0], b.M[:, 0, 12, 1] = .3 * np.cos(a), .3 * np.sin(a)
        assert kind_of(b, 24, 0, 1) == right
        b.M[..., 1] *= -1                                                          # en el espejo golpea la otra pierna
        assert kind_of(b, 24, 0, 0) == right
    b.M[10:16, 0] = np.nan                                                         # sin ver el giro, no se dice
    assert kind_of(b, 24, 0, 1) is None


def test_legs_keep_their_name_when_the_reader_swaps_them():
    X = two(1.2)
    b = bout(X=X)
    i = kicks_of_safe(b)[0]
    Z = X.copy()
    for t in (i - 9, i - 6, i - 5, i - 2):
        Z[t, 0, 11:17] = X[t, 0, [12, 11, 14, 13, 16, 15]]
    c = bout(X=Z)
    assert np.allclose(b.legs(i, 0), c.legs(i, 0), atol=1e-9) and b.front(i, 0) == c.front(i, 0)


def kicks_of_safe(b):
    return [e[0] for e in b.events()]


def test_context_never_sees_the_future():
    X = two(1.2)
    Z = X.copy()
    Z[80:] += np.random.default_rng(0).normal(0, .1, Z[80:].shape)
    a, b = bout(X=X), bout(X=Z)
    for t in (40, 60, 79):
        assert np.array_equal(before(a, t, 0), before(b, t, 0))


def test_compare_says_how_much_smaller_the_error_is():
    m, lo, hi = compare(np.full(200, .9), np.full(200, .5))
    assert abs(m - 100 * (1 - np.log(.9) / np.log(.5))) < 1e-6 and lo <= m <= hi
