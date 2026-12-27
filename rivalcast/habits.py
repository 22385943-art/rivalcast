"""Lo que se sabe antes de que la pierna arranque: a qué distancia están y cuánto patea él, comparado con los demás.

El historial propio pesa más cuantos más segundos se le han visto; al empezar, cuenta lo que hacen otros. Se aprende sobre la marcha y
solo con patadas ya terminadas.
"""
import numpy as np

FPS = 30
NEAR = 4.5                    # troncos: más lejos están descansando o rodeándose
PRIOR = 60                    # segundos de otros peleadores que valen lo mismo que los suyos
SOON = (12, 36)               # la patada que llegará entre 0,4 y 1,2 segundos después


def near(bout):
    """(T, 2): se le ve y tiene al rival a mano."""
    return ~np.isnan(bout.X[..., 0, 0]) & (bout.gap < NEAR)[:, None]


def rate(bouts):
    """Patadas por segundo cerca del rival, entre todos. `bouts`: [Bout]."""
    return sum(len(b.events()) for b in bouts) / (sum(near(b).sum() for b in bouts) / FPS)


def pace(bout, usual, prior=PRIOR):
    """(T, 2): cuántas veces más (o menos) que los demás patea cada uno, con lo visto hasta entonces. 1 es lo normal."""
    seconds, done = np.cumsum(near(bout), 0) / FPS, np.zeros((len(bout.X), 2))
    for i, j, *_ in bout.events():
        done[i + 15:, j] += 1                                          # medio segundo después: hasta entonces no se sabe que era su punto más alto
    return (done + usual * prior) / (seconds + prior) / usual


def distance(bout):
    """(T, 2): distancia al rival y su cuadrado: ni pegado ni lejos se patea."""
    g = np.minimum(np.where(np.isnan(bout.gap), NEAR, bout.gap), NEAR)
    return np.stack([g, (g - 2.7) ** 2], -1)


def soon_truth(bout, window=SOON):
    """(y, cuentan): si llega una patada dentro de `window` fotogramas. No cuentan los momentos en que ya la está lanzando."""
    lo, hi = window
    y, use, K = np.zeros((len(bout.X), 2), bool), near(bout), bout.events()
    for i, j, *_ in K:
        y[max(0, i - hi):max(0, i - lo), j] = True
    for i, j, *_ in K:
        use[max(0, i - lo):i + 8, j] = False
    return y, use
