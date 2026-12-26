"""Peleas reales que otros ya han pasado a puntos del cuerpo: de personas sueltas por fotograma a los dos peleadores.

Datos: StrikeMetrics (Sippel, Cherinet y Mostert, licencia MIT), https://github.com/sswhitehat/StrikeMetrics---Kickboxing-AI-Tool
Cinco combates de kickboxing y muay thai de ONE y Glory. Solo hay coordenadas, sin imagen. No se incluyen aquí.
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .schema import LAN, LHIP, LSH, RAN, RHIP, RSH

ASPECT = 640 / 352
FIGHTS = {                                            # nombre: (puntos, anotaciones, ¿están anotados todos los golpes?)
    "slugfest": ("SlugfestVideo.csv", "slugfestannotations.xml", True),
    "superbon-petrosyan": ("SuperbonvPetrosyanKeypoints.csv", "SuperbonvPetrysan.xml", True),
    "haggerty-mongkolpetch": ("Trimmed_Haggerty_vs_Mongkolpetch_No_CommentaryKeypoints.csv", "HaggertyvMongkolpetchAnnotations.xml", False),
    "haggerty-naito": ("Trimmed_Haggerty_vs_Naito_No_CommentaryKeypoints.csv", "HaggertyvNaitoAnnotations.xml", False),
    "rodtang-goncalves": ("Trimmed_Rodtang_vs_Goncalves_No_CommentaryKeypoints.csv", "RodtangvGoncalvesAnnotations.xml", False),
}
KIND = {"Jab": "punch", "Cross": "punch", "Hook": "punch", "Upper": "punch", "Leg Kick": "kick", "Body Kick": "kick", "High Kick": "kick"}


def people(path):
    """(T, 6, 17, 3): seis personas por fotograma, sin orden, con x en unidades de alto de imagen."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    T = int(a[:, 0].max()) + 1
    P = np.zeros((T, 6, 17, 3), np.float32)
    P[a[:, 0].astype(int), a[:, 1].astype(int)] = a[:, 2:53].reshape(-1, 17, 3)
    P[..., 0] *= ASPECT
    return P


def annotations(path):
    """[(fotograma, etiqueta, caja (x0, y0, x1, y1) en píxeles del vídeo original)]."""
    out = []
    for tr in ET.parse(path).getroot().findall("track"):
        for b in tr.findall("box"):
            if b.get("outside") == "0":
                out.append((int(b.get("frame")), tr.get("label"), np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])))
                break
    return sorted(out, key=lambda e: e[0])


def _body(P):
    """Alto del cuerpo, centro de la cadera, altura de los pies y confianza de cada persona."""
    c = P[..., 2]
    sh, hip = P[..., [LSH, RSH], :2].mean(-2), P[..., [LHIP, RHIP], :2].mean(-2)
    trunk = np.linalg.norm(sh - hip, axis=-1)
    foot = P[..., [LAN, RAN], 1].max(-1)
    return trunk, hip, foot, c[..., [LSH, RSH, LHIP, RHIP]].mean(-1)


def two_fighters(P):
    """(T, 2, 17, 3) y qué fotogramas valen. Elige en toda la pelea a la vez la pareja más verosímil y más continua.

    Verosímil: los dos grandes, con los pies a la misma altura y cerca uno del otro. El árbitro queda más lejos de la
    cámara o más separado. Sin imagen no se sabe quién es quién tras un corte de plano, y se empieza de cero.
    """
    T = len(P)
    trunk, hip, foot, conf = _body(P)
    pairs = np.array([(i, j) for i in range(6) for j in range(6) if i != j])
    a, b = pairs.T
    size = np.minimum(trunk[:, a], trunk[:, b]) / np.maximum(np.maximum(trunk[:, a], trunk[:, b]), 1e-3)
    big = np.maximum(np.where(conf > 0.25, trunk, 0).max(1), 1e-3)[:, None]
    mean = (trunk[:, a] + trunk[:, b]) / 2 / big
    scale = np.maximum((trunk[:, a] + trunk[:, b]) / 2, 0.03)
    gap = np.linalg.norm(hip[:, a] - hip[:, b], axis=-1) / scale
    same = np.abs(P[:, a, :, :2] - P[:, b, :, :2]).mean((-1, -2)) / scale
    cost = (2.0 * (1 - mean) + 1.5 * (1 - size) + 0.7 * np.clip(np.abs(foot[:, a] - foot[:, b]) / scale - 0.3, 0, 2)
            + 0.25 * np.clip(gap - 2.5, 0, 6) + 3.0 * (same < 0.18) + 4.0 * np.clip(0.35 - np.minimum(conf[:, a], conf[:, b]), 0, 1))
    pose = P[..., :2]
    total, back = cost[0].copy(), np.zeros((T, len(pairs)), int)
    for t in range(1, T):
        D = np.linalg.norm(pose[t - 1][:, None] - pose[t][None], axis=-1)              # (6, 6, 17) entre fotogramas seguidos
        D = np.median(D, -1) / scale[t].mean()
        D = np.minimum(D * 2.0, 1.2)                                                    # moverse cuesta, un corte cuesta un tope
        move = D[np.ix_(a, a)] + D[np.ix_(b, b)]
        back[t] = (total[:, None] + move).argmin(0)
        total = cost[t] + (total[:, None] + move).min(0)
    k = np.zeros(T, int)
    k[-1] = total.argmin()
    for t in range(T - 1, 0, -1):
        k[t - 1] = back[t, k[t]]
    at = np.arange(T)
    X = np.stack([P[at, a[k]], P[at, b[k]]], 1)
    ok = (cost[at, k] < 1.6) & (np.minimum(conf[at, a[k]], conf[at, b[k]]) > 0.25)
    jump = np.zeros(T, bool)
    d = np.median(np.linalg.norm(np.diff(X[..., :2], axis=0), axis=-1), -1).max(-1) / scale[at, k][1:]
    jump[1:] = d > 0.9
    return X, ok, jump


def load(folder, name):
    folder = Path(folder)
    k, x, dense = FIGHTS[name]
    P = people(folder / "Keypoint Files" / k)
    X, ok, jump = two_fighters(P)
    return dict(name=name, X=X, ok=ok, jump=jump, notes=annotations(folder / "Annotations" / x), dense=dense)
