"""Lectura de patadas 3D, con un muñeco de marcadores inventado: prueba el código, no el kárate."""
import numpy as np

from rivalcast.lab import camera, exam, joints, forward, strikes

STAND = {"FHD": (.08, .1, 1.7), "BHD": (.08, -.1, 1.7), "SHO": (.2, 0, 1.45), "ELB": (.25, .15, 1.2), "WRA": (.15, .3, 1.35), "WRB": (.15, .3, 1.33),
         "ASI": (.12, .1, .95), "PSI": (.08, -.1, .95), "KNE": (.12, .05, .5), "ANK": (.12, 0, .1)}


def recording(high, turn=0.0, T=1500, at=(400, 900), rate=250, seed=0):
    """(3, marcadores, T) en mm: mira hacia +y y levanta la pierna derecha dos veces. high: altura del pie en metros."""
    labels = [s + k for s in "LR" for k in STAND]
    P = np.array([[(-1 if l[0] == "L" else 1) * STAND[l[1:]][0], *STAND[l[1:]][1:]] for l in labels])[..., None].repeat(T, -1)
    for c in at:
        w = np.clip(1 - np.abs(np.arange(T) - c) / 100, 0, 1) ** 1.5
        for m, (y, z) in {"RANK": (.8, high), "RKNE": (.45, (high + .95) / 2)}.items():
            i = labels.index(m)
            P[i, 1] += w * (y - P[i, 1, 0])
            P[i, 2] += w * (z - P[i, 2, 0])
    R = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    P = np.einsum("ij,mjt->mit", R, P) + np.random.default_rng(seed).normal(0, .003, P.shape)
    return P.transpose(1, 0, 2) * 1000, labels, rate


def test_reads_markers_and_finds_each_repetition():
    P, labels, rate = recording(1.5)
    P[:, labels.index("RANK"), 100:120] = 0                                        # marcador perdido un momento
    J = joints(P, labels, rate)[""]
    assert not np.isnan(J).any() and abs(len(J) - 180) <= 1
    K = strikes(J)
    assert [leg for _, leg in K] == [1, 1] and abs(K[0][0] - 48) <= 1 and abs(K[1][0] - 108) <= 1


def test_the_view_does_not_depend_on_where_he_faces_in_the_room():
    a, b = (camera(joints(*recording(1.5, turn=v))[""], 0.3) for v in (0.0, 2.0))
    assert np.abs(a - b).max() < 0.08
    assert a[48, 16, 0] > 0.8                                                      # el pie va hacia el rival


def test_exam_separates_low_from_high_only_once_it_starts():
    data = []
    for person in range(12):
        for c, h in ((1, .6), (2, 1.6)):
            J = joints(*recording(h + .02 * (person % 3), turn=person, seed=person * 2 + c))[""]
            for t, leg in strikes(J):
                data.append((f"B{person:04d}", c - 1, "E01", J[t - 36:t + 10], 36, leg, forward(J)))
    r = exam(data, before=(24, 0), folds=4)
    assert r[0]["aciertos"] > 0.95 and r[24]["aciertos"] < 0.8


def test_file_round_trip(tmp_path):
    ezc3d = __import__("pytest").importorskip("ezc3d")
    from rivalcast.lab import dataset
    P, labels, rate = recording(1.6)
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [rate]
    c["parameters"]["POINT"]["LABELS"]["value"] = labels
    c["data"]["points"] = np.concatenate([P, np.ones((1, *P.shape[1:]))])
    c.write(str(tmp_path / "2017-05-10-B0367-S04-E01-T01.c3d"))
    D = dataset(tmp_path)
    assert [(d[0], d[1], d[2], d[5]) for d in D] == [("B0367", 3, "aire", 1)] * 2
