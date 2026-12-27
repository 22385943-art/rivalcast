"""Lector de cámara fija: quién es quién por el color y dónde está el tapiz."""
import cv2
import numpy as np

from rivalcast.fixed import colours, find_mat


def body(chest, head, legs):
    f = np.full((400, 300, 3), 90, np.uint8)
    q = np.zeros((17, 3))
    q[:5] = (150, 70, 1)
    q[[5, 6]], q[[11, 12]] = [(130, 110, 1), (170, 110, 1)], [(135, 200, 1), (165, 200, 1)]
    q[[13, 14]], q[[15, 16]] = [(130, 280, 1), (170, 280, 1)], [(125, 360, 1), (175, 360, 1)]
    cv2.rectangle(f, (110, 195), (190, 375), legs, -1), cv2.rectangle(f, (115, 100), (185, 200), chest, -1), cv2.circle(f, (150, 60), 28, head, -1)
    return cv2.cvtColor(f, cv2.COLOR_RGB2LAB), q


def test_helmet_chest_and_trousers_say_who_it_is():
    blue, red, white, black = (30, 40, 150), (190, 30, 40), (225, 228, 232), (15, 15, 20)
    for j, c in ((0, blue), (1, red)):
        chest, head, legs = colours(*body(c, c, white))
        assert chest[j] > .8 and head[j] > .6 and chest[1 - j] < .1 and legs > .8
        chest, head, legs = colours(*body(white, c, white))                        # de espaldas solo se ve el casco
        assert chest[j] < .1 and head[j] > .6
    assert colours(*body((150, 180, 215), black, black))[2] < .1                   # el árbitro lleva pantalón negro


def test_finds_where_the_mat_starts_even_with_people_on_it(tmp_path):
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1024, 576))
    for t in range(40):
        f = np.full((576, 1024, 3), 70, np.uint8)
        f[320:] = (200, 150, 20)                                                   # BGR
        cv2.rectangle(f, (20 * t, 200), (20 * t + 60, 420), (240, 240, 240), -1)
        out.write(f)
    out.release()
    assert np.abs(find_mat(path, 0, 4, 20)[50:-50] - 320).max() <= 4
