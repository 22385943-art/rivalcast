import cv2
import numpy as np
import pytest

from rivalcast.kinematics import DETECT_DELAY, Moments, build_context
from rivalcast.model import RivalModel
from rivalcast.pose import PairTracker, extract, parse_rounds
from rivalcast.schema import Tape
from rivalcast.simulate import FPS, make_league, make_roster, simulate


def accuracy(azimuth):
    r = make_roster(8, np.random.default_rng(2))
    n = fam = var = det_n = 0
    for a in range(0, 8, 2):
        tape, ev = simulate(r[a], r[a + 1], 150, a, 70 + a, azimuth=azimuth)
        m = Moments(tape)
        for i in (0, 1):
            det = [(o / FPS, k, v) for o, _, k, v in m.events[i]]
            det_n += len(det)
            for t0, k, v in ev[i]:
                n += 1
                near = [d for d in det if abs(d[0] - t0) < 0.35 and d[1] == k]
                fam += bool(near)
                var += any(d[2] == v for d in near)
    return fam / n, var / n, fam / det_n


@pytest.mark.parametrize("azimuth,family,variant", [(90, .94, .90), (60, .84, .80), (120, .84, .80), (35, .78, .68)])
def test_techniques_are_named_from_any_camera_angle(azimuth, family, variant):
    f, v, precision = accuracy(azimuth)
    assert f > family and v > variant and precision > 0.7


def test_context_never_sees_the_future():
    r = make_roster(2, np.random.default_rng(1))
    m = Moments(simulate(r[0], r[1], 60, 0, 3)[0])
    cut, delay = 900, int(round(DETECT_DELAY * FPS))
    me, opp, dist, same = m.ordered(0).copy(), m.ordered(1).copy(), m.dist.copy(), m.stance[:, 0] == m.stance[:, 1]
    for x in (me, opp, dist):
        x[cut + 1:] = 9.0
    past = [[e for e in evs if e[1] + delay <= cut] for evs in m.events]
    np.testing.assert_allclose(m.X(0)[:cut + 1], build_context(me, opp, dist, same, *past, m.fps)[:cut + 1], atol=1e-6)


def test_probabilities_are_coherent_and_own_tape_gains_weight():
    ms = [Moments(x[1]) for x in make_league(8, 5, 150, seed=3)[1]]
    tr, va, te = ms[:12], ms[12:16], ms[16:]
    model = RivalModel().fit(tr, va, verbose=False)
    f = te[0].fighters[0]
    others, mine = [m for m in tr if f not in m.fighters], [m for m in tr if f in m.fighters]
    w = []
    for n in (1, 3):
        model.learn_fighters(others + mine[:n])
        fr = te[0].valid(30)
        P, own = model.predict(te[0], 0, fr)
        assert ((P >= 0) & (P <= 1)).all() and ((own > -1e-9) & (own < 1 + 1e-9)).all()
        for q in model.predict_variants(te[0], 0, fr):
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
        w.append(own.mean())
    assert w[1] > w[0]


def test_unreadable_frames_are_excluded(tmp_path):
    r = make_roster(2, np.random.default_rng(1))
    tape = simulate(r[0], r[1], 60, 0, 3)[0]
    tape.px[300:360, 1, :, 2] = 0
    tape.cuts = (900,)
    tape.save(tmp_path / "t.npz")
    m = Moments(Tape.load(tmp_path / "t.npz"))
    v = m.valid(1)
    assert not ((v >= 300) & (v < 360)).any() and not ((v >= 897) & (v < 900 + 1.6 * FPS)).any()
    assert np.isfinite(m.X(0)).all()


class ScriptedPose:
    """Sustituye a la red: devuelve a los peleadores desordenados y con un árbitro en medio."""

    def __init__(self, tape):
        self.t, self.k, self.rng = tape, -1, np.random.default_rng(0)

    def _person(self, px, m, tag):
        from rivalcast.blaze import Person
        p = Person(px.astype(np.float32), m, 1.0, (tag,), None, np.r_[px[:, :2].min(0), px[:, :2].max(0)])
        return p

    def landmarks(self, rgb, roi):
        i = roi[0]
        return self._person(self.t.px[self.k, i], self.t.m[self.k, i], i) if i < 2 else self._ref()

    def _ref(self):
        px = self.t.px[self.k, 0].copy()
        px[:, :2] = px[:, :2] * 0.8 + (350, 60)
        return self._person(px, self.t.m[self.k, 0], 2)

    def people(self, rgb):
        out = [self._person(self.t.px[self.k, i], self.t.m[self.k, i], i) for i in (0, 1)] + [self._ref()]
        return [out[j] for j in self.rng.permutation(3)]


def test_reader_keeps_identities_across_cuts(tmp_path):
    r = make_roster(2, np.random.default_rng(1))
    tape = simulate(r[0], r[1], 8, 0, 3, noise=0.2, azimuth=90)[0]
    tape.px[..., 2] = .9
    pose, path = ScriptedPose(tape), str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1920, 1080))
    for t in range(240):
        img = np.full((1080, 1920, 3), 190 if t < 120 else 60, np.uint8)       # corte de plano a mitad
        for i, col in ((0, (30, 30, 210)), (1, (200, 70, 30))):
            p = tape.px[t, i, :, :2]
            for q, r, c, w in ((p[[5, 6]].mean(0), p[[11, 12]].mean(0), (120, 150, 200), 120), (p[[13, 14]].mean(0), p[[15, 16]].mean(0), (120, 150, 200), 90),
                               (p[13], p[15], (120, 150, 200), 40), (p[14], p[16], (120, 150, 200), 40),
                               (p[[11, 12]].mean(0), p[[13, 14]].mean(0), col, 110)):
                cv2.line(img, tuple(q.astype(int).tolist()), tuple(r.astype(int).tolist()), c, w)
        vw.write(img)
    vw.release()
    step = PairTracker.step

    def counted(self, rgb):
        pose.k += 1
        return step(self, rgb)

    PairTracker.step = counted
    try:
        out = extract(path, ("a", "b"), pose=pose, verbose=False)
    finally:
        PairTracker.step = step
    err = np.abs(out.px[:, :, :, :2] - tape.px[:len(out.px), :, :, :2]).max((2, 3))
    assert len(out.cuts) == 1 and (err < 1).all(1).mean() > 0.97


def test_same_model_learns_across_disciplines_and_rules_apply():
    ms = []
    for k, x in enumerate(make_league(8, 5, 150, seed=3)[1]):
        x[1].discipline = "boxing" if k % 2 else "mma"
        ms.append(Moments(x[1]))
    box = [m for m in ms if m.tape.discipline == "boxing"]
    assert all(e[2] < 5 for m in box for i in (0, 1) for e in m.events[i])          # en boxeo no hay patadas
    model = RivalModel().fit(ms[:12], ms[12:16], verbose=False)
    assert model.predict(ms[16], 0, ms[16].valid(60))[0].shape[1] == 8


def test_auto_mode_finds_movements_without_a_catalogue():
    """Sin decirle el deporte: los grupos que descubre deben corresponder con las técnicas ocultas."""
    from rivalcast.vocab import Vocabulary
    from rivalcast.simulate import UP
    league = make_league(12, 3, 200, seed=5)[1]
    voc = Vocabulary().fit([x[1] for x in league[:12]], verbose=False)
    sport = voc.sport()
    ms = [Moments(x[1], sport) for x in league]
    C, lost, n = np.zeros((8, sport.n)), 0, 0
    for m, (_, _, ev) in zip(ms[12:], league[12:]):
        for i in (0, 1):
            for t0, k, v in ev[i]:
                near = [e for e in m.events[i] if abs(e[1] / FPS - t0 - UP[k]) < .25]
                n += 1
                lost += not near
                if near:
                    C[k, near[0][2]] += 1
    legs = C[5] + C[6]
    leg_groups = legs > C.sum(0) * 0.5
    assert lost / n < 0.2 and C.max(0).sum() / C.sum() > 0.55
    assert legs[leg_groups].sum() / legs.sum() > 0.9                               # piernas y manos no se mezclan
    model = RivalModel().fit(ms[:10], ms[10:12], verbose=False)
    assert model.predict(ms[12], 0, ms[12].valid(60))[0].shape[1] == sport.n


def test_round_times():
    assert parse_rounds("12:30-17:30,1:02:00-1:07:00") == [(750, 1050), (3720, 4020)]


def test_download_options_are_parsed():
    from rivalcast.sources import choose, parse_files
    row = '<tr><td><a href="/download/videofile/{}">Download</a></td><td>{}</td><td>{} kbps</td><td>{}</td></tr>'
    html = "<table><tr><th>Download</th></tr>" + "".join(row.format(*r) for r in (
        (717139, "486x274", 300, "156 MB"), (717151, "720x406", 1500, "619 MB"), (717153, "1280x720", 3000, "1 GB"), (717138, "1280x720", 9219, "4 GB")))
    files = parse_files(html)
    assert len(files) == 4 and choose(files)[4].endswith("717153")


def test_style_forecast_uses_only_the_past():
    """Cambiar los combates futuros no puede cambiar la previsión de los anteriores."""
    from datetime import datetime, timedelta

    from rivalcast.stats import NW, StyleModel
    rng = np.random.default_rng(0)
    rate = rng.gamma(2, 1, (30, NW)) + .1

    def league(change):
        out = []
        for k in range(600):
            a, b = rng2.choice(30, 2, replace=False)
            y = np.stack([rng2.poisson(rate[a] * 10), rng2.poisson(rate[b] * 10)]).astype(float)
            out.append(dict(date=datetime(2015, 1, 1) + timedelta(days=5 * k), event=str(k), names=(f"p{a}", f"p{b}"), minutes=10.0,
                            tries=y * (5 if change and k >= 400 else 1), weight="Bout"))
        return out

    rng2 = np.random.default_rng(1)
    x = StyleModel(league(False))
    rng2 = np.random.default_rng(1)
    z = StyleModel(league(True))
    cut = x.date <= datetime(2015, 1, 1) + timedelta(days=5 * 400)
    np.testing.assert_allclose(x.Z[cut], z.Z[cut])
    idx = np.flatnonzero(cut & (x.date >= datetime(2017, 1, 1)))
    for p, q in zip(x._parts(idx, None), z._parts(idx, None)):
        np.testing.assert_allclose(p, q)


def _possession(seed=0, T=200):
    from rivalcast.court import Possession
    rng = np.random.default_rng(seed)
    xy = np.array([7.5, 6]) + rng.normal(0, 2, (1, 6, 2)) + np.cumsum(rng.normal(0, .04, (T, 6, 2)), 0)
    return Possession(1, xy, [1, 2, 3, 4, 5, 6], np.array([True] * 3 + [False] * 3))


def test_court_context_never_sees_the_future():
    from rivalcast.court import context
    a, b = _possession(), _possession()
    b.xy[120:] += 3
    np.testing.assert_array_equal(context(a)[:120], context(b)[:120])


def test_court_directions():
    """Desde la línea de triples mirando al aro, la derecha del jugador es la derecha de la imagen (x decrece)."""
    from rivalcast.court import BASKET, MOVES, moves
    p = _possession()
    for name, v in dict(attack=(0, -2), open=(0, 2), right=(-2, 0), left=(2, 0), stay=(0, 0)).items():
        p.xy = BASKET + [0, 6] + np.arange(200)[:, None, None] / 30 * np.array(v, float) + np.zeros((200, 6, 2))
        assert (moves(p)[0] == MOVES.index(name)).all(), name


def test_lineup_leaves_the_referee_out():
    """El árbitro viste parecido a un equipo y está siempre a la vista, pero no marca a nadie."""
    from rivalcast.team import lineup
    rng = np.random.default_rng(0)
    base = np.array([[13.5, 10.5], [3, 5], [7, 8], [12, 6], [4, 5.5], [7, 9], [12, 7]], float)       # el 0 es el árbitro
    color = np.array([[137, 105]] + [[140, 105]] * 3 + [[106, 152]] * 3, float)
    seen = [(base + rng.normal(0, .05, base.shape), color + rng.normal(0, 3, color.shape)) for _ in range(20)]
    _, pick, _ = lineup(seen, 16)
    assert {frozenset(pick[:3]), frozenset(pick[3:])} == {frozenset({1, 2, 3}), frozenset({4, 5, 6})}


def test_roster_recovers_a_hidden_player():
    from rivalcast.team import Roster
    path = lambda t: np.array([[2 + .1 * t, 5], [8, 5], [12, 8]])
    color = np.array([[140, 105], [106, 152], [140, 105]], float)
    r = Roster(16, 0, path(0), color)
    for t in range(1, 20):
        show = [1, 2] if 5 <= t < 15 else [2, 0, 1]
        got = r.step(t, path(t)[show], color[show])
        assert [show[g] if g >= 0 else None for g in got] == [None if 5 <= t < 15 else 0, 1, 2]


def test_court_is_found_from_its_floor():
    import cv2
    from rivalcast.team import find_court
    img = np.full((450, 800, 3), (150, 150, 145), np.uint8)
    q = np.array([[560, 240], [770, 370], [180, 250], [40, 400]])
    cv2.fillPoly(img, [q[[0, 1, 3, 2]]], (90, 110, 200))
    boxes = np.array([[x - 12, y - 60, x + 12, y, .9] for x, y in ((300, 300), (420, 340), (520, 290), (100, 230), (600, 330))], float)
    for x0, y0, x1, y1, _ in boxes.astype(int):
        cv2.rectangle(img, (x0, y0), (x1, y1), (30, 30, 30), -1)
    assert np.abs(find_court(img, boxes) - q).max() < 8


def test_video_forecast_never_sees_the_future():
    """Cambiar lo que se lee después de un fotograma no cambia los porcentajes hasta ese fotograma."""
    from rivalcast.court_video import forecast
    from rivalcast.team import Reading

    class Stub:
        def predict(self, X, who):
            z = np.stack([X[:, k::5].sum(1) for k in range(5)], 1)
            e = np.exp(z / 50 - (z / 50).max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)

    def reading(change):
        r = Reading()
        r.fps, r.frames, r.start, r.team = 16, [None] * 60, 0, np.repeat([0, 1], 3)
        r.xy, r.owner = _possession(T=60).xy.copy(), [None] * 10 + [1] * 50
        if change:
            r.xy[31:] += 2
            r.owner[31:] = [4] * 29
        return r

    a, b = forecast(Stub(), reading(False))[0], forecast(Stub(), reading(True))[0]
    np.testing.assert_array_equal(a[:31], b[:31])
    assert np.abs(a[40:] - b[40:]).max() > 0


def test_two_people_in_one_frame_are_never_merged():
    """Dos peleadores que visten casi igual siguen siendo dos si salen juntos."""
    from rivalcast.pose import group_people
    rng = np.random.default_rng(0)
    base = np.ones(40)
    a, b = base.copy(), base.copy()
    a[:4] += 1.2
    b[4:8] += 1.2
    F = np.stack([v + rng.normal(0, .05, 40) for _ in range(12) for v in (a, b)])
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    lab = group_people(F, np.repeat(np.arange(12), 2))
    assert len(set(lab[::2])) == 1 and len(set(lab[1::2])) == 1 and lab[0] != lab[1]


class _Crowd:
    """Lector de mentira: el árbitro sale siempre y uno de los peleadores, la mitad de las veces."""

    def __init__(self):
        self.t = -1

    def people(self, rgb):
        from types import SimpleNamespace
        self.t += 1
        out = []
        for x, skin, color, there in ((100, .85, (200, 40, 40), True), (250, .85, (40, 60, 200), self.t % 2 == 0), (400, .42, (20, 20, 20), True)):
            if there:
                px = np.zeros((17, 3), np.float32)
                px[:, 0], px[:, 1], px[:, 2] = x, np.linspace(40, 220, 17), 1
                rgb[20:240, x - 40:x + 40] = color
                out.append(SimpleNamespace(px=px, box=np.array([x - 30, 30, x + 30, 230]), skin=skin))
        return out


def test_scout_does_not_take_the_referee_for_a_fighter():
    from rivalcast.pose import look_of, scout
    crowd = _Crowd()
    (a, b), _ = scout(crowd, [np.full((260, 500, 3), 128, np.uint8) for _ in range(12)], False)
    crowd.t, img = -1, np.full((260, 500, 3), 128, np.uint8)
    looks = [look_of(img, p.px) for p in crowd.people(img)]
    likes = np.array([[float(k @ v) for v in looks] for k in (a, b)])
    assert set(likes.argmax(1)) == {0, 1}


def test_raised_leg_is_read_from_one_frame():
    from rivalcast.kinematics import raised_leg
    from rivalcast.schema import LAN, LHIP, LKN, LSH, RAN, RHIP, RKN, RSH
    px = np.ones((17, 3), np.float32)
    for k, xy in {LSH: (90, 50), RSH: (110, 50), LHIP: (92, 110), RHIP: (108, 110), LKN: (92, 160), RKN: (108, 160), LAN: (92, 210), RAN: (108, 210)}.items():
        px[k, :2] = xy
    rival = px + np.float32([80, 0, 0])
    assert raised_leg(px, rival) is None
    kick = px.copy()
    kick[RKN, :2], kick[RAN, :2] = (150, 100), (195, 90)
    assert raised_leg(kick, rival) == ("derecha", True, "cuerpo")
    kick[RAN, :2] = (150, 145)
    assert raised_leg(kick, rival)[1] is False


def _bout(seed=0, T=400):
    """Dos esqueletos cualesquiera que se mueven, en unidades de alto de imagen."""
    rng = np.random.default_rng(seed)
    body = np.array([[0, -.5]] * 5 + [[-.05, -.4], [.05, -.4], [-.1, -.3], [.1, -.3], [-.1, -.35], [.1, -.35], [-.04, -.2], [.04, -.2], [-.05, -.1], [.05, -.1], [-.06, 0], [.06, 0]])
    X = np.ones((T, 2, 17, 3))
    X[..., :2] = body + np.array([[.5, .8], [1.1, .8]])[:, None] + np.cumsum(rng.normal(0, .003, (T, 2, 1, 2)), 0) + rng.normal(0, .01, (T, 2, 17, 2))
    return X


def test_strike_target_leaves_out_what_has_already_started():
    from rivalcast.strikes import END, GAP, target
    y = target([(100, 0, 2)], 200)
    assert (y[100 - END:100 - GAP + 1, 0] == 2).all() and y[:, 0].sum() == 2 * (END - GAP + 1) and y[:, 1].sum() == 0


def test_strike_pose_does_not_depend_on_the_camera_side():
    """La misma pelea vista en espejo, más cerca y en otro sitio de la imagen da la misma postura."""
    from rivalcast.strikes import canonical
    a, b = _bout(), _bout()
    b[..., 0] = 3 - b[..., 0]
    b[..., :2] = b[..., :2] * 1.7 + .4
    np.testing.assert_allclose(canonical(a), canonical(b), atol=1e-3)


def test_strike_model_never_sees_the_future():
    from rivalcast.strikes import StrikeModel, canonical, smooth

    class Net:
        def __init__(self, seed, D):
            self.w = np.random.default_rng(seed).normal(0, .05, (D, 3))

        def predict_proba(self, X):
            e = np.exp(np.clip(X @ self.w[:X.shape[1]], -5, 5))
            return e / e.sum(1, keepdims=True)

    m = StrikeModel()
    m.detector = lambda C, ok, net=Net(1, 364): net.predict_proba(__import__("rivalcast.strikes", fromlist=["window"]).window(C, (-10, -6, -3, 0, 3, 6, 10)).reshape(2 * len(C), -1)).reshape(-1, 2, 3)
    m.linear, m.trees, m.kappa = Net(2, 400), Net(3, 400), 60
    a, b, ok, no = _bout(), _bout(), np.ones(400, bool), np.zeros(400, bool)
    b[250:, 0, :, :2] += .3
    pa, pb = (m.predict(canonical(smooth(x, no)), ok) for x in (a, b))
    np.testing.assert_array_equal(pa[:250], pb[:250])
    assert np.abs(pa[260:] - pb[260:]).max() > 0
