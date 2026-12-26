"""Punto de partida con estadística real de la UFC: qué hace cada peleador y quién pelea como él.

La estadística no dice cómo se mueve nadie ni qué hizo justo antes: eso solo lo da el vídeo. Aporta lo que al vídeo le
falta cuando hay pocas peleas de alguien: con qué frecuencia lanza cada cosa, quiénes son sus similares y cuánto
cambia según el rival que tiene delante.

    ritmo previsto = (peso · lo que ha hecho él + (1 - peso) · lo que hicieron después los que venían haciendo lo mismo)
                     · cuánto recibe este rival frente a lo normal

El peso crece con sus minutos de pelea. Cuánto, se ajusta con combates anteriores a los de examen.

Los datos no van en este repositorio. Se leen de una copia local de github.com/Greco1899/scrape_ufc_stats (GPL-3.0).
"""
import csv
import itertools
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

WHAT = ["head", "body", "leg", "takedown", "clinch"]
WHAT_ES = ["Golpes a la cabeza", "Golpes al cuerpo", "Golpes a la pierna", "Intentos de derribo", "Golpes en el clinch"]
NW = len(WHAT)


def _tries(s):
    """'7 de 13' -> 13 intentos. Interesa lo que lanza, no lo que acierta."""
    try:
        return int(s.split(" of ")[1])
    except (IndexError, ValueError, AttributeError):
        return None


def _minutes(rnd, clock, fmt):
    """Duración real del combate. Solo formatos con asaltos de duración conocida."""
    try:
        m, s = clock.split(":")
        lens = [int(x) for x in fmt[fmt.index("(") + 1:fmt.index(")")].split("-")]
        return sum(lens[:int(rnd) - 1]) + int(m) + int(s) / 60
    except (ValueError, IndexError):
        return None


def load_fights(folder):
    """Combates en orden cronológico: [dict(date, names, minutes, tries (2, NW), weight)]."""
    read = lambda f: csv.DictReader(open(Path(folder) / f, encoding="utf-8"))
    clean = lambda s: " ".join((s or "").split())
    dates = {clean(r["EVENT"]): datetime.strptime(r["DATE"].strip(), "%B %d, %Y") for r in read("ufc_event_details.csv")}
    seen, dup = set(), set()
    for r in read("ufc_fighter_tott.csv"):
        n = clean(r["FIGHTER"])
        (dup if n in seen else seen).add(n)                               # dos personas con el mismo nombre: fuera
    info = {}
    for r in read("ufc_fight_results.csv"):
        k = clean(r["EVENT"]), clean(r["BOUT"])
        info[k] = (_minutes(r["ROUND"], r["TIME"].strip(), r["TIME FORMAT"]), clean(r["WEIGHTCLASS"]))
    count = defaultdict(lambda: defaultdict(lambda: np.zeros(NW)))
    bad = set()
    for r in read("ufc_fight_stats.csv"):
        k = clean(r["EVENT"]), clean(r["BOUT"])
        v = [_tries(r[c]) for c in ("HEAD", "BODY", "LEG", "TD", "CLINCH")]
        if None in v or not clean(r["FIGHTER"]):
            bad.add(k)
        else:
            count[k][clean(r["FIGHTER"])] += v
    out = []
    for k, c in count.items():
        mins, weight = info.get(k, (None, ""))
        if k in bad or len(c) != 2 or not mins or mins < 0.5 or k[0] not in dates or dup & set(c):
            continue
        a, b = c
        out.append(dict(date=dates[k[0]], event=k[0], names=(a, b), minutes=mins, tries=np.stack([c[a], c[b]]), weight=weight))
    return sorted(out, key=lambda f: f["date"])


class StyleModel:
    """Recorre los combates en orden. Cada previsión usa solo lo ocurrido antes de esa fecha."""

    def __init__(self, fights):
        self.fights = fights
        done, took, mins = defaultdict(lambda: np.zeros(NW)), defaultdict(lambda: np.zeros(NW)), defaultdict(float)
        tot, tmin = np.zeros(NW), 0.0
        rows, k = [], 0
        while k < len(fights):                                             # de velada en velada
            e = k
            while e < len(fights) and fights[e]["date"] == fights[k]["date"]:
                e += 1
            g = tot / tmin if tmin > 200 else None
            for f in fights[k:e]:
                for i in (0, 1):
                    me, op = f["names"][i], f["names"][1 - i]
                    if g is not None:
                        rows.append(dict(date=f["date"], event=f["event"], me=me, opp=op, g=g, done=done[me].copy(), m=mins[me],
                                         took=took[op].copy(), mo=mins[op], y=f["tries"][i], dur=f["minutes"],
                                         women="Women" in f["weight"]))
            for f in fights[k:e]:
                for i in (0, 1):
                    me = f["names"][i]
                    done[me] += f["tries"][i]
                    took[me] += f["tries"][1 - i]
                    mins[me] += f["minutes"]
                    tot += f["tries"][i]
                    tmin += f["minutes"]
            k = e
        self.now = dict(done=done, took=took, mins=mins, g=tot / tmin)
        col = lambda n: np.array([r[n] for r in rows], float)
        self.rows, self.date = rows, np.array([r["date"] for r in rows])
        self.g, self.done, self.m, self.took, self.mo, self.y, self.dur = (col(n) for n in ("g", "done", "m", "took", "mo", "y", "dur"))
        self.Z = self._profile(self.done, self.m, self.g)
        self.women = np.array([r["women"] for r in rows])
        self.sex = {f["names"][i]: "Women" in f["weight"] for f in fights for i in (0, 1)}

    @staticmethod
    def _profile(done, m, g, k=8.0):
        """Estilo: cuánto se aparta de la media en cada cosa, prudente si hay pocos minutos."""
        m = np.asarray(m)[..., None]
        return np.log((done + k * g) / ((m + k) * g)) * np.array([1, 1, 1, 1.3, .8])

    def similar_rates(self, z, m, pool, k=60, exclude=None, women=None):
        """Ritmo que tuvieron en su SIGUIENTE combate quienes llegaban con un perfil como z."""
        ok = pool & (self.m > 10)
        if exclude is not None:
            ok = ok & (self.who != exclude)
        if women is not None:
            ok = ok & (self.women == women)
        idx = np.flatnonzero(ok)
        k = min(k, len(idx) - 1)
        d = ((self.Z[idx] - z) ** 2).mean(1) + 0.05 * (np.log1p(self.m[idx]) - np.log1p(m)) ** 2
        near = np.argpartition(d, k)[:k]
        top = idx[near]
        w = np.exp(-d[near] / (np.median(d[near]) + 1e-9)) * self.dur[top]
        rel = self.y[top] / (self.dur[top, None] * self.g[top])
        return (w[:, None] * rel).sum(0) / w.sum()

    @property
    def who(self):
        if not hasattr(self, "_who"):
            self._who = np.array([r["me"] for r in self.rows])
        return self._who

    def _parts(self, idx, since):
        """Piezas de la previsión. Los similares salen de combates anteriores al año de cada fila."""
        sim = np.zeros((len(idx), NW))
        years = np.array([self.date[i].year for i in idx])
        for y in np.unique(years):
            pool = self.date < datetime(y, 1, 1)
            for j in np.flatnonzero(years == y):
                sim[j] = self.similar_rates(self.Z[idx[j]], self.m[idx[j]], pool, exclude=self.who[idx[j]], women=self.women[idx[j]])
        own = self.done[idx] / (np.maximum(self.m[idx, None], 1e-6) * self.g[idx])
        opp = (self.took[idx] + 25 * self.g[idx]) / ((self.mo[idx, None] + 25) * self.g[idx])
        return own, sim, opp

    @staticmethod
    def mix(own, sim, opp, m, kappa, beta):
        w = (m / (m + kappa))[:, None] if np.ndim(m) else m / (m + kappa)
        return (w * np.where(np.isfinite(own), own, 0) + (1 - w) * sim) * opp ** beta

    def fit(self, tune=("2016-01-01", "2022-01-01")):
        a, b = (datetime.fromisoformat(x) for x in tune)
        idx = np.flatnonzero((self.date >= a) & (self.date < b))
        own, sim, opp = self._parts(idx, a)
        self.params = []
        for j in range(NW):
            best = (1e9, None)
            for kappa, beta in itertools.product((3, 8, 20, 40, 80, 160, 400), (0, .25, .5, .75, 1)):
                lam = self.mix(own[:, [j]], sim[:, [j]], opp[:, [j]], self.m[idx], kappa, beta)[:, 0] * self.g[idx, j] * self.dur[idx]
                L = deviance(self.y[idx, j], lam).mean()
                if L < best[0]:
                    best = (L, (kappa, beta))
            self.params.append(best[1])
        return self

    def examine(self, since="2022-01-01", seed=0):
        """Nota en combates posteriores al ajuste, con margen de error por remuestreo de veladas."""
        idx = np.flatnonzero((self.date >= datetime.fromisoformat(since)) & (self.m > 0))
        own, sim, opp = self._parts(idx, None)
        base = self.g[idx] * self.dur[idx, None]
        k = np.array([p[0] for p in self.params])
        w = self.m[idx, None] / (self.m[idx, None] + k)
        P = {"media de la UFC": base, "su propia media": np.maximum(own, .02) * base,
             "su media, prudente": (w * own + (1 - w)) * base, "solo similares": sim * base,
             "él y similares": (w * own + (1 - w) * sim) * base,
             "él, similares y rival": np.stack([self.mix(own[:, [j]], sim[:, [j]], opp[:, [j]], self.m[idx], *self.params[j])[:, 0] for j in range(NW)], 1) * base}
        D = {n: deviance(self.y[idx], p) for n, p in P.items()}
        ev = np.array([self.rows[i]["event"] for i in idx])
        names, inv = np.unique(ev, return_inverse=True)
        rng = np.random.default_rng(seed)
        per = lambda x: np.stack([np.bincount(inv, x[:, j], len(names)) for j in range(NW)], 1)
        A, B = per(D["su media, prudente"]), per(D["él, similares y rival"])    # contra el rival más duro
        boot = [(lambda s: 100 * (1 - B[s].sum(0) / A[s].sum(0)))(rng.integers(0, len(names), len(names))) for _ in range(1000)]
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        return dict(n=len(idx), veladas=len(names), error={n: d.mean(0) for n, d in D.items()},
                    mejora=100 * (1 - B.sum(0) / A.sum(0)), lo=lo, hi=hi)

    def fighter(self, name, rival=None):
        """Ritmo previsto por minuto para su próximo combate y de dónde sale."""
        n = self.now
        if n["mins"][name] == 0:
            raise SystemExit(f"No encuentro a {name} en la estadística")
        g, m = n["g"], n["mins"][name]
        z = self._profile(n["done"][name], m, g)
        own = n["done"][name] / (m * g)
        sim = self.similar_rates(z, m, np.ones(len(self.rows), bool), exclude=name, women=self.sex[name])
        opp = (n["took"][rival] + 25 * g) / ((n["mins"][rival] + 25) * g) if rival else np.ones(NW)
        w = np.array([m / (m + p[0]) for p in self.params])
        rate = np.array([self.mix(own[[j]], sim[[j]], opp[[j]], m, *self.params[j])[0] for j in range(NW)]) * g
        names = [k for k in n["mins"] if n["mins"][k] > 30 and k != name and self.sex[k] == self.sex[name]]
        P = np.stack([self._profile(n["done"][k], n["mins"][k], g) for k in names])
        near = [names[i] for i in np.argsort(((P - z) ** 2).mean(1))[:5]]
        return dict(minutes=m, own=own * g, similar=sim * g, ufc=g, weight=w, rate=rate, in_a_second=1 - np.exp(-rate / 60), like=near)


def deviance(y, lam):
    lam = np.maximum(lam, 1e-3)
    return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / lam), 0) - (y - lam))
