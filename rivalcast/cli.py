"""Analiza peleas reales y escribe el vídeo con la probabilidad de cada técnica, fotograma a fotograma.

  python -m rivalcast fetch    boxeo-2011-141
  python -m rivalcast read     pelea.mp4 --left gaethje --right pimblett --order 20260124 --rounds 10:00-15:00,16:00-21:00
  python -m rivalcast train    tapes
  python -m rivalcast report   tapes --fighter gaethje
  python -m rivalcast video    pelea.mp4 --tape tapes/20260124_pelea.npz --tapes tapes --fighter gaethje --start 5:00 --end 7:00
  python -m rivalcast style    scrape_ufc_stats --fighter "Justin Gaethje" --rival "Paddy Pimblett"
  python -m rivalcast court    TrackID3x3 --out baloncesto.mp4
  python -m rivalcast strikes  StrikeMetrics
  python -m rivalcast watch    videos/20120430_boxeo-2012-132.mp4
  python -m rivalcast punches  rounds --since 20120401
  python -m rivalcast cage     videos/20240413_mma-2024-1.mp4 --clock 915,960,1025,1080
  python -m rivalcast selftest
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .kinematics import COMBAT, Moments
from .model import RivalModel, describe, discover_patterns
from .schema import RULES, Tape, load_folder


def chunks(tapes, minutes, sport=COMBAT):
    """Trocea las peleas en asaltos, en orden. Permite aprender cuando hay pocas."""
    out = []
    for t in tapes:
        total = len(t.px) / t.fps
        for a in np.arange(0, total - 45, minutes * 60):
            out.append(Moments(t.cut(a, min(a + minutes * 60, total)), sport))
    return out


def scorecard(model, test, seed=0):
    """Nota en tape no visto, con margen de error por remuestreo de trozos enteros."""
    per = [model.evaluate([m])[0] for m in test]
    M = {k: np.stack([p[k] for p in per]) for k in per[0]}
    gain = (M["frecuencia_habitual"] - M["mezcla"]).mean(1)
    idx = np.random.default_rng(seed).integers(0, len(gain), (2000, len(gain)))
    lo, hi = np.quantile(gain[idx].mean(1), [.025, .975])
    b = M["frecuencia_habitual"].mean()
    return dict(perdida={k: round(float(v.mean()), 4) for k, v in M.items()},
                mejora_por_familia_pct={model.sport.families[a]: round(float(100 * (1 - M["mezcla"][:, a].mean() / M["frecuencia_habitual"][:, a].mean())), 2)
                                        for a in range(model.sport.n)},
                mejora_pct=round(float(100 * gain.mean() / b), 2), ic95=[round(float(100 * v / b), 2) for v in (lo, hi)],
                variantes=model.evaluate_variants(test))


def print_report(model, ms, fid):
    mine = [(m, i) for m in ms for i in (0, 1) if m.fighters[i] == fid]
    if not mine:
        raise SystemExit(f"No hay tape de {fid}")
    minutes = sum(m.T / m.fps for m, _ in mine) / 60
    print(f"\n{fid}: {minutes:.0f} min leídos. Pelean parecido: {', '.join(f for f, _ in model.similar_to(fid)) or 'nadie aún'}\n")
    count, VARIANTS, FAMILIES = {}, model.sport.variants, model.sport.families
    for m, i in mine:
        for _, _, a, v in m.events[i]:
            count[a, v] = count.get((a, v), 0) + 1
    total = sum(count.values())
    for (a, v), n in sorted(count.items(), key=lambda x: -x[1]):
        print(f"  {VARIANTS[a][v][1]:<30}{n:>5}  {100 * n / total:4.0f}%   {n / minutes:.1f} por minuto")
    print("\nHábitos (margen del 99%):")
    for d in discover_patterns([m for m, _ in mine], fid)[:10] or []:
        print(f"  {describe(d['cond'], model.sport)}: {FAMILIES[d['action']].lower()} el {100 * d['p']:.0f}% ({100 * d['low']:.0f}-{100 * d['high']:.0f}), "
              f"normal {100 * d['base']:.0f}%, visto {d['n']} veces; sobre todo {VARIANTS[d['action']][d['variant']][1].lower()} ({100 * d['variant_share']:.0f}%)")


def main():
    from .pose import parse_rounds
    ap = argparse.ArgumentParser(prog="rivalcast", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="descarga peleas reales de dominio público")
    f.add_argument("name", nargs="?", help="sin nombre, enseña la lista"), f.add_argument("--out", default="videos")
    e = sub.add_parser("read", help="vídeo real -> pose 3D de los dos peleadores")
    e.add_argument("video"), e.add_argument("--left", required=True, help="quien está a la izquierda al empezar el primer asalto")
    e.add_argument("--right", required=True), e.add_argument("--order", type=int, required=True, help="fecha: 20260124")
    e.add_argument("--rounds", help="tiempos de los asaltos en el vídeo: 10:00-15:00,16:00-21:00")
    e.add_argument("--discipline", default="mma", help=f"{', '.join(RULES)}, u otro deporte (con train --auto)")
    e.add_argument("--out", default="tapes"), e.add_argument("--quality", choices=["heavy", "full"], default="heavy")
    t = sub.add_parser("train", help="aprende de todas las peleas leídas")
    t.add_argument("tapes"), t.add_argument("--model", default="model.pkl"), t.add_argument("--round-minutes", type=float, default=5)
    t.add_argument("--auto", action="store_true", help="descubre los movimientos solo; vale para cualquier deporte de uno contra uno")
    r = sub.add_parser("report", help="qué hace un peleador, técnica a técnica")
    r.add_argument("tapes"), r.add_argument("--fighter", required=True), r.add_argument("--model", default="model.pkl")
    v = sub.add_parser("video", help="la pelea original con los porcentajes encima")
    v.add_argument("video"), v.add_argument("--tape", required=True), v.add_argument("--tapes", required=True)
    v.add_argument("--fighter", required=True), v.add_argument("--name"), v.add_argument("--model", default="model.pkl")
    v.add_argument("--start", default="0:00", help="minuto de pelea leída, sin contar descansos"), v.add_argument("--end")
    v.add_argument("--out", default="analisis.mp4")
    y = sub.add_parser("style", help="ritmo previsto y similares con estadística real de la UFC")
    y.add_argument("folder", help="copia local de github.com/Greco1899/scrape_ufc_stats"), y.add_argument("--fighter"), y.add_argument("--rival")
    c = sub.add_parser("court", help="baloncesto 3x3 real: examen en partidos no vistos, o el vídeo con --out")
    c.add_argument("folder", help="copia local de github.com/open-starlab/TrackID3x3"), c.add_argument("--out")
    c.add_argument("--check", action="store_true", help="error de la lectura del vídeo frente a las posiciones medidas")
    k = sub.add_parser("strikes", help="anticipar puños y patadas: examen en peleas profesionales reales no estudiadas")
    k.add_argument("folder", help="copia local de github.com/sswhitehat/StrikeMetrics---Kickboxing-AI-Tool")
    w = sub.add_parser("watch", help="lee un programa de boxeo entero: encuentra los asaltos y sigue a los dos, sin ayuda")
    w.add_argument("video"), w.add_argument("--out", default="rounds")
    g = sub.add_parser("cage", help="lee MMA en jaula con cámaras fijas: de pie o en el suelo, y los dos peleadores de pie")
    g.add_argument("video"), g.add_argument("--out", default="cage"), g.add_argument("--clock", required=True, help="zona del reloj: x0,y0,x1,y1 en 1920x1080")
    u = sub.add_parser("punches", help="qué mano va a salir: examen en combates posteriores, o el vídeo con --video")
    u.add_argument("folder", help="carpeta de `watch`"), u.add_argument("--since", default="20120401", help="aprende de lo anterior a esta fecha")
    u.add_argument("--video"), u.add_argument("--bout", help="por ejemplo 20120430_boxeo-2012-132_2"), u.add_argument("--round", type=int, default=0)
    u.add_argument("--start", help="minuto del vídeo"), u.add_argument("--end"), u.add_argument("--out", default="golpes.mp4")
    u.add_argument("--credit", default="")
    q = sub.add_parser("bout", help="lee un tramo de combate con petos azul y rojo y lo guarda para `kicks`")
    q.add_argument("video"), q.add_argument("--start", required=True), q.add_argument("--end", required=True)
    q.add_argument("--fixed", action="store_true", help="la cámara no se mueve: lectura más precisa"), q.add_argument("--out", required=True, help="kicks/nombre.npz")
    q = sub.add_parser("kicks", help="qué patada viene: cada combate se predice con lo aprendido en laboratorio y en los demás; o el vídeo con --video")
    q.add_argument("folder", help="carpeta con lo que guarda `bout`; al menos dos combates")
    q.add_argument("--lab", help="carpeta con los C3D de kárate; solo hace falta la primera vez"), q.add_argument("--model", default="lab.pkl")
    q.add_argument("--video"), q.add_argument("--bout", help="nombre del archivo, sin .npz"), q.add_argument("--start"), q.add_argument("--end")
    q.add_argument("--names", default="Azul,Rojo"), q.add_argument("--credit", default=""), q.add_argument("--out", default="patadas.mp4")
    s = sub.add_parser("selftest", help="comprueba el motor con peleas sintéticas (tarda unos minutos)")
    s.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    clock = lambda x: parse_rounds(f"{x}-{x}")[0][0]

    if a.cmd == "style":
        from .stats import WHAT_ES, StyleModel, load_fights
        model = StyleModel(load_fights(a.folder)).fit()
        if a.fighter:
            x = model.fighter(a.fighter, a.rival)
            print(f"{a.fighter}{f' contra {a.rival}' if a.rival else ''}: {x['minutes']:.0f} min de UFC. Pelean parecido: {', '.join(x['like'])}")
            print(f"{'por minuto':<24}{'previsto':>9}{'él':>8}{'similares':>11}{'UFC':>8}{'peso de él':>12}")
            for j, w in enumerate(WHAT_ES):
                print(f"{w:<24}{x['rate'][j]:>9.2f}{x['own'][j]:>8.2f}{x['similar'][j]:>11.2f}{x['ufc'][j]:>8.2f}{100 * x['weight'][j]:>11.0f}%")
        else:
            r = model.examine()
            print(f"{r['n']} actuaciones en {r['veladas']} veladas desde 2022, no vistas al ajustar")
            for j, w in enumerate(WHAT_ES):
                print(f"{w:<24}error {r['mejora'][j]:.0f}% menor que con su media prudente ({r['lo'][j]:.0f} a {r['hi'][j]:.0f})")
    elif a.cmd == "court" and a.check:
        from .court_video import CLIPS, check
        for clip in CLIPS:
            print(clip, json.dumps({k: round(v, 2) for k, v in check(a.folder, clip).items()}, ensure_ascii=False))
    elif a.cmd == "court" and a.out:
        from .court_video import render
        render(a.folder, a.out)
        print(f"Vídeo en {a.out}")
    elif a.cmd == "court":
        from .court import dataset, examine, load
        r = examine(dataset(load(a.folder)))
        print(f"{r['n']} momentos de {r['posesiones']} posesiones en partidos no vistos al aprender")
        for k in r["error"]:
            print(f"{k:<24}error {r['error'][k]:.3f}   aciertos {100 * r['acierto'][k]:.0f}%   dirección al arrancar desde parado {100 * r['desde_parado'][k]:.0f}%")
        for k, (m, lo, hi) in r["mejora"].items():
            print(f"error {m:.1f}% menor que '{k}' ({lo:.1f} a {hi:.1f})")
    elif a.cmd == "strikes":
        from .strikes import exam, kick_targets, load_all
        for when, r in kick_targets(a.folder).items():
            print(f"destino de la patada, {when}: error {r['mejora']:.1f}% menor que con la frecuencia ({r['entre'][0]:.1f} a {r['entre'][1]:.1f}), "
                  f"aciertos {100 * r['aciertos']:.0f}% frente a {100 * r['frecuencia']:.0f}%, {r['n']} patadas")
        for name, r in exam(load_all(a.folder)):
            print(f"{name}: {r['golpes']} golpes anotados, {r['n']} momentos")
            for k, (m, lo, hi) in r["mejora"].items():
                print(f"  error {m:.1f}% menor que '{k}' ({lo:.1f} a {hi:.1f})")
            print(f"  entre un momento con golpe y otro sin él, acierta cuál es el {100 * r['orden_golpe']:.0f}% de las veces")
    elif a.cmd == "watch":
        from .broadcast import read_video
        read_video(a.video, a.out)
    elif a.cmd == "cage":
        from .cage import read_cage
        read_cage(a.video, a.out, [int(v) for v in a.clock.split(",")])
    elif a.cmd == "punches":
        from .punches import OWN, PunchModel, exam, load_bouts
        bouts = load_bouts(a.folder)
        old, new = ([b for k, b in bouts.items() if (k < a.since) == past] for past in (True, False))
        if not old or not new:
            raise SystemExit(f"Hacen falta combates anteriores y posteriores a {a.since}")
        model = PunchModel().fit([r for b in old for r in b], own=OWN)
        if a.video:
            from .punch_video import from_bout
            from_bout(model, bouts[a.bout], a.round, a.video, a.out, clock(a.start), clock(a.end), a.credit)
            print(f"Vídeo en {a.out}")
        else:
            for what, own, history in (("lo general", None, False), ("+ lo que lleva de este combate", OWN, False), ("+ sus combates anteriores", OWN, True)):
                e = exam(model, new, own, history)
                print(f"{what:<32}error {e['mejora']:.1f}% menor que con la media ({e['entre'][0]:.1f} a {e['entre'][1]:.1f}), orden {100 * e['orden']:.0f}%, "
                      f"{e['golpes']} golpes, {e['n']} momentos")
    elif a.cmd == "bout":
        import numpy as np
        if a.fixed:
            from .fixed import read_fixed
            X, M, at = read_fixed(a.video, clock(a.start), clock(a.end), 2, Path(a.video).stem)
        else:
            from .kicks import read_bout
            X, M, at = read_bout(a.video, clock(a.start), clock(a.end))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, X=X, M=M, at=at)
        print(f"Guardado en {a.out}. Los dos a la vista el {100 * (~np.isnan(X[..., 0, 0])).all(1).mean():.0f}% del tiempo")
    elif a.cmd == "kicks":
        import pickle
        import numpy as np
        from .kinds import Lab, compare, exam, load
        if a.lab:
            from .lab import dataset
            Path(a.model).write_bytes(pickle.dumps(Lab(dataset(a.lab))))
        elif not Path(a.model).exists():
            raise SystemExit("La primera vez hace falta --lab, con las patadas de laboratorio")
        lab, bouts = pickle.loads(Path(a.model).read_bytes()), load(a.folder)
        if len(bouts) < 2:
            raise SystemExit("Hacen falta al menos dos combates: cada uno se predice con lo aprendido en los demás")
        coming, detail, said = exam(bouts, {k: lab.read(b) for k, b in bouts.items()})
        for k, r in coming.items():
            print("{}: {} patadas, {} momentos. Orden {:.0f}%, error {:.0f}% menor que con la frecuencia ({:.0f} a {:.0f})".format(
                k, r["patadas"], r["momentos"], 100 * r["orden"], *r["mejora"]))
            print("   se cumple: " + ", ".join(f"dice {p:.0f}% y pasa el {y:.0f}% (n = {n})" for n, p, y in r["cumple"]))
            print("   entre 0,4 y 1,2 s después: orden {:.0f}%, error {:.0f}% menor ({:.0f} a {:.0f})".format(100 * r["pronto"]["orden"], *r["pronto"]["mejora"]))
        together = [r["pronto"]["partes"] for r in coming.values()]
        print("Entre 0,4 y 1,2 s, todos juntos: error {:.0f}% menor ({:.0f} a {:.0f})".format(
            *compare(*(np.concatenate([p[k] for p in together]) for k in (0, 1)), np.concatenate([p[2] + 10**6 * n for n, p in enumerate(together)]))))
        for d, r in detail.items():
            for what, x in r.items():
                print("{} s antes, {:<7} acierta el {:.0f}%, la costumbre el {:.0f}% (n = {}), error {:.0f}% menor ({:.0f} a {:.0f})".format(
                    f"{d:.1f}".replace(".", ","), what, 100 * x["aciertos"], 100 * x["costumbre"], x["n"], *x["mejora"]))
        if a.video:
            from .kick_video import NOTE, Shot, film
            film([Shot(a.video, bouts[a.bout], said[a.bout], clock(a.start), clock(a.end), a.names.split(","), a.credit)], a.out, NOTE)
            print(f"Vídeo en {a.out}")
    elif a.cmd == "fetch":
        from .sources import CATALOG, fetch
        if a.name in CATALOG:
            fetch(a.name, a.out)
        else:
            for k, (vid, date, what, minutes, bouts) in CATALOG.items():
                print(f"{k:<16}{minutes:>4} min  {len(bouts) or '?'} combates  https://www.dvidshub.net/video/{vid}")
    elif a.cmd == "read":
        from .pose import extract
        Path(a.out).mkdir(exist_ok=True)
        path = Path(a.out) / f"{a.order}_{Path(a.video).stem}.npz"
        extract(a.video, (a.left, a.right), a.order, parse_rounds(a.rounds) if a.rounds else None, a.quality, discipline=a.discipline).save(path)
        print(f"Guardado en {path}")
    elif a.cmd == "train":
        tapes, sport = load_folder(a.tapes), COMBAT
        if a.auto:
            from .vocab import Vocabulary
            sport = Vocabulary().fit(tapes[:max(1, int(len(tapes) * .7))]).sport()
        ms = chunks(tapes, a.round_minutes, sport)
        if len(ms) < 3:
            raise SystemExit(f"Solo hay {len(ms)} asalto(s) leídos. Hacen falta 3 para aprender, ajustar y examinar")
        n = max(1, round(len(ms) * 0.15))
        tr, va, te = ms[:-2 * n], ms[-2 * n:-n], ms[-n:]
        model = RivalModel().fit(tr, va)
        model.learn_fighters(tr + va)
        print(json.dumps(scorecard(model, te), indent=2, ensure_ascii=False))
        model.learn_fighters(ms)
        model.save(a.model)
    elif a.cmd == "report":
        model = RivalModel.load(a.model)
        print_report(model, [Moments(x, model.sport) for x in load_folder(a.tapes)], a.fighter)
    elif a.cmd == "video":
        from .people import PeopleFinder
        from .render import render
        model, tape, t0 = RivalModel.load(a.model), Tape.load(a.tape), clock(a.start)
        past = [x for x in load_folder(a.tapes) if x.order < tape.order]
        if t0 > 60:
            past.append(tape.cut(0, t0))                      # de la propia pelea, solo lo anterior a lo que se muestra
        past = [Moments(x, model.sport) for x in past]
        if not any(a.fighter in m.fighters for m in past):
            raise SystemExit("No hay nada de este peleador antes de ese momento. Lee una pelea anterior o empieza más tarde (--start)")
        m = Moments(tape, model.sport)
        model.learn_fighters(past)
        render(m, m.fighters.index(a.fighter), model, discover_patterns(past, a.fighter), a.video, a.out, t0,
               clock(a.end) if a.end else None, a.name or a.fighter.replace("_", " ").title(), PeopleFinder("heavy"))
        print(f"Vídeo en {a.out}")
    else:
        selftest(a.seed)


def selftest(seed):
    from .simulate import make_league
    print("72 peleas sintéticas filmadas desde ángulos variables. Los resultados miden el código, no a peleadores reales.")
    roster, league = make_league(seed=seed)
    ms, rd = [Moments(x[1]) for x in league], [x[0] for x in league]
    tr, va, te = ([m for m, q in zip(ms, rd) if f(q)] for f in (lambda q: q < 4, lambda q: q == 4, lambda q: q == 5))
    model = RivalModel().fit(tr, va)
    model.learn_fighters(tr + va)
    print(json.dumps(scorecard(model, te), indent=2, ensure_ascii=False))
    print_report(model, tr + va, roster[0]["id"])


if __name__ == "__main__":
    main()
