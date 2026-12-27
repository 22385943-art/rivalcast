"""Peleas reales que cualquiera puede ver gratis: dominio público de EE. UU., publicadas en DVIDS.

MMA del ejército, boxeo entre los cuatro cuerpos, con púgiles que se repiten de un año a otro, y taekwondo militar internacional. Se usa la versión web que
reproduce la propia ficha; la alta resolución pide cuenta y no se toca. Derechos: dominio público, sin dar a entender que
el Departamento respalda el proyecto y respetando la imagen de las personas (https://www.dvidshub.net/about/copyright).
"""
import re
import shutil
import urllib.request
from pathlib import Path

DVIDS = "https://www.dvidshub.net"
FILES = "https://d34w7g4gy10iej.cloudfront.net"      # donde DVIDS guarda los vídeos que reproduce su web
# nombre: (vídeo, fecha, disciplina, minutos, combates en orden: categoría, uno, otro). None = la ficha no lo dice
CATALOG = {
    "mma-2024-1": (919126, 20240413, "mma", 118, [("Final", a, b) for a, b in (
        ("somera", "neves"), ("de-asia", "radman"), ("rosario", "alvarez"), ("trowers", "storr"), ("elston", "durkin"), ("parker", "zalcik"),
        ("pierson", "lewis"), ("siweck", "brown"))]),
    "boxeo-2010-165": (154162, 20100812, "boxing", 26, [("165 libras", "russell", "fischer"), ("165 libras", None, "johnson")]),
    "boxeo-2011-114": (154063, 20110430, "boxing", 51, [("114 libras", "franklin", "diaz"), ("123 libras", "jean-baptiste", "lopez")]),
    "boxeo-2011-132": (154060, 20110430, "boxing", 48, [("132 libras", "roque", "williams-k"), ("132 libras", "roque", "ramirez")]),
    "boxeo-2011-141": (152193, 20110507, "boxing", 49, [("141 libras", "lara", "herring"), ("154 libras", "logan", "whitaker")]),
    "boxeo-2011-201": (152127, 20110603, "boxing", 55, [("201 libras", "blackwell", "watford"), ("201 libras", "brinson", "sedgeman")]),
    "boxeo-2012-141": (151565, 20120309, "boxing", 56, [("141 libras", "hassan", "philpot"), ("141 libras", "herring", "ramos"), ("141 libras, final", "hassan", "herring")]),
    "boxeo-2012-165": (151538, 20120323, "boxing", 53, [("165 libras", "magallanes", "logan"), ("165 libras", "silva", "moore"), ("165 libras, final", "magallanes", "moore")]),
    "boxeo-2012-132": (151471, 20120430, "boxing", 55, [("132 libras", "ramirez", "southichack"), ("132 libras", "davies", "roque"), ("132 libras, final", "ramirez", "roque")]),
    "taekwondo-2015-1": (414842, 20150708, "taekwondo", 15, [("Nacional de EE. UU., cámara fija; Lamonte de azul", "lamonte", None)]),
    "taekwondo-2015-2": (414852, 20150708, "taekwondo", 5, [("Nacional de EE. UU., cámara fija; Lee de rojo", None, "lee")]),
    "taekwondo-2019": (720141, 20191025, "taekwondo", 10, [("Primera ronda, de 6:48 a 7:40", "buset", "achitkhuu")]),      # resumen con planos sueltos
}


def web_video(html):
    """Dirección del vídeo que reproduce la ficha, o None."""
    m = re.search(rf"""<source\s+src=["']({re.escape(FILES)}/[\w./-]+\.mp4)["']""", html)
    return m and m[1]


def _open(url):
    if not url.startswith((DVIDS + "/", FILES + "/")):
        raise SystemExit(f"Dirección inesperada: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rivalcast"}), timeout=60)


def fetch(name, folder="videos"):
    vid, date, _, _, bouts = CATALOG[name]
    page = f"{DVIDS}/video/{vid}"
    with _open(page) as r:
        url = web_video(r.read().decode("utf-8", "replace"))
    if not url:
        raise SystemExit(f"La ficha no enseña ningún vídeo: {page}")
    out = Path(folder) / f"{date}_{name}.mp4"
    out.parent.mkdir(exist_ok=True)
    part = out.with_suffix(".part")
    with _open(url) as r, open(part, "wb") as f:
        print(f"Descargando {name}, {int(r.headers.get('content-length') or 0) / 1e6:.0f} MB")
        shutil.copyfileobj(r, f, 1 << 20)
    part.replace(out)
    print(f"Guardado en {out}")
    for k, (what, one, other) in enumerate(bouts, 1):
        print(f"  {k}. {what}" + (f": {one or '?'} contra {other or '?'}" if one or other else ""))
    return out
