"""Peleas reales que cualquiera puede descargar gratis: dominio público de EE. UU., publicadas en DVIDS.

Son combates con reglas de MMA del campeonato del ejército. Derechos: dominio público, pero sin dar a entender
que el Departamento respalda el proyecto, y respetando la imagen de las personas (https://www.dvidshub.net/about/copyright).
"""
import re
import shutil
import urllib.request
from pathlib import Path

DVIDS = "https://www.dvidshub.net"
# (vídeo de DVIDS, fecha, minutos, combates en orden: categoría, rojo, azul). None = el catálogo no lo indica
CATALOG = {
    "army-2012-3": (150422, 20120728, 95.5, [("Peso pesado, 3.er puesto", "kincaid", "smith"), ("Gallo, final", "stebbins", "mejil"),
                                             ("Mosca, final", "haggerty", "mercado"), ("Ligero, final", "lees", "garrison"),
                                             ("Wélter, final", None, None)]),
    "army-2012-4": (150423, 20120728, 53.9, [("Medio, final", "fairbairn", "anderson"), ("Crucero, final", "richardson", "midgett"),
                                             ("Semipesado, final", "williams", "stelly"), ("Pesado, final", "reyes", "freeman")]),
    "army-2012-2": (150421, 20120728, None, []),
    "army-2011-1": (121182, 20110723, 9.5, []),
    "army-2011-31": (121246, 20110723, 10.4, []),
}


def parse_files(html):
    """Opciones de descarga de la página de DVIDS: [(ancho, alto, kbps, tamaño, ruta)]."""
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        link = re.search(r"""href=["']([^"']*/download/videofile/\d+)["']""", row)
        txt = re.sub(r"<[^>]+>", " ", row)
        dim, rate, size = re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", txt), re.search(r"(\d+)\s*kbps", txt), re.search(r"[\d.]+\s*[MG]B", txt)
        if link and dim and rate:
            out.append((int(dim[1]), int(dim[2]), int(rate[1]), size[0] if size else "?", link[1]))
    return out


def choose(files, max_kbps=3500):
    """La mayor resolución sin pasarse de peso: para leer la pose no hace falta el máster."""
    ok = [f for f in files if f[2] <= max_kbps] or files
    return max(ok, key=lambda f: (f[1], f[2]))


def _open(path):
    url = path if path.startswith("http") else DVIDS + path
    if not re.match(r"https://([\w-]+\.)*dvidshub\.net/", url):
        raise SystemExit(f"Dirección inesperada: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rivalcast"}), timeout=60)


def fetch(name, folder="videos"):
    vid, date, minutes, bouts = CATALOG[name]
    with _open(f"/download/popup/{vid}") as r:
        files = parse_files(r.read().decode("utf-8", "replace"))
    if not files:
        raise SystemExit(f"No encuentro la descarga. Hazla a mano desde {DVIDS}/video/{vid}")
    w, h, rate, size, path = choose(files)
    out = Path(folder) / f"{date}_{name}.mp4"
    out.parent.mkdir(exist_ok=True)
    print(f"Descargando {name}: {w}x{h}, unos {size}")
    part = out.with_suffix(".part")
    with _open(path) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.replace(out)
    print(f"Guardado en {out}")
    for k, (what, red, blue) in enumerate(bouts, 1):
        print(f"  {k}. {what}" + (f": {red} (rojo) contra {blue} (azul)" if red else ""))
    return out
