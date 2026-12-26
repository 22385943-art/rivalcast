"""Formato común de datos y catálogo de técnicas."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Puntos del cuerpo (orden COCO)
NOSE, LSH, RSH, LEL, REL, LWR, RWR = 0, 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKN, RKN, LAN, RAN = 11, 12, 13, 14, 15, 16

# Familias: lo que predice el modelo principal
ACTIONS = ["jab", "straight", "hook", "overhand", "uppercut", "kick", "knee", "takedown"]
ACTIONS_ES = ["Jab", "Directo", "Gancho", "Overhand", "Uppercut", "Patada", "Rodilla", "Derribo"]
A = {n: i for i, n in enumerate(ACTIONS)}

# Variantes: (clave, nombre, miembro que la ejecuta). Miembro: lead/rear + hand/leg, o body
_side = (("lead", "delantera"), ("rear", "trasera"))
VARIANTS = [
    [("head", "Jab a la cabeza", "lead_hand"), ("body", "Jab al cuerpo", "lead_hand")],
    [("head", "Directo a la cabeza", "rear_hand"), ("body", "Directo al cuerpo", "rear_hand")],
    [(f"{s}_{t}", f"Gancho {'de delantera' if s == 'lead' else 'de trasera'} {'a la cabeza' if t == 'head' else 'al cuerpo'}", f"{s}_hand")
     for s, _ in _side for t in ("head", "body")],
    [("head", "Overhand", "rear_hand")],
    [("lead", "Uppercut de delantera", "lead_hand"), ("rear", "Uppercut de trasera", "rear_hand")],
    [(f"{s}_{k}", f"{n} {es}", f"{s}_leg") for s, es in _side
     for k, n in (("calf", "Calf kick"), ("low", "Low kick"), ("body", "Patada al cuerpo"), ("head", "Patada a la cabeza"), ("front", "Frontal"))]
    + [("spin", "Patada giratoria", "rear_leg")],
    [("lead", "Rodilla delantera", "lead_leg"), ("rear", "Rodilla trasera", "rear_leg")],
    [("legs", "Entrada a las piernas", "body")],
]
V = [{k: j for j, (k, _, _) in enumerate(vs)} for vs in VARIANTS]


@dataclass
class Sport:
    """Todo lo que el motor necesita saber de un deporte. El modelo, los gráficos y el informe no conocen ninguno."""
    name: str
    families: list            # nombres de las familias de acciones
    variants: list            # por familia: [(clave, nombre, miembro)]
    detect: object            # función(Moments, i) -> [(inicio, pico, familia, variante)]

    @property
    def n(self):
        return len(self.families)


# Qué se permite en cada disciplina de contacto. El catálogo y el modelo son los mismos para todas
HANDS = ["jab", "straight", "hook", "overhand", "uppercut"]
RULES = {"mma": ACTIONS, "boxing": HANDS, "kickboxing": HANDS + ["kick", "knee"], "muaythai": HANDS + ["kick", "knee"],
         "taekwondo": ["straight", "kick"]}


@dataclass
class Tape:
    px: np.ndarray            # (T, 2, 17, 3): x, y en píxeles y confianza
    m: np.ndarray             # (T, 2, 17, 3): metros desde la cadera; x derecha, y abajo, z hacia el fondo
    fps: float
    fighters: tuple
    discipline: str = "mma"   # clave de RULES, o cualquier otro nombre si se usa el modo automático
    order: int = 0            # fecha, p. ej. 20260124: se aprende del pasado y se examina con el futuro
    source: str = "video"     # "video" o "simulation"
    cuts: tuple = ()          # fotogramas donde cambia el plano
    frames: np.ndarray = None # a qué fotograma del vídeo original corresponde cada uno

    def __post_init__(self):
        if self.frames is None:
            self.frames = np.arange(len(self.px))

    def save(self, path):
        np.savez_compressed(path, px=self.px.astype(np.float32), m=self.m.astype(np.float32), fps=self.fps,
                            fighters=np.array(self.fighters), order=self.order, source=self.source, discipline=self.discipline, cuts=np.array(self.cuts, int),
                            frames=self.frames)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Tape(z["px"], z["m"], float(z["fps"]), tuple(str(f) for f in z["fighters"]), str(z["discipline"]), int(z["order"]),
                    str(z["source"]), tuple(int(c) for c in z["cuts"]), z["frames"])

    def cut(self, a, b):
        """Trozo entre los segundos a y b."""
        i, j = int(a * self.fps), int(b * self.fps)
        return Tape(self.px[i:j], self.m[i:j], self.fps, self.fighters, self.discipline, self.order, self.source,
                    tuple(c - i for c in self.cuts if i <= c < j), self.frames[i:j])


def load_folder(folder):
    return sorted((Tape.load(p) for p in Path(folder).glob("*.npz")), key=lambda t: t.order)
