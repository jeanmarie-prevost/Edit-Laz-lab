"""Tranche 3D d'une façade et digitalisation directement dans le nuage.

Une *tranche* garde les points du nuage complet situés entre ``back`` m
derrière et ``front`` m devant le plan d'une façade détectée, dans son
emprise. Elle est affichée dans la vue 3D, colorée par profondeur comme les
orthoimages PNG/TIFF (mur bleu, retraits vers le rouge avec la palette
arc-en-ciel), et on y dessine des polylignes 3D accrochées aux points.

Repère de façade : ``u`` horizontal le long du mur, ``z`` altitude,
``d`` profondeur (distance signée au plan, + vers l'extérieur).

Ce module ne dépend que de numpy : il est testable sans interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import Entity, Facade

# Calques proposés pour identifier les éléments de façade (couleurs AutoCAD).
LAYER_PRESETS = {
    "FACADE_LIGNES": 1,     # rouge
    "FACADE_POLYGONES": 5,  # bleu
    "FENETRES": 4,          # cyan
    "PORTES": 6,            # magenta
    "BALCONS": 30,          # orange
    "CORNICHES": 2,         # jaune
    "MODENATURE": 8,        # gris
    "DESCENTES_EP": 140,    # bleu clair
    "DIVERS": 7,            # blanc / noir
}

DEPTH_RULES = [("Point accroché (3D réel)", "point"),
               ("Même profondeur que le 1er sommet", "first"),
               ("Profondeur fixe", "fixed")]
SNAP_RULES = [("Point visible (le plus proche de la caméra)", "front"),
              ("Point le plus proche du curseur", "nearest")]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


@dataclass
class FacadeFrame:
    """Repère (u, z, d) d'une façade : conversions SCG <-> façade."""

    origin: np.ndarray   # point du plan (x, y), z ignoré
    u_dir: np.ndarray    # horizontal le long du mur
    normal: np.ndarray   # horizontal, vers l'extérieur
    facade_id: int = 0

    @classmethod
    def from_facade(cls, facade: Facade) -> "FacadeFrame":
        u = _unit(np.asarray(facade.u_dir, dtype=np.float64) * [1, 1, 0])
        n = _unit(np.asarray(facade.normal, dtype=np.float64) * [1, 1, 0])
        o = np.array([facade.origin[0], facade.origin[1], 0.0])
        return cls(o, u, n, int(facade.id))

    def to_uzd(self, xyz) -> np.ndarray:
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        d2 = xyz[:, :2] - self.origin[:2]
        return np.column_stack([d2 @ self.u_dir[:2], xyz[:, 2],
                                d2 @ self.normal[:2]])

    def to_xyz(self, uzd) -> np.ndarray:
        uzd = np.atleast_2d(np.asarray(uzd, dtype=np.float64))
        xy = (self.origin[None, :2] + uzd[:, :1] * self.u_dir[None, :2]
              + uzd[:, 2:3] * self.normal[None, :2])
        return np.column_stack([xy, uzd[:, 1]])


@dataclass
class FacadeSlice:
    """Points du nuage dans la bande de profondeur d'une façade."""

    facade: Facade
    front: float
    back: float
    indices: np.ndarray = field(repr=False)   # indices dans le nuage complet
    depth: np.ndarray = field(repr=False)     # profondeur de chaque point (m)
    dmin: float = -0.3                        # échelle de couleurs
    dmax: float = 0.02

    @classmethod
    def build(cls, xyz: np.ndarray, facade: Facade, front: float = 0.3,
              back: float = 0.5, margin: float = 0.5) -> "FacadeSlice":
        from .digitize import default_depth_range
        from .relief import facade_band_indices, facade_depth

        idx = facade_band_indices(xyz, facade, front, back, margin)
        depth = facade_depth(xyz[idx], facade).astype(np.float32)
        dmin, dmax = default_depth_range(depth)
        return cls(facade, float(front), float(back), idx, depth, dmin, dmax)

    def __len__(self) -> int:
        return int(len(self.indices))

    @property
    def frame(self) -> FacadeFrame:
        return FacadeFrame.from_facade(self.facade)

    def label(self) -> str:
        return (f"tranche façade {self.facade.id} "
                f"(−{self.back:.2f} / +{self.front:.2f} m)")


def pick_on_ray(pts: np.ndarray, origin, direction, radius_px: float = 6.0,
                px_size: float = 0.0, px_per_t: float = 0.0,
                prefer: str = "front", chunk: int = 1_000_000):
    """Point de ``pts`` (N×3) visé par un rayon de vue (clic dans la vue 3D).

    Un point est candidat si sa distance au rayon est inférieure à
    ``radius_px`` pixels écran ; la taille d'un pixel à la distance ``t`` le
    long du rayon vaut ``px_size + px_per_t * t`` (projection parallèle :
    ``px_per_t = 0`` ; perspective : ``px_size = 0``).

    ``prefer`` : ``'front'`` garde le candidat le plus proche de la caméra
    (la surface vue), ``'nearest'`` le plus proche du rayon.
    Renvoie l'indice du point, ou None si aucun point n'est assez proche.
    Travaille par blocs pour borner la mémoire sur les gros nuages.
    """
    o = np.asarray(origin, dtype=np.float64)
    d = _unit(direction)
    best, best_key = None, np.inf
    for s in range(0, len(pts), chunk):
        rel = np.asarray(pts[s:s + chunk], dtype=np.float64) - o
        t = rel @ d
        perp2 = np.einsum("ij,ij->i", rel, rel) - t * t
        tol = radius_px * (px_size + px_per_t * np.maximum(t, 0.0))
        ok = (t > 0) & (perp2 <= tol * tol)
        if not ok.any():
            continue
        cand = np.flatnonzero(ok)
        if prefer == "front":
            # Le plus proche de la caméra, à une demi-tolérance près : parmi
            # les points à égalité de profondeur, le plus proche du rayon.
            key = t[cand] + 0.5 * np.sqrt(np.maximum(perp2[cand], 0))
        else:
            key = perp2[cand]
        k = int(np.argmin(key))
        if key[k] < best_key:
            best_key, best = float(key[k]), int(cand[k] + s)
    return best


class SliceDigitizer:
    """Saisie de polylignes 3D dans une tranche de façade (sans interface).

    Les sommets sont des points 3D réels (SCG). Contraintes appliquées à
    chaque sommet ajouté :

    - ``depth_rule`` : ``'point'`` garde la profondeur du point accroché,
      ``'first'`` la profondeur du premier sommet de l'entité (contour plan,
      par ex. un tableau de fenêtre), ``'fixed'`` la profondeur
      ``fixed_depth`` ;
    - ``ortho`` : segment horizontal ou vertical dans le plan de la façade.
    """

    def __init__(self, facade: Facade, layer: str = "FACADE_POLYGONES"):
        self.facade = facade
        self.frame = FacadeFrame.from_facade(facade)
        self.mode = "polygon"   # ou 'line'
        self.layer = layer
        self.depth_rule = "point"
        self.fixed_depth = 0.0
        self.ortho = False
        self.current: list[np.ndarray] = []
        self.done: list[Entity] = []

    def set_mode(self, mode: str) -> None:
        if mode not in ("line", "polygon"):
            raise ValueError(mode)
        self.mode = mode

    def constrain(self, xyz) -> np.ndarray:
        """Point 3D effectivement saisi pour le point accroché ``xyz``."""
        u, z, d = self.frame.to_uzd(xyz)[0]
        if self.depth_rule == "fixed":
            d = self.fixed_depth
        elif self.depth_rule == "first" and self.current:
            d = self.frame.to_uzd(self.current[0])[0, 2]
        if self.ortho and self.current:
            pu, pz, _ = self.frame.to_uzd(self.current[-1])[0]
            if abs(u - pu) >= abs(z - pz):
                z = pz
            else:
                u = pu
        return self.frame.to_xyz([u, z, d])[0]

    def add_point(self, xyz) -> np.ndarray:
        p = self.constrain(xyz)
        self.current.append(p)
        return p

    def vertices(self) -> np.ndarray:
        """Sommets accrochables : ceux des entités terminées et en cours."""
        pts = [e.points for e in self.done]
        if self.current:
            pts.append(np.array(self.current))
        return np.vstack(pts) if pts else np.zeros((0, 3))

    def undo(self) -> None:
        if self.current:
            self.current.pop()
        elif self.done:
            e = self.done.pop()
            self.current = list(e.points)
            self.mode = "polygon" if e.closed else "line"
            self.layer = e.layer

    def cancel(self) -> None:
        self.current = []

    def finish(self) -> Entity | None:
        """Termine l'entité en cours (moins de 2 sommets pour une ligne, 3
        pour un polygone : ignorée). Un polygone dont le dernier sommet
        reprend le premier est fermé sans doublon."""
        pts = list(self.current)
        if self.mode == "polygon" and len(pts) > 3 and \
                np.allclose(pts[0], pts[-1], atol=1e-6):
            pts.pop()
        need = 2 if self.mode == "line" else 3
        if len(pts) < need:
            return None
        xyz = np.array(pts)
        w = self.frame.to_uzd(xyz)[:, 2]
        props = {"facade_id": self.frame.facade_id, "source": "tranche 3D"}
        if np.allclose(w, w[0], atol=5e-4):
            props["profondeur"] = round(float(w[0]), 3)
        else:
            props["profondeur_min"] = round(float(w.min()), 3)
            props["profondeur_max"] = round(float(w.max()), 3)
        e = Entity(self.mode, xyz, self.layer, props)
        self.done.append(e)
        self.current = []
        return e

    def describe(self, xyz) -> str:
        """Texte de barre d'état pour un sommet."""
        x, y, z = np.asarray(xyz, dtype=np.float64).reshape(3)
        u, _, d = self.frame.to_uzd(xyz)[0]
        return (f"X {x:.3f}  Y {y:.3f}  Z {z:.3f}  —  u {u:.3f} m, "
                f"profondeur {d * 100:+.1f} cm")
