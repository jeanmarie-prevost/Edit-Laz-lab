"""Système de coordonnées utilisateur (SCU) et plans de digitalisation.

Un SCU est un repère orthonormé direct (origine + axes X, Y, Z exprimés dans
le système général, SCG). Il sert aux coupes (tranches parallèles aux plans
du SCU), au cube de navigation (vues relatives au SCU) et à la
digitalisation (plan de travail).

Ce module ne dépend que de numpy : il est testable sans interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("vecteur nul")
    return v / n


@dataclass
class UCS:
    """Repère utilisateur. ``axes`` est une matrice 3×3 dont les lignes sont
    les axes X, Y, Z du SCU exprimés dans le SCG."""

    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    name: str = "SCG"

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.axes = np.asarray(self.axes, dtype=np.float64).reshape(3, 3)

    # -- constructeurs -------------------------------------------------------
    @classmethod
    def world(cls) -> "UCS":
        return cls()

    @classmethod
    def from_axes(cls, origin, x_dir, xy_dir, name: str = "SCU") -> "UCS":
        """Repère d'origine ``origin``, d'axe X selon ``x_dir``, le vecteur
        ``xy_dir`` indiquant le côté Y positif du plan XY."""
        x = _unit(x_dir)
        z = np.cross(x, np.asarray(xy_dir, dtype=np.float64))
        if np.linalg.norm(z) < 1e-9:
            raise ValueError("les directions X et Y sont alignées")
        z = _unit(z)
        y = np.cross(z, x)
        return cls(origin, np.vstack([x, y, z]), name)

    @classmethod
    def from_3_points(cls, p0, p1, p2, name: str = "SCU 3 points") -> "UCS":
        """Comme la commande SCU 3 points d'AutoCAD : origine ``p0``, ``p1``
        sur l'axe X positif, ``p2`` dans le plan XY côté Y positif."""
        p0 = np.asarray(p0, dtype=np.float64)
        return cls.from_axes(p0, np.asarray(p1) - p0, np.asarray(p2) - p0, name)

    @classmethod
    def from_rotation(cls, origin, angle_deg: float = 0.0,
                      name: str | None = None) -> "UCS":
        """SCU horizontal tourné de ``angle_deg`` autour de Z (sens
        trigonométrique, 0 = axe X vers l'Est)."""
        a = math.radians(angle_deg)
        x = np.array([math.cos(a), math.sin(a), 0.0])
        y = np.array([-math.sin(a), math.cos(a), 0.0])
        return cls(origin, np.vstack([x, y, [0.0, 0.0, 1.0]]),
                   name or f"SCU {angle_deg:g}°")

    @classmethod
    def from_facade(cls, facade, vertical: bool = False) -> "UCS":
        """SCU aligné sur une façade détectée.

        - ``vertical=False`` : plan XY horizontal, X le long du mur (u),
          Y vers l'intérieur, origine au pied du coin gauche ; vu de dessus, la
          façade est en bas de l'écran, la vue « Avant » la regarde de face,
          et les coupes X/Y deviennent perpendiculaires et parallèles au mur.
        - ``vertical=True`` : plan XY = plan de la façade (X le long du mur,
          Y vers le haut, Z vers l'extérieur), comme un SCU « Objet » posé
          sur le mur.
        """
        u = _unit(np.asarray(facade.u_dir, dtype=np.float64) * [1, 1, 0])
        o = np.array([*(np.asarray(facade.origin[:2]) +
                        u[:2] * facade.u_min), facade.z_min])
        n = _unit(np.asarray(facade.normal, dtype=np.float64) * [1, 1, 0])
        if vertical:
            return cls.from_axes(o, u, [0, 0, 1], f"Façade {facade.id} (verticale)")
        ucs = cls.from_axes(o, u, n, f"Façade {facade.id}")
        if ucs.axes[2, 2] < 0:  # garder Z vers le haut
            ucs = cls.from_axes(o, u, -n, f"Façade {facade.id}")
        return ucs

    # -- propriétés -----------------------------------------------------------
    @property
    def x(self) -> np.ndarray:
        return self.axes[0]

    @property
    def y(self) -> np.ndarray:
        return self.axes[1]

    @property
    def z(self) -> np.ndarray:
        return self.axes[2]

    @property
    def is_world(self) -> bool:
        return (np.allclose(self.axes, np.eye(3), atol=1e-12)
                and np.allclose(self.origin, 0.0, atol=1e-9))

    def matrix(self) -> np.ndarray:
        """Matrice homogène 4×4 SCU → SCG (colonnes = axes, puis origine)."""
        m = np.eye(4)
        m[:3, :3] = self.axes.T
        m[:3, 3] = self.origin
        return m

    def describe(self) -> str:
        o = self.origin
        az = math.degrees(math.atan2(self.x[1], self.x[0]))
        txt = f"{self.name} — origine ({o[0]:.2f} ; {o[1]:.2f} ; {o[2]:.2f})"
        if abs(self.z[2]) > 0.999999:
            txt += f", rotation {az:.2f}°"
        return txt

    # -- conversions ---------------------------------------------------------
    def to_local(self, xyz: np.ndarray) -> np.ndarray:
        """SCG → SCU (points N×3)."""
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        return (xyz - self.origin) @ self.axes.T

    def to_world(self, local: np.ndarray) -> np.ndarray:
        """SCU → SCG (points N×3)."""
        local = np.atleast_2d(np.asarray(local, dtype=np.float64))
        return local @ self.axes + self.origin

    def local_coord(self, xyz: np.ndarray, axis: str) -> np.ndarray:
        """Une seule coordonnée locale (``'x'``, ``'y'`` ou ``'z'``), sans
        calculer les deux autres : économise la mémoire sur les gros nuages."""
        k = "xyz".index(axis)
        if self.is_world:
            return xyz[:, k]
        d = self.axes[k]
        return (xyz @ d) - float(self.origin @ d)

    def dir_to_world(self, v) -> np.ndarray:
        return np.asarray(v, dtype=np.float64) @ self.axes


def ucs_slice(xyz: np.ndarray, ucs: UCS, axis: str, position: float,
              thickness: float) -> np.ndarray:
    """Masque des points dont la coordonnée SCU ``axis`` est à moins de
    ``thickness/2`` de ``position`` (tranche parallèle à un plan du SCU)."""
    return np.abs(ucs.local_coord(xyz, axis) - position) <= thickness / 2.0


@dataclass
class WorkPlane:
    """Plan de digitalisation : origine + deux directions orthonormées
    (``e1`` vers la droite, ``e2`` vers le haut de l'écran 2D)."""

    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    title: str = "Plan"
    labels: tuple[str, str] = ("u (m)", "v (m)")
    properties: dict = field(default_factory=dict)

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.e1 = np.asarray(self.e1, dtype=np.float64).reshape(3)
        self.e2 = np.asarray(self.e2, dtype=np.float64).reshape(3)

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.e1, self.e2)

    def project(self, xyz: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(xyz, dtype=np.float64)) - self.origin
        return np.column_stack([d @ self.e1, d @ self.e2])

    def to_xyz(self, uv: np.ndarray) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        return (self.origin[None, :] + uv[:, :1] * self.e1[None, :]
                + uv[:, 1:2] * self.e2[None, :])

    @classmethod
    def from_facade(cls, facade) -> "WorkPlane":
        """Plan d'élévation d'une façade : u le long du mur, v = Z absolu
        (identique à ``project_to_facade`` / ``uv_to_xyz``)."""
        o = np.array([facade.origin[0], facade.origin[1], 0.0])
        u = np.array([facade.u_dir[0], facade.u_dir[1], 0.0])
        return cls(o, u, [0, 0, 1], f"Façade {facade.id}",
                   ("u (m, le long de la façade)", "Z (m)"),
                   {"facade_id": facade.id})

    @classmethod
    def from_ucs_cut(cls, ucs: UCS, mode: str, position: float = 0.0) -> "WorkPlane":
        """Plan de la coupe courante dans le SCU.

        - ``'z'`` (ou ``'full'``) : vue en plan, coordonnées (X, Y) du SCU,
          plan Z_SCU = position (0 pour le nuage complet) ;
        - ``'y'`` : élévation vue de l'avant (−Y), coordonnées (X, Z) ;
        - ``'x'`` : élévation vue de la droite (+X), coordonnées (Y, Z).
        """
        if mode in ("z", "full"):
            pos = position if mode == "z" else 0.0
            local = ([0, 0, pos], [1, 0, 0], [0, 1, 0])
            labels = ("X SCU (m)", "Y SCU (m)")
            title = f"Plan Z = {pos:.2f} m"
        elif mode == "y":
            local = ([0, position, 0], [1, 0, 0], [0, 0, 1])
            labels = ("X SCU (m)", "Z SCU (m)")
            title = f"Coupe Y = {position:.2f} m"
        elif mode == "x":
            local = ([position, 0, 0], [0, 1, 0], [0, 0, 1])
            labels = ("Y SCU (m)", "Z SCU (m)")
            title = f"Coupe X = {position:.2f} m"
        else:
            raise ValueError(mode)
        o = ucs.to_world(local[0])[0]
        return cls(o, ucs.dir_to_world(local[1]), ucs.dir_to_world(local[2]),
                   f"{title} — {ucs.name}", labels,
                   {"scu": ucs.name, "coupe": mode})
