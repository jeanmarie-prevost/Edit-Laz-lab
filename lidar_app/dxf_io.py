"""Écriture / relecture DXF (R2010) des entités vectorielles en polylignes 3D."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .core import LAYER_FACADES, LAYER_LINES, LAYER_POLYGONS, Entity

# Couleurs AutoCAD (ACI) des couches.
LAYERS = {
    LAYER_FACADES: 3,    # vert
    LAYER_LINES: 1,      # rouge
    LAYER_POLYGONS: 5,   # bleu
}
_KIND_BY_LAYER = {LAYER_FACADES: "facade", LAYER_LINES: "line",
                  LAYER_POLYGONS: "polygon"}


def dxf_ucs_name(name: str) -> str:
    """Nom de SCU valide pour la table DXF (caractères sûrs uniquement)."""
    safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")
    return f"LIDAR_{safe or 'SCU'}"[:255]


def write_dxf(path: str | Path, entities: list[Entity], ucs=None) -> None:
    """Écrit les entités en DXF R2010 : POLYLINE 3D (sommets VERTEX en X/Y/Z
    réels), fermées pour les polygones et les façades.

    Si ``ucs`` (``ucs.UCS``) est donné et n'est pas le SCG, il est enregistré
    comme SCU nommé dans la table du DXF : on peut le rappeler dans AutoCAD
    (commande SCU, option Nommé ; ou GESTSCU). Les coordonnées restent en SCG.
    """
    import ezdxf

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.M
    for name, color in LAYERS.items():
        doc.layers.add(name, color=color)
    if ucs is not None and not ucs.is_world:
        doc.ucs.add(dxf_ucs_name(ucs.name), dxfattribs={
            "origin": tuple(map(float, ucs.origin)),
            "xaxis": tuple(map(float, ucs.x)),
            "yaxis": tuple(map(float, ucs.y))})
    msp = doc.modelspace()
    for e in entities:
        if e.layer not in doc.layers:
            from .slice3d import LAYER_PRESETS
            doc.layers.add(e.layer, color=LAYER_PRESETS.get(e.layer, 7))
        pts = [tuple(map(float, p)) for p in e.points]
        msp.add_polyline3d(pts, close=e.closed, dxfattribs={"layer": e.layer})
    doc.saveas(str(path))


def read_entities(path: str | Path) -> list[Entity]:
    """Relit les polylignes (3D ou 2D/LWPOLYLINE) et lignes d'un DXF."""
    import ezdxf

    doc = ezdxf.readfile(str(path))
    out: list[Entity] = []
    for ent in doc.modelspace():
        t = ent.dxftype()
        layer = ent.dxf.layer
        if t == "POLYLINE":
            pts = np.array([tuple(v.dxf.location) for v in ent.vertices], float)
            closed = ent.is_closed
        elif t == "LWPOLYLINE":
            elev = ent.dxf.elevation if ent.dxf.hasattr("elevation") else 0.0
            pts = np.array([(x, y, elev) for x, y, *_ in ent.get_points()], float)
            closed = ent.closed
        elif t == "LINE":
            pts = np.array([tuple(ent.dxf.start), tuple(ent.dxf.end)], float)
            closed = False
        else:
            continue
        if len(pts) == 0:
            continue
        kind = _KIND_BY_LAYER.get(layer)
        if kind is None or (kind == "line") == closed:
            kind = "polygon" if closed else "line"
        out.append(Entity(kind, pts, layer))
    return out


def audit_dxf(path: str | Path) -> int:
    """Renvoie le nombre d'erreurs détectées par l'audit ezdxf."""
    import ezdxf

    doc = ezdxf.readfile(str(path))
    return len(doc.audit().errors)
