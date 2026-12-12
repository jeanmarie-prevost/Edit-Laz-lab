"""Traitements sans interface : lecture LAS/LAZ, coupes, détection de façades,
géométrie des façades (repère u/v) et entités vectorielles (GeoJSON).

Aucune dépendance graphique ici : ce module est entièrement testable sans écran.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Nuage de points
# ---------------------------------------------------------------------------


@dataclass
class PointCloud:
    """Nuage de points chargé en mémoire (coordonnées réelles en float64)."""

    xyz: np.ndarray                      # (N, 3)
    rgb: np.ndarray | None = None        # (N, 3) uint8, ou None
    intensity: np.ndarray | None = None  # (N,)
    classification: np.ndarray | None = None  # (N,)
    crs_wkt: str | None = None
    path: str | None = None

    def __len__(self) -> int:
        return len(self.xyz)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.xyz.min(axis=0), self.xyz.max(axis=0)


def load_point_cloud(path: str | Path, step: int = 1) -> PointCloud:
    """Lit un fichier LAS ou LAZ (laspy + lazrs).

    ``step`` > 1 garde un point sur ``step`` (sous-échantillonnage simple).
    """
    import laspy

    las = laspy.read(str(path))
    sl = slice(None, None, max(1, int(step)))
    xyz = np.column_stack(
        [np.asarray(las.x)[sl], np.asarray(las.y)[sl], np.asarray(las.z)[sl]]
    ).astype(np.float64)

    dims = set(las.point_format.dimension_names)
    rgb = None
    if {"red", "green", "blue"} <= dims:
        r, g, b = (np.asarray(las[c])[sl] for c in ("red", "green", "blue"))
        rgb = np.column_stack([r, g, b]).astype(np.float64)
        if rgb.size and rgb.max() > 255:  # LAS stocke souvent sur 16 bits
            rgb = rgb / 256.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if rgb.size and rgb.max() == 0:
            rgb = None
    intensity = np.asarray(las.intensity)[sl] if "intensity" in dims else None
    classification = (
        np.asarray(las.classification)[sl] if "classification" in dims else None
    )

    crs_wkt = None
    try:
        crs = las.header.parse_crs()
        if crs is not None:
            crs_wkt = crs.to_wkt()
    except Exception:  # pyproj absent ou VLR illisible
        crs_wkt = None

    return PointCloud(xyz, rgb, intensity, classification, crs_wkt, str(path))


# ---------------------------------------------------------------------------
# Coupes
# ---------------------------------------------------------------------------


def horizontal_slice(xyz: np.ndarray, z: float, thickness: float) -> np.ndarray:
    """Masque booléen des points dans la tranche ``|Z - z| <= thickness/2``."""
    return np.abs(xyz[:, 2] - z) <= thickness / 2.0


def vertical_slice(
    xyz: np.ndarray, axis: str, position: float, thickness: float
) -> np.ndarray:
    """Masque des points dans la tranche verticale ``X = position`` (axis='x')
    ou ``Y = position`` (axis='y'), d'épaisseur ``thickness``."""
    col = {"x": 0, "y": 1}[axis.lower()]
    return np.abs(xyz[:, col] - position) <= thickness / 2.0


def save_slice_laz(cloud: PointCloud, mask: np.ndarray, path: str | Path) -> None:
    """Écrit les points sélectionnés dans un nouveau fichier LAS/LAZ."""
    import laspy

    header = laspy.LasHeader(point_format=3 if cloud.rgb is not None else 1,
                             version="1.2")
    pts = cloud.xyz[mask]
    header.offsets = pts.min(axis=0) if len(pts) else np.zeros(3)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = pts[:, 0], pts[:, 1], pts[:, 2]
    if cloud.rgb is not None:
        c = cloud.rgb[mask].astype(np.uint16) * 256
        las.red, las.green, las.blue = c[:, 0], c[:, 1], c[:, 2]
    if cloud.classification is not None:
        las.classification = cloud.classification[mask]
    las.write(str(path))


# ---------------------------------------------------------------------------
# Façades
# ---------------------------------------------------------------------------


@dataclass
class Facade:
    """Plan vertical détecté. Repère local : u horizontal le long du mur
    (vers la droite pour un observateur face à la façade), v = Z absolu."""

    id: int
    normal: np.ndarray        # (3,) horizontal, unitaire, orienté vers l'extérieur
    origin: np.ndarray        # (3,) point du plan, z = 0
    u_dir: np.ndarray         # (3,) direction horizontale le long du mur
    u_min: float
    u_max: float
    z_min: float
    z_max: float
    indices: np.ndarray = field(repr=False)  # indices des points inliers

    @property
    def azimuth(self) -> float:
        """Azimut de la normale en degrés, 0 = Nord (+Y), 90 = Est (+X), ]-180, 180]."""
        a = math.degrees(math.atan2(self.normal[0], self.normal[1]))
        return 180.0 if a <= -180.0 else round(a, 6) + 0.0  # pas de « -0,0° »

    @property
    def n_points(self) -> int:
        return int(len(self.indices))

    @property
    def width(self) -> float:
        return self.u_max - self.u_min

    @property
    def height(self) -> float:
        return self.z_max - self.z_min

    def label(self) -> str:
        return (f"Façade {self.id} — az {round(self.azimuth, 1) + 0.0:6.1f}° — "
                f"{self.width:.1f} × {self.height:.1f} m — {self.n_points} pts")


def _fit_line_xy(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ajuste une droite (ACP) dans le plan XY. Renvoie (centre, normale 2D)."""
    c = pts[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(pts[:, :2] - c, full_matrices=False)
    direction = vt[0]
    return c, np.array([-direction[1], direction[0]])


def _largest_run(u: np.ndarray, bin_size: float = 0.5) -> np.ndarray:
    """Garde le segment continu le plus peuplé le long de u (évite qu'un plan
    agrège des points isolés alignés au sol ou sur un autre bâtiment)."""
    if len(u) == 0:
        return np.zeros(0, dtype=bool)
    lo = u.min()
    bins = np.floor((u - lo) / bin_size).astype(int)
    counts = np.bincount(bins)
    thresh = max(5.0, 0.1 * np.percentile(counts[counts > 0], 90))
    occ = counts >= thresh
    best, best_total, start = None, -1, None
    for i, o in enumerate(np.append(occ, False)):
        if o and start is None:
            start = i
        elif not o and start is not None:
            total = counts[start:i].sum()
            if total > best_total:
                best, best_total = (start, i - 1), total
            start = None
    if best is None:
        return np.zeros(len(u), dtype=bool)
    return (bins >= best[0]) & (bins <= best[1])


def _make_facade(fid: int, xyz: np.ndarray, idx: np.ndarray,
                 center: np.ndarray) -> Facade:
    pts = xyz[idx]
    c2, n2 = _fit_line_xy(pts)
    normal = np.array([n2[0], n2[1], 0.0])
    # Normale orientée vers l'extérieur (à l'opposé du centre du nuage).
    if np.dot(c2 - center[:2], n2) < 0:
        normal = -normal
    u_dir = np.array([-normal[1], normal[0], 0.0])
    origin = np.array([c2[0], c2[1], 0.0])
    u = (pts[:, :2] - c2) @ u_dir[:2]
    # Emprise robuste : on ignore 0,1 % des points extrêmes (bruit, sol).
    u_lo, u_hi = np.percentile(u, [0.1, 99.9])
    z_lo, z_hi = np.percentile(pts[:, 2], [0.1, 99.9])
    return Facade(fid, normal, origin, u_dir, float(u_lo), float(u_hi),
                  float(z_lo), float(z_hi), idx)


def detect_facades(
    xyz: np.ndarray,
    dist_thresh: float = 0.05,
    min_inliers: int = 500,
    max_facades: int = 20,
    iterations: int = 500,
    angle_tol_deg: float = 5.0,
    merge_dist: float = 0.10,
    sample_size: int = 30000,
    seed: int | None = 0,
) -> list[Facade]:
    """Détecte les plans verticaux par RANSAC itératif.

    À chaque itération, une droite est tirée dans le plan XY à partir de deux
    points ; le plan vertical correspondant est évalué sur un échantillon. Le
    meilleur plan est raffiné (ACP), limité à son segment continu le plus
    peuplé, puis ses points sont retirés et on recommence. Les plans parallèles
    (écart d'angle < ``angle_tol_deg``) et proches (< ``merge_dist`` m) sont
    fusionnés à la fin.
    """
    rng = np.random.default_rng(seed)
    xyz = np.asarray(xyz, dtype=np.float64)
    center = xyz.mean(axis=0)
    xy = xyz[:, :2] - center[:2]  # recentré : précision numérique
    remaining = np.arange(len(xyz))
    groups: list[np.ndarray] = []

    while len(groups) < max_facades and len(remaining) >= min_inliers:
        sub = remaining
        if len(sub) > sample_size:
            sub = rng.choice(remaining, sample_size, replace=False)
        sxy = xy[sub]
        best_n, best_d, best_count = None, 0.0, 0
        for _ in range(iterations):
            i, j = rng.integers(0, len(sub), 2)
            v = sxy[j] - sxy[i]
            norm = math.hypot(v[0], v[1])
            if norm < 0.3:
                continue
            n = np.array([-v[1], v[0]]) / norm
            d = -n @ sxy[i]
            count = int(np.count_nonzero(np.abs(sxy @ n + d) < dist_thresh))
            if count > best_count:
                best_n, best_d, best_count = n, d, count
        if best_n is None:
            break
        # Inliers sur tous les points restants, puis raffinement ACP.
        rxy = xy[remaining]
        inl = remaining[np.abs(rxy @ best_n + best_d) < dist_thresh]
        if len(inl) < min_inliers:
            break
        for _ in range(2):
            c, n = _fit_line_xy(xy[inl])
            inl = remaining[np.abs((rxy - c) @ n) < dist_thresh]
        u = (xy[inl] - c) @ np.array([-n[1], n[0]])
        keep = _largest_run(u)
        seg = inl[keep]
        if len(seg) < min_inliers:
            # Le meilleur plan est trop épars : on retire ses points pour ne
            # pas boucler indéfiniment dessus, sans créer de façade.
            remaining = np.setdiff1d(remaining, inl, assume_unique=True)
            continue
        groups.append(seg)
        remaining = np.setdiff1d(remaining, seg, assume_unique=True)

    # Fusion des plans parallèles proches.
    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            ca, na = _fit_line_xy(xyz[groups[a]])
            for b in range(a + 1, len(groups)):
                cb, nb = _fit_line_xy(xyz[groups[b]])
                cosang = abs(float(na @ nb))
                if cosang < math.cos(math.radians(angle_tol_deg)):
                    continue
                if abs(float((cb - ca) @ na)) > merge_dist:
                    continue
                groups[a] = np.concatenate([groups[a], groups[b]])
                del groups[b]
                merged = True
                break
            if merged:
                break

    facades = [_make_facade(k + 1, xyz, g, center) for k, g in enumerate(groups)]
    facades.sort(key=lambda f: -f.n_points)
    for k, f in enumerate(facades, 1):
        f.id = k
    return facades


def project_to_facade(xyz: np.ndarray, facade: Facade) -> np.ndarray:
    """Projette des points 3D dans le repère (u, v) de la façade."""
    u = (xyz[:, :2] - facade.origin[:2]) @ facade.u_dir[:2]
    return np.column_stack([u, xyz[:, 2]])


def uv_to_xyz(facade: Facade, uv: np.ndarray) -> np.ndarray:
    """Convertit des coordonnées (u, v) de façade en coordonnées 3D réelles."""
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    xyz = facade.origin[None, :] + uv[:, :1] * facade.u_dir[None, :]
    xyz[:, 2] = uv[:, 1]
    return xyz


def facade_rect_xyz(facade: Facade) -> np.ndarray:
    """Rectangle englobant de la façade (4 sommets 3D, sens trigonométrique vu
    de l'extérieur)."""
    uv = np.array([[facade.u_min, facade.z_min], [facade.u_max, facade.z_min],
                   [facade.u_max, facade.z_max], [facade.u_min, facade.z_max]])
    return uv_to_xyz(facade, uv)


# ---------------------------------------------------------------------------
# Entités vectorielles
# ---------------------------------------------------------------------------

LAYER_FACADES = "FACADES"
LAYER_LINES = "FACADE_LIGNES"
LAYER_POLYGONS = "FACADE_POLYGONES"


@dataclass
class Entity:
    """Polyligne 3D : ``kind`` vaut 'line', 'polygon' ou 'facade'."""

    kind: str
    points: np.ndarray             # (M, 3)
    layer: str = ""
    properties: dict = field(default_factory=dict)

    def __post_init__(self):
        self.points = np.atleast_2d(np.asarray(self.points, dtype=np.float64))
        if not self.layer:
            self.layer = {"line": LAYER_LINES, "polygon": LAYER_POLYGONS,
                          "facade": LAYER_FACADES}[self.kind]

    @property
    def closed(self) -> bool:
        return self.kind in ("polygon", "facade")


def facade_entities(facades: list[Facade]) -> list[Entity]:
    return [Entity("facade", facade_rect_xyz(f),
                   properties={"facade_id": f.id,
                               "azimuth": round(f.azimuth, 2),
                               "n_points": f.n_points})
            for f in facades]


def write_geojson(path: str | Path, entities: list[Entity],
                  crs_wkt: str | None = None) -> None:
    """Écrit les entités en GeoJSON 3D (LineString / Polygon fermés)."""
    feats = []
    for e in entities:
        coords = e.points.tolist()
        if e.closed:
            ring = coords + [coords[0]] if coords[0] != coords[-1] else coords
            geom = {"type": "Polygon", "coordinates": [ring]}
        else:
            geom = {"type": "LineString", "coordinates": coords}
        props = {"kind": e.kind, "layer": e.layer, **e.properties}
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    doc = {"type": "FeatureCollection", "features": feats}
    if crs_wkt:
        doc["crs_wkt"] = crs_wkt  # informatif (non standard RFC 7946)
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf-8")


def read_geojson(path: str | Path) -> list[Entity]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for f in doc.get("features", []):
        g, props = f["geometry"], dict(f.get("properties") or {})
        kind = props.pop("kind", None)
        layer = props.pop("layer", "")
        if g["type"] == "Polygon":
            pts = np.asarray(g["coordinates"][0], dtype=float)
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            kind = kind if kind in ("polygon", "facade") else "polygon"
        elif g["type"] == "LineString":
            pts = np.asarray(g["coordinates"], dtype=float)
            kind = "line"
        else:
            continue
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        out.append(Entity(kind, pts, layer, props))
    return out
