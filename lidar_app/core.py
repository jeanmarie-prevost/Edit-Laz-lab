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
    total_points: int = 0   # nombre de points dans le fichier
    step: int = 1           # 1 point gardé sur ``step``

    def __len__(self) -> int:
        return len(self.xyz)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.xyz.min(axis=0), self.xyz.max(axis=0)


def point_count(path: str | Path) -> int:
    """Nombre de points annoncé dans l'en-tête, sans lire les points."""
    import laspy

    with laspy.open(str(path)) as f:
        return int(f.header.point_count)


def auto_step(n_points: int, max_points: int | None) -> int:
    """Pas de sous-échantillonnage minimal pour ne pas dépasser ``max_points``."""
    if not max_points or n_points <= max_points:
        return 1
    return int(math.ceil(n_points / max_points))


def load_point_cloud(path: str | Path, step: int = 1,
                     max_points: int | None = None,
                     chunk_size: int = 2_000_000,
                     progress=None) -> PointCloud:
    """Lit un fichier LAS ou LAZ (laspy + lazrs) par blocs.

    - ``step`` > 1 garde un point sur ``step`` ;
    - ``max_points`` augmente au besoin ``step`` pour ne pas charger plus de
      points (protège la mémoire sur les très gros fichiers) ;
    - ``progress(fraction)`` est appelé après chaque bloc (de 0 à 1).

    La lecture par blocs évite de garder en mémoire le fichier brut complet :
    seuls les tableaux finaux (X/Y/Z, couleurs, classes) sont alloués.
    """
    import laspy

    with laspy.open(str(path)) as reader:
        header = reader.header
        total = int(header.point_count)
        step = max(1, int(step), auto_step(total, max_points))
        n_out = len(range(0, total, step))
        dims = set(header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= dims

        xyz = np.empty((n_out, 3), dtype=np.float64)
        rgb = np.empty((n_out, 3), dtype=np.uint16) if has_rgb else None
        intensity = (np.empty(n_out, dtype=np.uint16)
                     if "intensity" in dims else None)
        classification = (np.empty(n_out, dtype=np.uint8)
                          if "classification" in dims else None)

        read = out = 0
        for chunk in reader.chunk_iterator(chunk_size):
            n = len(chunk)
            first = (-read) % step  # premier point du bloc à garder
            sl = slice(first, None, step)
            k = len(range(first, n, step))
            o = slice(out, out + k)
            xyz[o, 0] = np.asarray(chunk.x)[sl]
            xyz[o, 1] = np.asarray(chunk.y)[sl]
            xyz[o, 2] = np.asarray(chunk.z)[sl]
            if rgb is not None:
                for i, c in enumerate(("red", "green", "blue")):
                    rgb[o, i] = np.asarray(chunk[c])[sl]
            if intensity is not None:
                intensity[o] = np.asarray(chunk.intensity)[sl]
            if classification is not None:
                classification[o] = np.asarray(chunk.classification)[sl]
            read += n
            out += k
            if progress is not None:
                progress(min(1.0, read / max(total, 1)))

        crs_wkt = None
        try:
            crs = header.parse_crs()
            if crs is not None:
                crs_wkt = crs.to_wkt()
        except Exception:  # pyproj absent ou VLR illisible
            crs_wkt = None

    # En-tête parfois faux : on tronque à ce qui a vraiment été lu.
    xyz = xyz[:out]
    if rgb is not None:
        rgb = rgb[:out]
        mx = int(rgb.max()) if out else 0
        if mx == 0:
            rgb = None
        else:
            if mx > 255:  # couleurs sur 16 bits
                rgb >>= 8
            rgb = rgb.astype(np.uint8)
    if intensity is not None:
        intensity = intensity[:out]
    if classification is not None:
        classification = classification[:out]

    cloud = PointCloud(xyz, rgb, intensity, classification, crs_wkt, str(path))
    cloud.total_points = total
    cloud.step = step
    return cloud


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


def _vertical_coverage(z: np.ndarray, bin_size: float = 0.5) -> float:
    """Part des tranches de hauteur (entre le bas et le haut du plan) qui
    contiennent des points : ~1 pour un mur, faible pour sol + toit."""
    if len(z) == 0:
        return 0.0
    lo, hi = np.percentile(z, [0.5, 99.5])
    if hi - lo < bin_size:
        return 0.0
    bins = np.floor((z[(z >= lo) & (z <= hi)] - lo) / bin_size).astype(int)
    counts = np.bincount(bins)
    occupied = counts >= max(2, 0.02 * len(z) / len(counts))
    return float(occupied.mean())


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


def _drop_detail_planes(xyz: np.ndarray, groups: list[np.ndarray],
                        angle_tol_deg: float, detail_dist: float,
                        detail_ratio: float) -> list[np.ndarray]:
    """Écarte les petits plans parallèles et proches d'une façade plus grande
    qui leur fait face (détails de cette façade, voir ``detect_facades``)."""
    if detail_dist <= 0 or len(groups) < 2:
        return groups
    groups = sorted(groups, key=len, reverse=True)
    fits = [_fit_line_xy(xyz[g]) for g in groups]
    cos_tol = math.cos(math.radians(angle_tol_deg))
    keep = []
    for b, gb in enumerate(groups):
        cb, nb = fits[b]
        detail = False
        for a in keep:
            ca, na = fits[a]
            if len(gb) >= detail_ratio * len(groups[a]):
                continue
            if abs(float(na @ nb)) < cos_tol:
                continue
            if abs(float((cb - ca) @ na)) > detail_dist:
                continue
            ua = np.array([-na[1], na[0]])
            ra = (xyz[groups[a], :2] - ca) @ ua
            rb = (xyz[gb, :2] - ca) @ ua
            lo, hi = np.percentile(ra, [1, 99])
            if np.mean((rb >= lo) & (rb <= hi)) >= 0.8:
                detail = True
                break
        if not detail:
            keep.append(b)
    return [groups[k] for k in keep]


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
    max_points: int | None = 1_000_000,
    min_vertical_coverage: float = 0.5,
    max_failures: int = 10,
    detail_dist: float = 0.6,
    detail_ratio: float = 0.25,
) -> list[Facade]:
    """Détecte les plans verticaux par RANSAC itératif.

    À chaque itération, une droite est tirée dans le plan XY à partir de deux
    points ; le plan vertical correspondant est évalué sur un échantillon. Le
    meilleur plan est raffiné (ACP), limité à son segment continu le plus
    peuplé, puis ses points sont retirés et on recommence. Les plans parallèles
    (écart d'angle < ``angle_tol_deg``) et proches (< ``merge_dist`` m) sont
    fusionnés à la fin.

    Gros nuages : la détection travaille sur un tirage aléatoire de
    ``max_points`` points au plus (``min_inliers`` se compte alors sur cet
    échantillon) ; les indices des façades renvoyées pointent toujours dans
    ``xyz``. Un plan n'est retenu que si ses points couvrent au moins
    ``min_vertical_coverage`` de sa hauteur (élimine les bandes de sol et de
    toit alignées par hasard dans les nuages denses). La recherche s'arrête
    après ``max_failures`` plans rejetés d'affilée.

    Plans de détail : un petit plan parallèle à une façade plus grande, à
    moins de ``detail_dist`` m derrière ou devant elle, en face d'elle et avec
    moins de ``detail_ratio`` fois ses points (vitrages en retrait, petits
    bois, garde-corps…) n'est pas une façade : il est écarté. Ces points
    restent visibles dans la bande de relief de la façade
    (``relief.facade_band_indices``). ``detail_dist=0`` désactive ce filtre.
    """
    rng = np.random.default_rng(seed)
    full = np.asarray(xyz)
    sample_idx = None
    if max_points and len(full) > max_points:
        sample_idx = np.sort(rng.choice(len(full), max_points, replace=False))
        xyz = full[sample_idx].astype(np.float64)
    else:
        xyz = full.astype(np.float64, copy=False)
    center = xyz.mean(axis=0)
    xy = xyz[:, :2] - center[:2]  # recentré : précision numérique
    remaining = np.arange(len(xyz))
    groups: list[np.ndarray] = []
    failures = 0

    while len(groups) < max_facades and len(remaining) >= min_inliers:
        sub = remaining
        if len(sub) > sample_size:
            sub = rng.choice(remaining, sample_size, replace=False)
        sxy = xy[sub]
        # Toutes les droites candidates évaluées d'un coup (vectorisé).
        i, j = rng.integers(0, len(sub), (2, iterations))
        v = sxy[j] - sxy[i]
        norm = np.hypot(v[:, 0], v[:, 1])
        ok = norm >= 0.3
        best_n = None
        if ok.any():
            nrm = np.column_stack([-v[ok, 1], v[ok, 0]]) / norm[ok, None]
            dd = -np.einsum("ij,ij->i", nrm, sxy[i[ok]])
            counts = np.zeros(len(nrm), dtype=np.int64)
            for b in range(0, len(nrm), 64):  # par lots : mémoire bornée
                dist = np.abs(sxy @ nrm[b:b + 64].T + dd[b:b + 64])
                counts[b:b + 64] = np.count_nonzero(dist < dist_thresh, axis=0)
            k = int(np.argmax(counts))
            best_n, best_d = nrm[k], dd[k]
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
        if len(seg) < min_inliers or (
                _vertical_coverage(xyz[seg, 2]) < min_vertical_coverage):
            # Le meilleur plan est trop épars : on retire ses points pour ne
            # pas boucler indéfiniment dessus, sans créer de façade.
            remaining = np.setdiff1d(remaining, inl, assume_unique=True)
            failures += 1
            if failures >= max_failures:
                break
            continue
        failures = 0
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

    groups = _drop_detail_planes(xyz, groups, angle_tol_deg, detail_dist,
                                 detail_ratio)
    facades = [_make_facade(k + 1, xyz, g, center) for k, g in enumerate(groups)]
    if sample_idx is not None:
        for f in facades:
            f.indices = sample_idx[f.indices]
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
