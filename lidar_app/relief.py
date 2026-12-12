"""Relief d'une façade : profondeur des points par rapport au plan détecté.

Le plan d'une façade (RANSAC, tolérance de quelques centimètres) sert de
référence. Les points situés devant ou derrière ce plan (appuis, encadrements,
vitrages en retrait, petits bois, balcons…) sont gardés dans une *bande de
profondeur* réglable, puis représentés en élévation par leur profondeur :

- profondeur > 0 : en saillie (vers l'extérieur) ;
- profondeur < 0 : en retrait (vers l'intérieur : tableaux, vitrages).

Ce module ne dépend que de numpy : il est testable sans interface.
"""
from __future__ import annotations

import numpy as np


def facade_depth(xyz: np.ndarray, facade) -> np.ndarray:
    """Distance signée de chaque point au plan de la façade (m),
    positive vers l'extérieur."""
    xyz = np.asarray(xyz)
    return (xyz[:, :2] - facade.origin[:2]) @ facade.normal[:2]


def facade_band_indices(xyz: np.ndarray, facade, front: float = 0.3,
                        back: float = 0.5, margin: float = 0.5,
                        chunk: int = 2_000_000) -> np.ndarray:
    """Indices des points du nuage complet situés dans la bande de profondeur
    ``-back <= profondeur <= front`` autour du plan, dans l'emprise de la
    façade élargie de ``margin`` (m) en largeur et en hauteur.

    Travaille par blocs pour borner la mémoire sur les gros nuages.
    """
    xyz = np.asarray(xyz)
    o, n, u_dir = facade.origin[:2], facade.normal[:2], facade.u_dir[:2]
    u_lo, u_hi = facade.u_min - margin, facade.u_max + margin
    z_lo, z_hi = facade.z_min - margin, facade.z_max + margin
    out = []
    for s in range(0, len(xyz), chunk):
        blk = xyz[s:s + chunk]
        d2 = blk[:, :2] - o
        d = d2 @ n
        u = d2 @ u_dir
        z = blk[:, 2]
        m = ((d >= -back) & (d <= front) & (u >= u_lo) & (u <= u_hi)
             & (z >= z_lo) & (z <= z_hi))
        out.append(np.flatnonzero(m) + s)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def depth_grid(uv: np.ndarray, depth: np.ndarray, res: float = 0.05,
               stat: str = "front", bounds=None):
    """Carte de relief : grille régulière de pas ``res`` (m) dans le plan
    (u, v), chaque cellule recevant la profondeur de ses points.

    ``stat`` : ``'front'`` (point le plus en avant : la surface vue de
    l'extérieur, montre appuis et encadrements), ``'back'`` (le plus en
    retrait : fonds de tableaux, vitrages) ou ``'mean'``.

    Renvoie ``(grid, extent)`` : ``grid`` (ny, nx) avec NaN dans les cellules
    vides, ``extent`` = (u0, u1, v0, v1) pour ``imshow(origin='lower')``.
    """
    uv = np.asarray(uv, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    res = float(res)
    if res <= 0:
        raise ValueError("res doit être > 0")
    if bounds is None:
        if len(uv) == 0:
            return np.full((1, 1), np.nan), (0.0, res, 0.0, res)
        u0, v0 = uv.min(axis=0)
        u1, v1 = uv.max(axis=0)
    else:
        u0, u1, v0, v1 = map(float, bounds)
    nx = max(1, int(np.ceil((u1 - u0) / res)))
    ny = max(1, int(np.ceil((v1 - v0) / res)))
    # Garde-fou mémoire : 25 millions de cellules au plus.
    while nx * ny > 25_000_000:
        res *= 1.5
        nx = max(1, int(np.ceil((u1 - u0) / res)))
        ny = max(1, int(np.ceil((v1 - v0) / res)))
    ix = np.floor((uv[:, 0] - u0) / res).astype(np.int64)
    iy = np.floor((uv[:, 1] - v0) / res).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0)
    np.minimum(ix, nx - 1, out=ix)
    np.minimum(iy, ny - 1, out=iy)
    ok &= (uv[:, 0] <= u0 + nx * res) & (uv[:, 1] <= v0 + ny * res)
    ix, iy, d = ix[ok], iy[ok], depth[ok]
    flat = iy * nx + ix
    grid = np.full(nx * ny, np.nan)
    if stat == "mean":
        cnt = np.bincount(flat, minlength=nx * ny)
        tot = np.bincount(flat, weights=d, minlength=nx * ny)
        has = cnt > 0
        grid[has] = tot[has] / cnt[has]
    elif stat in ("front", "back"):
        # Tri par profondeur : la dernière écriture gagne.
        order = np.argsort(d if stat == "front" else -d, kind="stable")
        grid[flat[order]] = d[order]
    else:
        raise ValueError(stat)
    return grid.reshape(ny, nx), (u0, u0 + nx * res, v0, v0 + ny * res)


def grow_fill(grid: np.ndarray, passes: int) -> np.ndarray:
    """Remplit les cellules vides par croissance depuis les cellules pleines
    (moyenne des voisines remplies, 8-connexité), ``passes`` fois : chaque
    passe avance d'une cellule. Les bords suivent les points (pas de blocs)
    et les vides plus larges que ``2 × passes`` cellules restent vides.
    Travaille en place par décalages : mémoire = quelques grilles."""
    g = np.array(grid, dtype=np.float32)
    ny, nx = g.shape
    for _ in range(max(0, int(passes))):
        empty = np.isnan(g)
        if not empty.any():
            break
        val = np.where(empty, 0, g).astype(np.float32)
        has = (~empty).astype(np.float32)
        tot = np.zeros_like(val)
        cnt = np.zeros_like(val)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys = slice(max(dy, 0), ny + min(dy, 0))
                yd = slice(max(-dy, 0), ny + min(-dy, 0))
                xs = slice(max(dx, 0), nx + min(dx, 0))
                xd = slice(max(-dx, 0), nx + min(-dx, 0))
                tot[yd, xd] += val[ys, xs]
                cnt[yd, xd] += has[ys, xs]
        fill = empty & (cnt > 0)
        if not fill.any():
            break
        g[fill] = tot[fill] / cnt[fill]
    return g.astype(np.float64)


def depth_grid_fine(uv: np.ndarray, depth: np.ndarray, res: float,
                    base_res: float, stat: str = "front", fill: int = 1):
    """Carte de relief à un pas ``res`` plus fin que l'espacement des points
    (``base_res``) sans la cribler de trous : les cellules vides sont
    remplies par croissance depuis les points voisins, sur une distance de
    l'ordre de l'espacement des points (``grow_fill``). Le détail fin est
    gardé là où le nuage est dense, les bords restent nets (pas de blocs) et
    les vrais vides restent vides. ``fill`` ajoute des passes ; ``fill=0``
    garde les cellules brutes (aucun remplissage).

    Renvoie ``(grid, extent)`` comme ``depth_grid``."""
    grid, ext = depth_grid(uv, depth, res, stat)
    res = (ext[1] - ext[0]) / grid.shape[1]
    k = int(np.ceil(base_res / res - 1e-9))
    if int(fill) <= 0:
        return grid, ext  # pixels bruts : chaque point tel quel
    passes = max(1, k) + int(fill) - 1
    if k <= 1:
        return fill_gaps(grid, fill), ext
    return grow_fill(grid, min(passes, 40)), ext


def fill_gaps(grid: np.ndarray, passes: int = 1) -> np.ndarray:
    """Comble les cellules vides isolées par la moyenne de leurs voisines
    (3 × 3), ``passes`` fois. Les grandes zones vides restent vides."""
    g = np.array(grid, dtype=np.float64)
    for _ in range(max(0, int(passes))):
        empty = np.isnan(g)
        if not empty.any():
            break
        p = np.pad(g, 1, constant_values=np.nan)
        stack = np.stack([p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        cnt = np.sum(~np.isnan(stack), axis=0)
        tot = np.nansum(stack, axis=0)
        fill = empty & (cnt >= 3)
        g[fill] = tot[fill] / cnt[fill]
    return g


def hillshade(grid: np.ndarray, res: float, azimuth: float = 315.0,
              altitude: float = 45.0, exaggeration: float = 1.0) -> np.ndarray:
    """Ombrage (0 à 1) de la carte de relief, éclairée depuis ``azimuth``
    (degrés, 0 = haut de l'élévation, sens horaire) sous ``altitude`` degrés.
    ``exaggeration`` amplifie le relief (utile pour des détails de 2 cm)."""
    g = np.asarray(grid, dtype=np.float64) * float(exaggeration)
    filled = np.where(np.isnan(g), np.nanmean(g) if np.isfinite(g).any() else 0, g)
    dy, dx = np.gradient(filled, res)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.radians(azimuth)
    alt = np.radians(altitude)
    shade = (np.sin(alt) * np.sin(slope)
             + np.cos(alt) * np.cos(slope) * np.cos(az - aspect))
    shade = np.clip(shade, 0, 1)
    shade[np.isnan(g)] = np.nan
    return shade


def slice_mask(v: np.ndarray, v0: float, thickness: float) -> np.ndarray:
    """Points d'une tranche ``|v - v0| <= thickness/2`` (coupe horizontale
    d'une élévation quand ``v`` est la hauteur)."""
    return np.abs(np.asarray(v) - v0) <= thickness / 2.0


def depth_at(uv: np.ndarray, depth: np.ndarray, u: float, v: float,
             radius: float = 0.10, stat: str = "median") -> float | None:
    """Profondeur des points voisins du point (u, v) cliqué, dans un rayon
    ``radius`` (m) : médiane (``'median'``), la plus en avant (``'front'``)
    ou la plus en retrait (``'back'``). ``None`` s'il n'y a aucun point."""
    uv = np.asarray(uv)
    m = (np.abs(uv[:, 0] - u) <= radius) & (np.abs(uv[:, 1] - v) <= radius)
    m[m] = np.hypot(uv[m, 0] - u, uv[m, 1] - v) <= radius
    if not m.any():
        return None
    d = np.asarray(depth)[m]
    if stat == "front":
        return float(d.max())
    if stat == "back":
        return float(d.min())
    return float(np.median(d))


# ---------------------------------------------------------------------------
# Orthoimage de façade (PNG + fichier de calage)
# ---------------------------------------------------------------------------


def relief_rgba(grid: np.ndarray, dmin: float, dmax: float,
                cmap: str = "RdYlBu_r", shade: np.ndarray | None = None,
                shade_mix: float = 0.45, color: bool = True) -> np.ndarray:
    """Image RGBA (uint8) de la carte de relief, cellule pour pixel, ligne 0
    en haut (prête à écrire en PNG). Cellules vides transparentes.

    ``shade`` (même forme, 0–1) assombrit les couleurs (``shade_mix`` = part
    de l'ombrage) ; ``color=False`` donne l'ombrage seul en niveaux de gris."""
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    g = np.asarray(grid, dtype=np.float64)
    if dmax <= dmin:
        dmax = dmin + 0.01
    if color:
        rgba = colormaps[cmap](Normalize(dmin, dmax, clip=True)(g))
    else:
        rgba = np.ones(g.shape + (4,))
    if shade is not None:
        s = np.nan_to_num(np.asarray(shade, dtype=np.float64), nan=1.0)
        k = (1 - shade_mix) + shade_mix * s if color else s
        rgba[..., :3] *= k[..., None]
    rgba[..., 3] = np.where(np.isnan(g), 0.0, 1.0)
    return (np.clip(rgba[::-1], 0, 1) * 255).round().astype(np.uint8)


def world_file_lines(extent, res: float) -> list[str]:
    """Contenu d'un fichier de calage (.pgw) pour une image dont le pixel
    (0, 0) est en haut à gauche de ``extent`` = (u0, u1, v0, v1)."""
    u0, _u1, _v0, v1 = extent
    return [f"{res:.10f}", "0.0", "0.0", f"{-res:.10f}",
            f"{u0 + res / 2:.10f}", f"{v1 - res / 2:.10f}"]


def splat_points(uv: np.ndarray, depth: np.ndarray, res: float,
                 dmin: float, dmax: float, cmap: str = "jet_r",
                 stat: str = "front", background=None,
                 max_pixels: int = 600_000_000, point_px: int = 1):
    """Orthoimage « points » : chaque point colore le pixel où il tombe
    (pixel de ``res`` m), sans interpolation ni remplissage, comme un
    rendu de nuage vu de face. Quand plusieurs points tombent dans le même
    pixel, le plus en avant (``stat='front'``) ou le plus en retrait
    (``'back'``) l'emporte.

    ``point_px`` > 1 : chaque point couvre un carré de ``point_px`` pixels
    de côté, comme la taille de point d'une visionneuse, pour remplir les
    vides entre points. Le pixel central d'un point garde la priorité sur
    les bords de ses voisins : chaque pixel prend la couleur du point le
    plus proche (pas d'élargissement des contours au-delà d'un demi-point).

    ``background=None`` (défaut) : image RGBA, pixels sans point
    transparents. Sinon couleur RGB du fond, par ex. (255, 255, 255).

    Travaille directement en octets : une façade de 8 × 8 m à 1 mm
    (64 millions de pixels) tient en 256 Mo.
    Renvoie ``(image, extent)``, ligne 0 = haut de l'image."""
    from matplotlib import colormaps

    uv = np.asarray(uv, dtype=np.float64)
    d = np.asarray(depth, dtype=np.float32)
    res = float(res)
    if len(uv) == 0:
        nb = 4 if background is None else 3
        return np.zeros((1, 1, nb), np.uint8), (0, res, 0, res)
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    nx = int(np.floor((u1 - u0) / res)) + 1
    ny = int(np.floor((v1 - v0) / res)) + 1
    if nx * ny > max_pixels:
        raise ValueError(
            f"Image trop grande ({nx} × {ny} pixels) : augmentez la taille "
            "du pixel ou zoomez sur une partie de la façade.")
    ix = ((uv[:, 0] - u0) / res).astype(np.int32)
    iy = ((v1 - uv[:, 1]) / res).astype(np.int32)  # ligne 0 en haut
    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)
    nb = 4 if background is None else 3
    lut = (colormaps[cmap](np.linspace(0, 1, 256))[:, :nb] * 255).round()
    lut = lut.astype(np.uint8)
    if nb == 4:
        lut[:, 3] = 255
    if dmax <= dmin:
        dmax = dmin + 0.01
    k = np.clip((d - dmin) / (dmax - dmin) * 255, 0, 255).astype(np.uint8)
    order = np.argsort(d if stat != "back" else -d, kind="stable")
    if nb == 4:
        img = np.zeros((ny * nx, 4), dtype=np.uint8)  # transparent
    else:
        img = np.empty((ny * nx, 3), dtype=np.uint8)
        img[:] = background
    ix, iy, col = ix[order], iy[order], lut[k[order]]
    del order, k
    n = max(1, int(point_px))
    offs = [(dy, dx) for dy in range(-(n // 2), n - n // 2)
            for dx in range(-(n // 2), n - n // 2)]
    # Des bords vers le centre : le centre d'un point est écrit en dernier.
    offs.sort(key=lambda o: -(o[0] ** 2 + o[1] ** 2))
    for dy, dx in offs:
        if dy == 0 and dx == 0:
            flat = iy.astype(np.int64) * nx + ix
        else:
            yy = iy + dy
            xx = ix + dx
            ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
            flat = yy[ok].astype(np.int64) * nx + xx[ok]
            img[flat] = col[ok]
            continue
        img[flat] = col  # la dernière écriture gagne (le plus en avant)
    return img.reshape(ny, nx, nb), (u0, u0 + nx * res, v1 - ny * res, v1)


def splat_filled(uv: np.ndarray, depth: np.ndarray, res: float,
                 dmin: float, dmax: float, cmap: str = "jet_r",
                 stat: str = "front", background=None,
                 point_px: int | None = None, max_direct_px: int = 9,
                 max_pixels: int = 600_000_000):
    """Orthoimage « comme l'aperçu » : points agrandis pour qu'il ne reste
    pas de trous entre eux, à la taille de pixel ``res``.

    ``point_px`` : taille des points en pixels (``None`` = automatique, deux
    fois l'espacement des points). Si le nuage est très peu dense par
    rapport au pixel (points de plus de ``max_direct_px`` pixels), le fond
    est rendu à un pixel plus gros puis agrandi, et les points sont
    redessinés par-dessus à la taille fine : l'image reste à ``res`` sans
    trous, avec le détail réel du nuage. Renvoie ``(image, extent, px)``."""
    res = float(res)
    px = int(point_px) if point_px else auto_point_px(uv, res)
    kw = dict(dmin=dmin, dmax=dmax, cmap=cmap, stat=stat,
              background=background, max_pixels=max_pixels)
    if px <= max_direct_px:
        img, ext = splat_points(uv, depth, res, point_px=px, **kw)
        return img, ext, px
    k = int(np.ceil(px / max_direct_px))
    fine, ext = splat_points(uv, depth, res, point_px=3, **kw)
    coarse, _ = splat_points(uv, depth, res * k,
                             point_px=int(np.ceil(px / k)), **kw)
    ny, nx = fine.shape[:2]
    # Même origine (coin haut gauche) : chaque pixel grossier couvre k × k
    # pixels fins.
    up = np.repeat(np.repeat(coarse, k, axis=0), k, axis=1)[:ny, :nx]
    if up.shape[:2] != (ny, nx):  # bord : compléter par le fond
        pad = np.zeros((ny, nx, fine.shape[2]), np.uint8)
        if background is not None:
            pad[:] = background
        pad[:up.shape[0], :up.shape[1]] = up
        up = pad
    if fine.shape[2] == 4:
        has = fine[..., 3] > 0
    else:
        has = (fine != np.asarray(background, np.uint8)).any(axis=2)
    up[has] = fine[has]
    return up, ext, px


def point_spacing(uv: np.ndarray) -> float:
    """Espacement moyen des points (m) mesuré sur la seule surface occupée
    (cellules contenant au moins un point), et non sur l'emprise totale :
    le ciel, les vitrages vides ou les marges ne faussent pas l'estimation.
    La taille des cellules (environ 4 espacements) est affinée en deux
    itérations à partir de l'estimation sur l'emprise."""
    uv = np.asarray(uv, dtype=np.float64)
    if len(uv) < 10:
        return 0.05
    lo = uv.min(axis=0)
    span = np.maximum(np.ptp(uv, axis=0), 1e-6)
    spacing = float(np.sqrt(span[0] * span[1] / len(uv)))
    for _ in range(2):
        cell = 4 * spacing
        c = np.floor((uv - lo) / cell).astype(np.int64)
        nx = int(c[:, 0].max()) + 1
        occupied = np.unique(c[:, 1] * nx + c[:, 0]).size
        spacing = float(np.sqrt(occupied * cell * cell / len(uv)))
    return spacing


def auto_point_px(uv: np.ndarray, res: float) -> int:
    """Taille de point (pixels) qui remplit les vides entre points à la
    taille de pixel ``res`` : deux fois l'espacement des points en pixels
    (points répartis au hasard : moins de 2 % de pixels vides), au moins 1.
    ``splat_filled`` gère les grandes tailles (nuage peu dense)."""
    return int(max(1, np.ceil(2.5 * point_spacing(uv) / float(res) - 1e-9)))


def write_legend(path, dmin: float, dmax: float, cmap: str = "jet_r",
                 label: str = "profondeur (m) : − retrait / + saillie",
                 dpi: int = 300) -> str:
    """Barre de couleurs seule (PNG), pour accompagner une orthoimage."""
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.cm import ScalarMappable

    fig = Figure(figsize=(1.6, 5.0), layout="constrained")
    ax = fig.add_subplot(111)
    sm = ScalarMappable(Normalize(dmin, dmax), cmap)
    cb = fig.colorbar(sm, cax=ax)
    cb.set_label(label)
    fig.savefig(str(path), dpi=dpi, transparent=True)
    return str(path)


def write_orthoimage(path, rgba: np.ndarray, extent, res: float,
                     dpi: float | None = None) -> list[str]:
    """Écrit l'image (PNG, ou TIFF si ``path`` finit par .tif/.tiff) et son
    fichier de calage (.pgw / .tfw) dans les coordonnées du plan de la
    façade : u en abscisse, Z en ordonnée, en mètres.

    ``dpi`` par défaut = échelle 1:1 (1 pixel de 1 mm → 25,4 DPI) : l'image
    insérée « à sa taille » dans un logiciel de DAO a ses dimensions réelles
    en millimètres. Renvoie la liste des fichiers écrits."""
    from pathlib import Path

    from PIL import Image

    path = Path(path)
    ext = path.suffix.lower()
    if ext not in (".png", ".tif", ".tiff"):
        path, ext = path.with_suffix(".png"), ".png"
    if dpi is None:
        dpi = 0.0254 / float(res)
    Image.MAX_IMAGE_PIXELS = None
    img = Image.fromarray(np.ascontiguousarray(rgba))
    if ext == ".png":
        img.save(str(path), dpi=(dpi, dpi), compress_level=6)
        world = path.with_suffix(".pgw")
    else:
        img.save(str(path), dpi=(dpi, dpi), compression="tiff_lzw")
        world = path.with_suffix(".tfw")
    world.write_text("\n".join(world_file_lines(extent, res)) + "\n",
                     encoding="ascii")
    return [str(path), str(world)]
