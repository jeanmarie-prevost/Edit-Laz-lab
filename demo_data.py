"""Génère un nuage LiDAR synthétique : bâtiment de 20 × 12 m, 9 m de haut,
avec fenêtres, toit plat et sol (≈ 205 000 points), en LAS ou LAZ.

    python demo_data.py sample.laz
    python demo_data.py relief.laz --relief   (vitrages en retrait, petits
                                               bois, appuis en saillie)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Origine en coordonnées de type Lambert-93, pour tester les grandes valeurs.
X0, Y0 = 651000.0, 6862000.0
LENGTH, WIDTH, HEIGHT = 20.0, 12.0, 9.0


# Relief des fenêtres (option ``relief``), en m vers l'intérieur du mur.
GLASS_DEPTH = 0.20     # vitrage en retrait
BAR_DEPTH = 0.17       # petits bois, juste devant le vitrage
SILL_PROJ = 0.05       # appui en saillie sous la fenêtre


def _wall(rng, p0, p1, n_pts, noise, relief=False):
    """Points sur un mur vertical de p0 à p1 (XY), avec trous de fenêtres.
    ``relief`` ajoute vitrages en retrait, petits bois et appuis saillants."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0)
    t = rng.uniform(0, 1, n_pts * 2)
    z = rng.uniform(0, HEIGHT, n_pts * 2)
    # Fenêtres : 1,2 × 1,4 m tous les 3 m, sur 3 niveaux.
    s = t * length
    win = (((s % 3.0) > 0.9) & ((s % 3.0) < 2.1)
           & (((z % 3.0) > 0.9) & ((z % 3.0) < 2.3))
           & (s > 1.0) & (s < length - 1.0))
    off = np.zeros(len(t))  # décalage vers l'intérieur (m)
    if relief:
        # Vitrage peu dense (le verre renvoie peu), petits bois denses.
        sw, zw = s % 3.0 - 1.5, z % 3.0 - 1.6   # centre de la fenêtre
        bar = win & ((np.abs(sw) < 0.025) | (np.abs(zw) < 0.025))
        glass = win & ~bar & (rng.uniform(0, 1, len(t)) < 0.15)
        off[bar], off[glass] = BAR_DEPTH, GLASS_DEPTH
        # Tableaux : faces latérales de l'embrasure.
        jamb = win & ~bar & ~glass & (rng.uniform(0, 1, len(t)) < 0.10)
        side = np.where(sw[jamb] < 0, -0.6, 0.6)
        s[jamb] = (np.floor(s[jamb] / 3.0) * 3.0 + 1.5 + side)
        off[jamb] = rng.uniform(0, GLASS_DEPTH, jamb.sum())
        sill = ((np.abs(sw) < 0.7) & (zw > -0.82) & (zw < -0.70)
                & (s > 1.0) & (s < length - 1.0))
        off[sill & ~win] = -SILL_PROJ
        keep = ~win | bar | glass | jamb
        t = s / length
    else:
        keep = ~win
    t, z, off = t[keep][:n_pts], z[keep][:n_pts], off[keep][:n_pts]
    xy = p0 + t[:, None] * (p1 - p0)
    d = p1 - p0
    n = np.array([-d[1], d[0]]) / length  # vers l'intérieur du bâtiment
    xy += n * (off + rng.normal(0, noise, len(t)))[:, None]
    return np.column_stack([xy, z + rng.normal(0, noise, len(t))])


def make_building(n_total: int = 205_000, noise: float = 0.01, seed: int = 42,
                  relief: bool = False):
    """Renvoie (xyz, classification, rgb) en coordonnées locales + origine."""
    rng = np.random.default_rng(seed)
    n_walls = int(n_total * 0.57)
    n_roof = int(n_total * 0.17)
    n_ground = n_total - n_walls - n_roof
    corners = [(0, 0), (LENGTH, 0), (LENGTH, WIDTH), (0, WIDTH)]
    perim = 2 * (LENGTH + WIDTH)
    walls, cls, rgb = [], [], []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        seg = np.hypot(b[0] - a[0], b[1] - a[1])
        n = int(n_walls * seg / perim)
        walls.append(_wall(rng, a, b, n, noise, relief))
    w = np.vstack(walls)
    cls.append(np.full(len(w), 6, np.uint8))          # bâtiment
    rgb.append(np.tile([200, 180, 150], (len(w), 1)))

    roof = np.column_stack([rng.uniform(0, LENGTH, n_roof),
                            rng.uniform(0, WIDTH, n_roof),
                            HEIGHT + rng.normal(0, noise, n_roof)])
    cls.append(np.full(n_roof, 6, np.uint8))
    rgb.append(np.tile([150, 60, 50], (n_roof, 1)))

    # Sol autour du bâtiment (marge de 10 m), hors emprise.
    g = np.column_stack([rng.uniform(-10, LENGTH + 10, n_ground * 2),
                         rng.uniform(-10, WIDTH + 10, n_ground * 2)])
    inside = (g[:, 0] > 0) & (g[:, 0] < LENGTH) & (g[:, 1] > 0) & (g[:, 1] < WIDTH)
    g = g[~inside][:n_ground]
    ground = np.column_stack([g, rng.normal(0, noise, len(g))])
    cls.append(np.full(len(g), 2, np.uint8))
    rgb.append(np.tile([90, 140, 70], (len(g), 1)))

    xyz = np.vstack([w, roof, ground])
    xyz[:, 0] += X0
    xyz[:, 1] += Y0
    return xyz, np.concatenate(cls), np.vstack(rgb).astype(np.uint16)


def write_sample(path: str | Path, n_total: int = 205_000, seed: int = 42,
                 relief: bool = False) -> Path:
    import laspy

    xyz, cls, rgb = make_building(n_total, seed=seed, relief=relief)
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = np.floor(xyz.min(axis=0))
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = cls
    las.red, las.green, las.blue = (rgb[:, i] * 256 for i in range(3))
    las.intensity = np.full(len(xyz), 1000, np.uint16)
    las.write(str(path))  # .laz → compression via lazrs
    return Path(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", nargs="?", default="sample.laz",
                    help="fichier de sortie .las ou .laz")
    ap.add_argument("-n", "--points", type=int, default=205_000)
    ap.add_argument("--relief", action="store_true",
                    help="vitrages en retrait, petits bois et appuis saillants")
    args = ap.parse_args()
    p = write_sample(args.output, args.points, relief=args.relief)
    print(f"Nuage synthétique écrit : {p} ({args.points} points)")


if __name__ == "__main__":
    main()
