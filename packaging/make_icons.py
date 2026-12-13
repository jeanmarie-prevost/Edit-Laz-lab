"""Génère l'icône de l'application (PNG, ICO Windows, ICNS macOS).

    python packaging/make_icons.py

Façade stylisée dessinée en nuage de points, palette arc-en-ciel
(mur bleu, retraits des fenêtres cyan → rouge), sur fond sombre arrondi.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from matplotlib import colormaps

OUT = Path(__file__).resolve().parent / "icons"
S = 1024


def depth_map(n):
    """Profondeur 0..1 d'une façade : mur à 0, fenêtres et porte en retrait."""
    d = np.zeros((n, n))
    y, x = np.mgrid[0:n, 0:n] / n
    # toiture : rien au-dessus de la ligne de faîtage
    # pignon triangulaire
    roof = y < 0.06 + np.abs(x - 0.5) * 0.56
    d[roof] = np.nan
    # fenêtres (2 étages × 3 travées)
    for row in (0.36, 0.58):
        for col in (0.18, 0.43, 0.68):
            w = (x > col) & (x < col + 0.14) & (y > row) & (y < row + 0.15)
            u = (x - col) / 0.14
            v = (y - row) / 0.15
            # embrasure qui s'enfonce vers le vitrage
            edge = np.minimum.reduce([u, 1 - u, v, 1 - v])
            depth = np.clip(edge * 6, 0, 1) * 0.75 + 0.2
            # petit bois
            d[w] = depth[w]
    door = (x > 0.43) & (x < 0.57) & (y > 0.78) & (y < 0.95)
    d[door] = 0.9
    d[(y > 0.95)] = np.nan
    d[(x < 0.10) | (x > 0.90)] = np.nan
    return d


def make_master():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bg = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(bg).rounded_rectangle(
        (40, 40, S - 40, S - 40), radius=200, fill=(22, 30, 48, 255))
    img.alpha_composite(bg)

    n = 34  # grille de points
    d = depth_map(n)
    cmap = colormaps["turbo"]
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(3)
    margin, span = 150, S - 300
    step = span / n
    for i in range(n):
        for j in range(n):
            v = d[i, j]
            if np.isnan(v):
                continue
            cx = margin + (j + 0.5) * step + rng.normal(0, step * 0.08)
            cy = margin + (i + 0.5) * step + rng.normal(0, step * 0.08)
            r = step * 0.36
            c = tuple(int(255 * k) for k in cmap(0.12 + 0.85 * v)[:3]) + (255,)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
    # ligne de coupe (plan de coupe horizontal)
    draw.line((110, 600, S - 110, 600), fill=(255, 255, 255, 220), width=10)
    return img


def main():
    OUT.mkdir(exist_ok=True)
    master = make_master()
    master.save(OUT / "lidar-facades.png")
    for size in (16, 32, 48, 64, 128, 256, 512):
        master.resize((size, size), Image.LANCZOS).save(OUT / f"lidar-facades-{size}.png")
    master.save(OUT / "lidar-facades.ico",
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    master.save(OUT / "lidar-facades.icns")
    print("Icônes écrites dans", OUT)


if __name__ == "__main__":
    main()
