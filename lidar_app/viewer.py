"""Scène 3D PyVista/VTK pilotable : nuage, coupes, façades et entités.

``LidarScene`` fonctionne avec n'importe quel ``pyvista.Plotter`` : fenêtre
autonome, rendu hors écran, ou ``pyvistaqt.QtInteractor`` embarqué dans Qt.

Utilisation autonome :

    python -m lidar_app.viewer nuage.laz [--facades] [--screenshot vue.png]

Clavier : z/Z tranche horizontale (descendre/monter), x/X et y/Y coupes
verticales, c nuage complet, f façades on/off.
"""
from __future__ import annotations

import argparse

import numpy as np

from .core import (Entity, Facade, PointCloud, facade_rect_xyz,
                   horizontal_slice, vertical_slice)

FACADE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                 "#42d4f4", "#f032e6", "#bfef45", "#469990", "#9a6324"]
ENTITY_COLORS = {"line": "red", "polygon": "blue", "facade": "green"}


def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")  # espace fine insécable


class LidarScene:
    """État de la scène et rendu dans un plotter PyVista."""

    def __init__(self, plotter, point_size: float = 2.0,
                 max_display_points: int = 2_000_000):
        self.plotter = plotter
        self.point_size = point_size
        self.max_display_points = max_display_points
        self.cloud: PointCloud | None = None
        self.facades: list[Facade] = []
        self.entities: list[Entity] = []
        self.show_facades = True
        self.highlight: int | None = None
        # Coupe courante : mode 'full' | 'z' | 'x' | 'y'
        self.mode = "full"
        self.position = {"z": 0.0, "x": 0.0, "y": 0.0}
        self.thickness = 0.5
        self.step = 0.5
        self.on_change = None  # rappel(scene) après chaque mise à jour
        self._offset = np.zeros(3)
        self._first_render = True
        self._shown = 0

    # -- données ------------------------------------------------------------
    def set_cloud(self, cloud: PointCloud) -> None:
        self.cloud = cloud
        self.facades, self.entities = [], []
        lo, hi = cloud.bounds
        # Affichage en coordonnées locales : évite la perte de précision float32
        # de VTK avec des coordonnées projetées (Lambert, UTM...).
        self._offset = np.floor(lo)
        mid = (lo + hi) / 2
        self.position = {"z": float(lo[2] + 1.5), "x": float(mid[0]),
                         "y": float(mid[1])}
        self.mode = "full"
        self._first_render = True
        self.refresh()

    def set_facades(self, facades: list[Facade]) -> None:
        self.facades = facades
        self.highlight = None
        self.refresh()

    def set_entities(self, entities: list[Entity]) -> None:
        self.entities = list(entities)
        self.refresh()

    # -- coupes -------------------------------------------------------------
    def set_cut(self, mode: str, position: float | None = None,
                thickness: float | None = None) -> None:
        self.mode = mode
        if position is not None and mode in self.position:
            self.position[mode] = float(position)
        if thickness is not None:
            self.thickness = float(thickness)
        self.refresh()

    def move_cut(self, axis: str, direction: int) -> None:
        """Active la coupe ``axis`` et la déplace de ``direction * step``
        (sauf au premier appui, qui l'active simplement)."""
        if self.mode == axis:
            self.position[axis] += direction * self.step
        self.mode = axis
        self.refresh()

    def toggle_facades(self) -> None:
        self.show_facades = not self.show_facades
        self.refresh()

    def visible_mask(self) -> np.ndarray:
        xyz = self.cloud.xyz
        if self.mode == "z":
            return horizontal_slice(xyz, self.position["z"], self.thickness)
        if self.mode in ("x", "y"):
            return vertical_slice(xyz, self.mode, self.position[self.mode],
                                  self.thickness)
        return np.ones(len(xyz), dtype=bool)

    def display_indices(self) -> np.ndarray:
        """Indices des points à afficher : ceux de la coupe, décimés pour ne
        pas dépasser ``max_display_points`` (la carte graphique et VTK
        saturent au-delà de quelques millions de points)."""
        n_max = self.max_display_points
        if self.mode == "full":
            n = len(self.cloud)
            return np.arange(0, n, max(1, int(np.ceil(n / n_max))))
        idx = np.flatnonzero(self.visible_mask())
        if len(idx) > n_max:
            idx = idx[:: int(np.ceil(len(idx) / n_max))]
        return idx

    def status_text(self) -> str:
        if self.cloud is None:
            return "Aucun nuage chargé"
        if self.mode == "full":
            cut = "nuage complet"
        else:
            cut = (f"coupe {self.mode.upper()} = {self.position[self.mode]:.2f} m "
                   f"(ép. {self.thickness:.2f} m)")
        n = len(self.cloud)
        shown = self._shown
        txt = f"{_fmt(n)} points chargés"
        if self.cloud.step > 1:
            txt += f" (1 sur {self.cloud.step})"
        if self.mode != "full" or shown < n:
            txt += f", {_fmt(shown)} affichés"
        return f"{txt} — {cut}"

    # -- rendu --------------------------------------------------------------
    def refresh(self) -> None:
        import pyvista as pv

        p = self.plotter
        p.clear()
        if self.cloud is None:
            p.render()
            return
        idx = self.display_indices()
        self._shown = len(idx)
        if len(idx):
            pts = (self.cloud.xyz[idx] - self._offset).astype(np.float32)
            poly = pv.PolyData(pts)
            if self.cloud.rgb is not None:
                poly["rgb"] = self.cloud.rgb[idx]
                p.add_mesh(poly, scalars="rgb", rgb=True,
                           point_size=self.point_size, render_points_as_spheres=False)
            else:
                poly["Z"] = self.cloud.xyz[idx, 2]
                p.add_mesh(poly, scalars="Z", cmap="viridis",
                           point_size=self.point_size, show_scalar_bar=False)
        if self.show_facades:
            for k, f in enumerate(self.facades):
                rect = facade_rect_xyz(f) - self._offset
                face = pv.PolyData(rect, faces=[4, 0, 1, 2, 3])
                color = FACADE_COLORS[k % len(FACADE_COLORS)]
                hl = self.highlight == k
                p.add_mesh(face, color=color, opacity=0.6 if hl else 0.25,
                           show_edges=True, edge_color=color,
                           line_width=4 if hl else 1)
        for e in self.entities:
            pts = e.points - self._offset
            n = len(pts)
            if n < 2:
                continue
            ids = list(range(n)) + ([0] if e.closed else [])
            line = pv.PolyData(pts, lines=[len(ids)] + ids)
            p.add_mesh(line, color=ENTITY_COLORS.get(e.kind, "white"),
                       line_width=3)
        p.add_text(self.status_text(), position="upper_left", font_size=9,
                   color="white" if self._dark_bg() else "black",
                   name="status")
        if self._first_render:
            p.reset_camera()
            p.view_isometric()
            self._first_render = False
        p.render()
        if self.on_change:
            self.on_change(self)

    def _dark_bg(self) -> bool:
        try:
            return sum(self.plotter.background_color.float_rgb) < 1.5
        except Exception:
            return False

    def bind_keys(self) -> None:
        """Associe les raccourcis clavier (fenêtre PyVista autonome)."""
        p = self.plotter
        p.add_key_event("z", lambda: self.move_cut("z", -1))
        p.add_key_event("Z", lambda: self.move_cut("z", +1))
        p.add_key_event("x", lambda: self.move_cut("x", -1))
        p.add_key_event("X", lambda: self.move_cut("x", +1))
        p.add_key_event("y", lambda: self.move_cut("y", -1))
        p.add_key_event("Y", lambda: self.move_cut("y", +1))
        p.add_key_event("c", lambda: self.set_cut("full"))
        p.add_key_event("f", self.toggle_facades)


def main(argv=None):
    import pyvista as pv

    from .core import detect_facades, load_point_cloud

    ap = argparse.ArgumentParser(description="Visionneuse 3D LAS/LAZ")
    ap.add_argument("file")
    ap.add_argument("--facades", action="store_true", help="détecter les façades")
    ap.add_argument("--step", type=int, default=1, help="garder 1 point sur N")
    ap.add_argument("--max-points", type=int, default=20_000_000,
                    help="nombre max. de points chargés (0 = sans limite)")
    ap.add_argument("--screenshot", help="rendu hors écran vers ce PNG")
    args = ap.parse_args(argv)

    cloud = load_point_cloud(args.file, step=args.step,
                             max_points=args.max_points or None)
    plotter = pv.Plotter(off_screen=bool(args.screenshot))
    scene = LidarScene(plotter)
    scene.set_cloud(cloud)
    if args.facades:
        scene.set_facades(detect_facades(cloud.xyz))
    if args.screenshot:
        plotter.screenshot(args.screenshot)
        print(f"Capture écrite : {args.screenshot}")
    else:
        scene.bind_keys()
        plotter.show()


if __name__ == "__main__":
    main()
