"""Scène 3D PyVista/VTK pilotable : nuage, coupes, façades et entités.

``LidarScene`` fonctionne avec n'importe quel ``pyvista.Plotter`` : fenêtre
autonome, rendu hors écran, ou ``pyvistaqt.QtInteractor`` embarqué dans Qt.

Utilisation autonome :

    python -m lidar_app.viewer nuage.laz [--facades] [--screenshot vue.png]

Clavier : z/Z tranche horizontale (descendre/monter), x/X et y/Y coupes
verticales, c nuage complet, f façades on/off, h vue Accueil.

Une tranche de façade (``set_slice``) peut être isolée et colorée par
profondeur ; on y dessine des polylignes 3D accrochées aux points
(``start_drawing``, ``pick_slice_point``, ``set_sketch``).

Les coupes sont faites dans le SCU courant (``scene.set_ucs``). Un cube de
navigation cliquable est affiché en haut à droite (``enable_navcube``).
"""
from __future__ import annotations

import argparse

import numpy as np

from .core import (Entity, Facade, PointCloud, facade_rect_xyz,
                   horizontal_slice, vertical_slice)
from .ucs import UCS, ucs_slice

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
        self.ucs = UCS.world()
        self.show_ucs_icon = True
        self.navcube = None
        self.pick_markers: list[np.ndarray] = []  # points cliqués (SCG)
        self._ucs_icon = None
        self._pick = None  # (nb restant, rappel, points)
        self._pick_tag = None
        # Tranche 3D de façade (voir ``slice3d``) et saisie dans la vue 3D.
        self.slice = None            # slice3d.FacadeSlice ou None
        self.slice_cmap = "jet_r"
        self.slice_point_size = 3.0
        self.sketch: list[np.ndarray] = []   # sommets de l'entité en cours (SCG)
        self.sketch_closed = False
        self._slice_local = None     # points de la tranche, float32 locaux
        self._draw_tags = []
        self._draw_styles = {}

    # -- données ------------------------------------------------------------
    def set_cloud(self, cloud: PointCloud) -> None:
        self.stop_drawing()
        self.cloud = cloud
        self.facades, self.entities = [], []
        self.slice, self._slice_local, self.sketch = None, None, []
        lo, hi = cloud.bounds
        # Affichage en coordonnées locales : évite la perte de précision float32
        # de VTK avec des coordonnées projetées (Lambert, UTM...).
        self._offset = np.floor(lo)
        self.ucs = UCS.world()
        self.pick_markers = []
        self._reset_positions()
        self.mode = "full"
        self._first_render = True
        if self.navcube is not None:
            self.navcube.set_ucs(self.ucs)
        self.refresh()

    def local_bounds(self, max_points: int = 1_000_000):
        """Emprise du nuage dans le SCU courant (sur un échantillon)."""
        xyz = self.cloud.xyz
        if self.ucs.is_world:
            return self.cloud.bounds
        sample = xyz[:: max(1, len(xyz) // max_points)]
        loc = self.ucs.to_local(sample)
        return loc.min(axis=0), loc.max(axis=0)

    def _reset_positions(self) -> None:
        lo, hi = self.local_bounds()
        mid = (lo + hi) / 2
        self.position = {"z": float(lo[2] + 1.5), "x": float(mid[0]),
                         "y": float(mid[1])}

    # -- SCU ----------------------------------------------------------------
    def set_ucs(self, ucs: UCS, keep_view: bool = False) -> None:
        """Change de SCU : les coupes sont recentrées dans le nouveau repère
        et la vue passe en plan du SCU (sauf ``keep_view``)."""
        self.ucs = ucs
        if self.cloud is not None:
            self._reset_positions()
        if self.navcube is not None:
            self.navcube.set_ucs(ucs)
        self.refresh()
        if not keep_view and self.cloud is not None:
            self.set_view((0, 0, 1))

    def set_view(self, region) -> None:
        """Vue standard relative au SCU (voir ``navcube.STANDARD_VIEWS``)."""
        from .navcube import set_camera_view

        set_camera_view(self.plotter.renderer, region, self.ucs)
        self.plotter.camera_set = True
        self.plotter.render()

    def enable_navcube(self):
        """Ajoute le cube de navigation (une seule fois)."""
        if self.navcube is None:
            from .navcube import NavCube

            self.navcube = NavCube(self.plotter, ucs=self.ucs)
        return self.navcube

    def local_point(self, xyz) -> np.ndarray:
        """Coordonnées SCU d'un point SCG."""
        return self.ucs.to_local(xyz)[0]

    # -- saisie de points dans la vue 3D ---------------------------------------
    def start_point_pick(self, count: int, callback, prompt=None) -> bool:
        """Les ``count`` prochains clics gauches dans la vue 3D saisissent le
        point du nuage le plus proche. ``prompt(k)`` est appelé avant chaque
        point, ``callback(points)`` à la fin (points SCG, tableau count×3).
        Renvoie False si la vue n'a pas d'interacteur (rendu hors écran)."""
        import vtk

        self.cancel_point_pick()
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        if iren is None:
            return False
        picker = vtk.vtkPointPicker()
        picker.SetTolerance(0.01)
        self._pick = {"count": count, "callback": callback, "prompt": prompt,
                      "points": [], "picker": picker}
        self.pick_markers = []

        def press(obj, _evt):
            st = self._pick
            if st is None:
                return
            x, y = obj.GetEventPosition()
            if self.navcube is not None and \
                    self.navcube.region_at(x, y) is not None:
                return  # clic sur le cube : navigation normale
            obj.GetCommand(self._pick_tag).SetAbortFlag(1)
            if not st["picker"].Pick(x, y, 0, self.plotter.renderer):
                return
            if st["picker"].GetPointId() < 0:
                return
            p = np.array(st["picker"].GetPickPosition()) + self._offset
            st["points"].append(p)
            self.pick_markers.append(p)
            self.refresh()
            if len(st["points"]) >= st["count"]:
                pts = np.array(st["points"])
                self.cancel_point_pick(keep_markers=True)
                st["callback"](pts)
            elif st["prompt"]:
                st["prompt"](len(st["points"]))

        self._pick_tag = iren.AddObserver("LeftButtonPressEvent", press, 20.0)
        if prompt:
            prompt(0)
        return True

    @property
    def picking(self) -> bool:
        return self._pick is not None

    def cancel_point_pick(self, keep_markers: bool = False) -> None:
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        if self._pick_tag is not None and iren is not None:
            iren.RemoveObserver(self._pick_tag)
        self._pick_tag = None
        self._pick = None
        if not keep_markers and self.pick_markers:
            self.pick_markers = []
            if self.cloud is not None:
                self.refresh()

    def set_facades(self, facades: list[Facade]) -> None:
        self.facades = facades
        self.highlight = None
        self.slice, self._slice_local = None, None
        self.refresh()

    # -- tranche 3D de façade ---------------------------------------------------
    def set_slice(self, facade_slice, view: bool = True) -> None:
        """Isole une tranche de façade (``slice3d.FacadeSlice``) : seuls ses
        points sont affichés, colorés par profondeur. ``view`` place la
        caméra face au mur, vue de l'extérieur. ``None`` revient au nuage."""
        self.slice = facade_slice
        self._slice_local = None
        if facade_slice is not None:
            self._slice_local = (self.cloud.xyz[facade_slice.indices]
                                 - self._offset).astype(np.float32)
        self.refresh()
        if view and facade_slice is not None:
            self.view_facade(facade_slice.facade)

    def view_facade(self, facade) -> None:
        """Caméra face à la façade (regard vers l'intérieur, Z vers le haut)."""
        from .navcube import set_camera_view

        ren = self.plotter.renderer
        set_camera_view(ren, (0, 0, 1), UCS.from_facade(facade, vertical=True))
        if self._slice_local is not None and len(self._slice_local):
            # Cadrage sur la tranche seule (pas sur l'icône SCU).
            lo = self._slice_local.min(axis=0)
            hi = self._slice_local.max(axis=0)
            ren.ResetCamera(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            ren.GetActiveCamera().Zoom(1.25)
            ren.ResetCameraClippingRange()
        self.plotter.camera_set = True
        self.plotter.render()

    def slice_points(self) -> np.ndarray:
        """Points de la tranche en coordonnées réelles (SCG)."""
        return self._slice_local.astype(np.float64) + self._offset

    # -- dessin dans la vue 3D -------------------------------------------------
    def display_ray(self, x: float, y: float):
        """Rayon de vue sous le pixel (x, y) : (origine SCG, direction,
        taille d'un pixel, taille d'un pixel par mètre de distance)."""
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()

        def world(z):
            ren.SetDisplayPoint(float(x), float(y), z)
            ren.DisplayToWorld()
            w = np.array(ren.GetWorldPoint(), dtype=np.float64)
            return w[:3] / (w[3] or 1.0)

        p0, p1 = world(0.0), world(1.0)
        h = max(1, ren.GetSize()[1])
        if cam.GetParallelProjection():
            origin = p0
            px_size, px_per_t = 2.0 * cam.GetParallelScale() / h, 0.0
        else:
            origin = np.array(cam.GetPosition(), dtype=np.float64)
            px_size = 0.0
            px_per_t = 2.0 * np.tan(np.radians(cam.GetViewAngle()) / 2) / h
        return origin + self._offset, p1 - p0, px_size, px_per_t

    def pick_slice_point(self, x: float, y: float, radius_px: float = 6.0,
                         prefer: str = "front", extra=None):
        """Point de la tranche (ou de ``extra``, sommets existants, prioritaires)
        sous le pixel (x, y). Renvoie un point SCG ou None."""
        o, d, ps, pt = self.display_ray(x, y)
        if extra is not None and len(extra):
            from .slice3d import pick_on_ray
            k = pick_on_ray(np.asarray(extra) - self._offset, o - self._offset,
                            d, radius_px * 1.5, ps, pt, prefer="nearest")
            if k is not None:
                return np.asarray(extra[k], dtype=np.float64)
        if self._slice_local is None:
            return None
        from .slice3d import pick_on_ray
        k = pick_on_ray(self._slice_local, o - self._offset, d, radius_px,
                        ps, pt, prefer=prefer)
        if k is None:
            return None
        return self._slice_local[k].astype(np.float64) + self._offset

    def start_drawing(self, on_click, on_finish=None) -> bool:
        """Mode dessin : un clic gauche sans glisser appelle ``on_click(x, y)``
        (pixels VTK), un clic droit sans glisser ``on_finish()``. Glisser
        garde la navigation (rotation, zoom, déplacement)."""
        self.stop_drawing()
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        if iren is None:
            return False
        press = {}
        styles = {}

        # Le style d'interaction capte le relâchement du bouton (GrabFocus) :
        # on observe l'appui sur l'interacteur et la fin d'interaction
        # (rotation, zoom ou déplacement, même sans mouvement) sur le style.
        def end(_style, _evt):
            start = press.pop("btn", None)
            if start is None:
                return
            button, x0, y0 = start
            x, y = iren.GetEventPosition()
            if abs(x - x0) + abs(y - y0) > 4:
                return  # c'était un glisser : navigation
            if self.navcube is not None and \
                    self.navcube.region_at(x, y) is not None:
                return
            if button == "left":
                on_click(x, y)
            elif on_finish is not None:
                on_finish()

        def down(obj, evt):
            x, y = obj.GetEventPosition()
            button = "left" if evt.startswith("Left") else "right"
            if button == "left" and (obj.GetShiftKey() or obj.GetControlKey()):
                press.pop("btn", None)  # Maj / Ctrl + gauche : déplacement
                return
            press["btn"] = (button, x, y)
            style = obj.GetInteractorStyle()
            if style is not None and id(style) not in styles:
                styles[id(style)] = (style, style.AddObserver(
                    "EndInteractionEvent", end))

        self._draw_styles = styles
        for evt in ("LeftButtonPressEvent", "RightButtonPressEvent"):
            self._draw_tags.append(iren.AddObserver(evt, down, 10.0))
        return True

    @property
    def drawing(self) -> bool:
        return bool(self._draw_tags)

    def stop_drawing(self) -> None:
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        if iren is not None:
            for t in self._draw_tags:
                iren.RemoveObserver(t)
        for style, tag in getattr(self, "_draw_styles", {}).values():
            style.RemoveObserver(tag)
        self._draw_styles = {}
        self._draw_tags = []

    def set_sketch(self, points, closed: bool = False) -> None:
        """Entité en cours de saisie (jaune), mise à jour sans tout redessiner."""
        self.sketch = [np.asarray(p, dtype=np.float64) for p in points]
        self.sketch_closed = closed
        self._draw_sketch()
        self.plotter.render()

    def _draw_sketch(self) -> None:
        import pyvista as pv

        p = self.plotter
        for name in ("sketch_line", "sketch_pts"):
            p.remove_actor(name, reset_camera=False, render=False)
        if not self.sketch:
            return
        pts = (np.array(self.sketch) - self._offset).astype(np.float32)
        p.add_points(pts, color="#ffd400", point_size=10,
                     render_points_as_spheres=True, reset_camera=False,
                     pickable=False, name="sketch_pts")
        n = len(pts)
        if n >= 2:
            ids = list(range(n)) + ([0] if self.sketch_closed and n >= 3 else [])
            line = pv.PolyData(pts, lines=[len(ids)] + ids)
            p.add_mesh(line, color="#ffd400", line_width=3, reset_camera=False,
                       pickable=False, name="sketch_line")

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
        if self.slice is not None:
            m = np.zeros(len(xyz), dtype=bool)
            m[self.slice.indices] = True
            return m
        if self.mode != "full" and not self.ucs.is_world:
            return ucs_slice(xyz, self.ucs, self.mode, self.position[self.mode],
                             self.thickness)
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
        if self.slice is not None:
            idx = self.slice.indices
            return idx[:: max(1, int(np.ceil(len(idx) / n_max)))]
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
        if self.slice is not None:
            cut = self.slice.label()
        elif self.mode == "full":
            cut = "nuage complet"
        else:
            cut = (f"coupe {self.mode.upper()} = {self.position[self.mode]:.2f} m "
                   f"(ép. {self.thickness:.2f} m)")
        n = len(self.cloud)
        shown = self._shown
        txt = f"{_fmt(n)} points chargés"
        if self.cloud.step > 1:
            txt += f" (1 sur {self.cloud.step})"
        if self.mode != "full" or shown < n or self.slice is not None:
            txt += f", {_fmt(shown)} affichés"
        if not self.ucs.is_world:
            cut += f" — SCU : {self.ucs.name}"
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
        if len(idx) and self.slice is not None:
            sl = self.slice
            step = max(1, int(np.ceil(len(sl) / self.max_display_points)))
            poly = pv.PolyData(self._slice_local[::step])
            poly["Profondeur (m)"] = sl.depth[::step]
            dmax = sl.dmax if sl.dmax > sl.dmin else sl.dmin + 0.01
            p.add_mesh(poly, scalars="Profondeur (m)", cmap=self.slice_cmap,
                       clim=(sl.dmin, dmax), point_size=self.slice_point_size,
                       render_points_as_spheres=False,
                       scalar_bar_args={"title": "Profondeur (m)\n",
                                        "vertical": True, "fmt": "%.2f",
                                        "position_x": 0.9,
                                        "position_y": 0.05, "height": 0.4,
                                        "width": 0.04, "n_labels": 5,
                                        "title_font_size": 12,
                                        "label_font_size": 11,
                                        "color": ("white" if self._dark_bg()
                                                  else "black")})
        elif len(idx):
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
        if self.show_facades and self.slice is None:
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
            # Sur une tranche colorée par profondeur, entités en blanc.
            color = ("white" if self.slice is not None
                     else ENTITY_COLORS.get(e.kind, "white"))
            p.add_mesh(line, color=color, line_width=3, pickable=False)
        self._draw_sketch()
        if self.pick_markers:
            m = np.array(self.pick_markers) - self._offset
            p.add_points(m.astype(np.float32), color="#ffd400", point_size=14,
                         render_points_as_spheres=True, reset_camera=False,
                         pickable=False)
        if self.show_ucs_icon:
            self._add_ucs_icon()
        p.add_text(self.status_text(), position="upper_left", font_size=9,
                   color="white" if self._dark_bg() else "black",
                   name="status")
        if self._first_render:
            from .navcube import HOME_VIEW, set_camera_view

            p.reset_camera()
            set_camera_view(p.renderer, HOME_VIEW, self.ucs)
            # Sinon PyVista impose sa vue isométrique au premier affichage.
            p.camera_set = True
            self._first_render = False
        p.render()
        if self.on_change:
            self.on_change(self)

    def _add_ucs_icon(self) -> None:
        """Repère d'axes du SCU (X rouge, Y vert, Z bleu) posé à son origine,
        dimensionné à environ 8 % de l'emprise du nuage."""
        import vtk

        if self._ucs_icon is None:
            a = vtk.vtkAxesActor()
            a.SetShaftTypeToCylinder()
            a.SetCylinderRadius(0.02)
            a.SetConeRadius(0.08)
            for cap in (a.GetXAxisCaptionActor2D(), a.GetYAxisCaptionActor2D(),
                        a.GetZAxisCaptionActor2D()):
                cap.GetTextActor().SetTextScaleModeToNone()
                tp = cap.GetCaptionTextProperty()
                tp.SetFontSize(16)
                tp.BoldOn()
                tp.ItalicOff()
                tp.ShadowOff()
                tp.SetColor(1, 1, 1) if self._dark_bg() else tp.SetColor(0, 0, 0)
            a.PickableOff()
            self._ucs_icon = a
        lo, hi = self.cloud.bounds
        size = max(0.5, 0.08 * float(np.linalg.norm(hi - lo)))
        a = self._ucs_icon
        a.SetTotalLength(size, size, size)
        if self.ucs.is_world:
            o = lo.copy()  # SCG : icône au coin du nuage, comme en CAO
        else:
            o = self.ucs.origin
        m = np.eye(4)
        m[:3, :3] = self.ucs.axes.T
        m[:3, 3] = o - self._offset
        mat = vtk.vtkMatrix4x4()
        mat.DeepCopy(m.ravel())
        a.SetUserMatrix(mat)
        self.plotter.add_actor(a, name="ucs_icon", reset_camera=False,
                               pickable=False)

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
        from .navcube import HOME_VIEW
        p.add_key_event("h", lambda: self.set_view(HOME_VIEW))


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
    scene.enable_navcube()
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
