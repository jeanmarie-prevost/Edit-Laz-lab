"""Cube de navigation cliquable (à la manière des logiciels de CAO).

Le cube est dessiné dans un petit renderer VTK superposé au coin supérieur
droit de la vue 3D. Il suit l'orientation de la caméra et celle du SCU
courant. Chaque face, arête ou coin est cliquable :

- face : vue orthogonale (Dessus, Avant, Droite...) ;
- arête : vue à 45° entre deux faces ;
- coin : vue isométrique.

Les 26 zones sont repérées par un vecteur (i, j, k) à composantes dans
{-1, 0, 1}, exprimé dans le SCU : (0, 0, 1) = Dessus, (0, -1, 0) = Avant,
(-1, -1, 1) = ISO Sud-Ouest (vue « Accueil »).
"""
from __future__ import annotations

import itertools

import numpy as np

from .ucs import UCS

# Vues nommées (vecteur dans le SCU, du centre vers l'observateur).
STANDARD_VIEWS = {
    "Dessus": (0, 0, 1),
    "Dessous": (0, 0, -1),
    "Avant": (0, -1, 0),
    "Arrière": (0, 1, 0),
    "Gauche": (-1, 0, 0),
    "Droite": (1, 0, 0),
    "ISO Sud-Ouest": (-1, -1, 1),
    "ISO Sud-Est": (1, -1, 1),
    "ISO Nord-Est": (1, 1, 1),
    "ISO Nord-Ouest": (-1, 1, 1),
}
HOME_VIEW = (-1, -1, 1)

# Textes des faces : vtkVectorText ne connaît que l'ASCII (pas d'accents).
FACE_LABELS = {
    (0, 0, 1): "HAUT", (0, 0, -1): "BAS",
    (0, -1, 0): "AVANT", (0, 1, 0): "ARRIERE",
    (-1, 0, 0): "GAUCHE", (1, 0, 0): "DROITE",
}

FACE_COLOR = (225, 228, 235)
BORDER_COLOR = (195, 200, 210)
HOVER_COLOR = (110, 170, 240)

REGIONS = [r for r in itertools.product((-1, 0, 1), repeat=3) if any(r)]


def region_name(region) -> str:
    """Nom lisible d'une zone du cube (pour la barre d'état)."""
    r = tuple(int(v) for v in region)
    for name, v in STANDARD_VIEWS.items():
        if v == r:
            return name
    parts = []
    names = {(0, 1): "Droite", (0, -1): "Gauche", (1, 1): "Arrière",
             (1, -1): "Avant", (2, 1): "Dessus", (2, -1): "Dessous"}
    for k in (2, 1, 0):
        if r[k]:
            parts.append(names[(k, r[k])])
    return " / ".join(parts)


def view_vectors(region, ucs: UCS | None = None):
    """Direction (centre → observateur) et vecteur « haut » de la caméra,
    dans le SCG, pour une zone du cube exprimée dans le SCU."""
    ucs = ucs or UCS.world()
    n = np.asarray(region, dtype=np.float64)
    n /= np.linalg.norm(n)
    d = ucs.dir_to_world(n)
    if abs(n[2]) > 0.999:          # Dessus / Dessous : Y du SCU vers le haut
        up = ucs.y.copy()
    else:
        up = ucs.z.copy()
    return d, up


def set_camera_view(renderer, region, ucs: UCS | None = None,
                    fit: bool = True) -> None:
    """Oriente la caméra d'un renderer VTK selon une zone du cube."""
    d, up = view_vectors(region, ucs)
    cam = renderer.GetActiveCamera()
    focal = np.array(cam.GetFocalPoint())
    dist = cam.GetDistance() or 1.0
    cam.SetFocalPoint(*focal)
    cam.SetPosition(*(focal + d * dist))
    cam.SetViewUp(*up)
    cam.OrthogonalizeViewUp()
    if fit:
        renderer.ResetCamera()
    renderer.ResetCameraClippingRange()


def _cube_polydata(border: float = 0.22):
    """Cube [-1, 1]³ découpé en 6 × 9 quadrilatères. Renvoie le polydata
    VTK et, pour chaque cellule, l'indice de sa zone dans ``REGIONS``."""
    import vtk

    cuts = [-1.0, -1.0 + 2 * border, 1.0 - 2 * border, 1.0]
    pts = vtk.vtkPoints()
    polys = vtk.vtkCellArray()
    cell_region = []
    for a in range(3):
        b, c = [k for k in range(3) if k != a]
        for s in (-1, 1):
            for i, j in itertools.product(range(3), repeat=2):
                r = [0, 0, 0]
                r[a], r[b], r[c] = s, i - 1, j - 1
                quad = []
                for ui, vj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                    p = [0.0, 0.0, 0.0]
                    p[a], p[b], p[c] = float(s), cuts[ui], cuts[vj]
                    quad.append(pts.InsertNextPoint(p))
                e_b, e_c = np.eye(3)[b], np.eye(3)[c]
                if np.dot(np.cross(e_b, e_c), np.eye(3)[a] * s) < 0:
                    quad.reverse()  # normales vers l'extérieur
                polys.InsertNextCell(4, quad)
                cell_region.append(REGIONS.index(tuple(r)))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(polys)
    return poly, np.array(cell_region)


def _label_actor(text: str, region):
    """Texte vectoriel posé à plat sur une face, lisible quand on regarde
    cette face avec le « haut » standard de ``view_vectors``."""
    import vtk

    src = vtk.vtkVectorText()
    src.SetText(text)
    src.Update()
    x0, x1, y0, y1, _, _ = src.GetOutput().GetBounds()
    w, h = x1 - x0, y1 - y0
    scale = min(1.25 / w, 0.42 / h)
    n = np.asarray(region, dtype=np.float64)
    d, up = view_vectors(region)
    right = np.cross(up, d)
    t = vtk.vtkTransform()
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = right, up, n
    m[:3, 3] = n * 1.005
    t.SetMatrix(m.ravel())
    t.Scale(scale, scale, scale)
    t.Translate(-(x0 + w / 2), -(y0 + h / 2), 0)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetInputConnection(src.GetOutputPort())
    f.SetTransform(t)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(f.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.15, 0.17, 0.22)
    actor.GetProperty().LightingOff()
    actor.PickableOff()
    return actor


class NavCube:
    """Cube de navigation attaché à un ``pyvista.Plotter``.

    ``on_view(region)`` est appelé après chaque changement de vue par clic,
    ``on_hover(nom ou None)`` quand la zone survolée change.
    """

    def __init__(self, plotter, size: float = 0.17, ucs: UCS | None = None):
        import vtk

        self.plotter = plotter
        self.ucs = ucs or UCS.world()
        self.on_view = None
        self.on_hover = None
        self._hover = None
        self._tags = []
        self.fit_on_click = True

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetViewport(1.0 - size, 1.0 - size * 1.33, 1.0, 1.0)
        self.renderer.SetLayer(1)
        self.renderer.InteractiveOff()  # la souris pilote la vue principale
        cam = self.renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetParallelScale(1.9)

        poly, self.cell_region = _cube_polydata()
        self._colors = vtk.vtkUnsignedCharArray()
        self._colors.SetNumberOfComponents(3)
        self._colors.SetName("couleurs")
        for k in range(len(self.cell_region)):
            self._colors.InsertNextTuple3(*self._base_color(k))
        poly.GetCellData().SetScalars(self._colors)
        self._poly = poly
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetColorModeToDirectScalars()
        self.cube = vtk.vtkActor()
        self.cube.SetMapper(mapper)
        p = self.cube.GetProperty()
        p.SetAmbient(0.55)
        p.SetDiffuse(0.5)
        p.SetSpecular(0.0)

        outline = vtk.vtkOutlineSource()
        outline.SetBounds(-1, 1, -1, 1, -1, 1)
        om = vtk.vtkPolyDataMapper()
        om.SetInputConnection(outline.GetOutputPort())
        self.outline = vtk.vtkActor()
        self.outline.SetMapper(om)
        self.outline.GetProperty().SetColor(0.35, 0.38, 0.45)
        self.outline.GetProperty().SetLineWidth(1.5)
        self.outline.GetProperty().LightingOff()
        self.outline.PickableOff()

        self.labels = [_label_actor(t, r) for r, t in FACE_LABELS.items()]
        self._assembly = [self.cube, self.outline, *self.labels]
        for a in self._assembly:
            self.renderer.AddActor(a)

        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()
        self.picker.AddPickList(self.cube)

        rw = plotter.ren_win
        rw.SetNumberOfLayers(max(2, rw.GetNumberOfLayers()))
        rw.AddRenderer(self.renderer)
        self._main_tag = plotter.renderer.AddObserver(
            "StartEvent", lambda *_: self.sync_camera())
        self.set_ucs(self.ucs)
        self._bind_mouse()

    # ---------------------------------------------------------------- état
    def _base_color(self, cell: int):
        r = REGIONS[self.cell_region[cell]]
        return FACE_COLOR if sum(map(abs, r)) == 1 else BORDER_COLOR

    def set_ucs(self, ucs: UCS) -> None:
        """Oriente le cube selon les axes du SCU (comme dans les logiciels de
        CAO, les vues du cube sont relatives au SCU courant)."""
        import vtk

        self.ucs = ucs
        m = np.eye(4)
        m[:3, :3] = ucs.axes.T
        mat = vtk.vtkMatrix4x4()
        mat.DeepCopy(m.ravel())
        for a in self._assembly:
            a.SetUserMatrix(mat)

    def set_visible(self, on: bool) -> None:
        self.renderer.SetDraw(bool(on))

    @property
    def visible(self) -> bool:
        return bool(self.renderer.GetDraw())

    def sync_camera(self) -> None:
        """Recopie l'orientation de la caméra principale sur celle du cube."""
        main = self.plotter.renderer.GetActiveCamera()
        dop = np.array(main.GetDirectionOfProjection())
        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(0, 0, 0)
        cam.SetPosition(*(-dop * 8.0))
        cam.SetViewUp(*main.GetViewUp())
        self.renderer.ResetCameraClippingRange(-2, 2, -2, 2, -2, 2)

    # --------------------------------------------------------------- souris
    def region_at(self, x: int, y: int):
        """Zone du cube sous le pixel (x, y) de la fenêtre, ou None."""
        if not self.visible or not self.renderer.IsInViewport(x, y):
            return None
        self.sync_camera()
        if self.picker.Pick(x, y, 0, self.renderer) and \
                self.picker.GetActor() is self.cube:
            cid = self.picker.GetCellId()
            if 0 <= cid < len(self.cell_region):
                return REGIONS[self.cell_region[cid]]
        return None

    def apply_view(self, region) -> None:
        set_camera_view(self.plotter.renderer, region, self.ucs,
                        fit=self.fit_on_click)
        self.plotter.camera_set = True
        self.plotter.render()
        if self.on_view:
            self.on_view(tuple(region))

    def _highlight(self, region) -> None:
        if region == self._hover:
            return
        self._hover = region
        for k, ri in enumerate(self.cell_region):
            col = HOVER_COLOR if region is not None and REGIONS[ri] == region \
                else self._base_color(k)
            self._colors.SetTuple3(k, *col)
        self._colors.Modified()
        self._poly.Modified()
        if self.on_hover:
            self.on_hover(region_name(region) if region else None)
        self.plotter.render()

    def _iren(self):
        iren = getattr(self.plotter, "iren", None)
        return getattr(iren, "interactor", None) if iren is not None else None

    def _bind_mouse(self) -> None:
        iren = self._iren()
        if iren is None:  # rendu hors écran : pas de souris
            return

        def press(obj, _evt):
            x, y = obj.GetEventPosition()
            region = self.region_at(x, y)
            if region is not None:
                # Empêche la rotation par le style d'interaction.
                obj.GetCommand(self._press_tag).SetAbortFlag(1)
                self.apply_view(region)

        def move(obj, _evt):
            x, y = obj.GetEventPosition()
            if self.renderer.IsInViewport(x, y) or self._hover is not None:
                # Pas de survol pendant une rotation (bouton enfoncé).
                style = obj.GetInteractorStyle()
                if style is not None and getattr(style, "GetState", None) \
                        and style.GetState() != 0:
                    return
                self._highlight(self.region_at(x, y))

        self._press_tag = iren.AddObserver("LeftButtonPressEvent", press, 10.0)
        self._move_tag = iren.AddObserver("MouseMoveEvent", move, 10.0)
        self._tags = [self._press_tag, self._move_tag]

    def close(self) -> None:
        iren = self._iren()
        if iren is not None:
            for t in self._tags:
                iren.RemoveObserver(t)
        self.plotter.renderer.RemoveObserver(self._main_tag)
        self.plotter.ren_win.RemoveRenderer(self.renderer)
