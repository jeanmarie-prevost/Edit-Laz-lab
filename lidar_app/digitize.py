"""Digitalisation vectorielle 2D sur un plan : élévation d'une façade (u/v)
ou plan de la coupe courante dans le SCU.

- clic gauche : ajouter un sommet
- clic droit ou Entrée : terminer l'entité en cours
- l / p : mode ligne / polygone
- Retour arrière : supprimer le dernier sommet
- Échap : abandonner l'entité en cours

Les entités sont converties en coordonnées 3D réelles (X, Y, Z) via le repère
du plan de travail (``ucs.WorkPlane``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import Entity, Facade
from .ucs import WorkPlane


def _as_plane(frame) -> WorkPlane:
    return frame if isinstance(frame, WorkPlane) else WorkPlane.from_facade(frame)


class DigitizerCore:
    """Logique de digitalisation, indépendante de l'interface (testable).

    ``frame`` est une ``Facade`` ou un ``WorkPlane``."""

    def __init__(self, frame: Facade | WorkPlane):
        self.plane = _as_plane(frame)
        self.mode = "polygon"  # ou 'line'
        self.current: list[tuple[float, float, float]] = []  # (u, v, profondeur)
        self.done: list[tuple[str, np.ndarray]] = []  # (kind, uvw)

    def set_mode(self, mode: str) -> None:
        if mode not in ("line", "polygon"):
            raise ValueError(mode)
        self.mode = mode

    def add_vertex(self, u: float, v: float, depth: float = 0.0) -> None:
        """Ajoute un sommet (u, v) ; ``depth`` décale le sommet
        perpendiculairement au plan (m, positif vers l'extérieur pour une
        façade : saillie ; négatif : retrait, par ex. un vitrage)."""
        self.current.append((float(u), float(v), float(depth)))

    def undo(self) -> None:
        if self.current:
            self.current.pop()
        elif self.done:
            kind, uv = self.done.pop()
            self.current = [tuple(p) for p in uv]
            self.mode = kind

    def cancel(self) -> None:
        self.current = []

    def finish(self) -> bool:
        """Termine l'entité courante. Renvoie False si elle est invalide
        (moins de 2 sommets pour une ligne, 3 pour un polygone)."""
        need = 2 if self.mode == "line" else 3
        if len(self.current) < need:
            return False
        self.done.append((self.mode, np.array(self.current)))
        self.current = []
        return True

    def entities(self) -> list[Entity]:
        out = []
        for kind, uvw in self.done:
            xyz = (self.plane.to_xyz(uvw[:, :2])
                   + uvw[:, 2:3] * self.plane.normal[None, :])
            props = dict(self.plane.properties)
            w = uvw[:, 2]
            if np.any(w != 0):
                if np.allclose(w, w[0]):
                    props["profondeur"] = round(float(w[0]), 3)
                else:
                    props["profondeur_min"] = round(float(w.min()), 3)
                    props["profondeur_max"] = round(float(w.max()), 3)
            out.append(Entity(kind, xyz, properties=props))
        return out


DISPLAY_MODES = [
    ("Points gris", "gray"),
    ("Points colorés par profondeur", "points"),
    ("Carte de relief (raster)", "raster"),
    ("Relief + ombrage", "shade"),
    ("Ombrage seul", "shade_only"),
]
DEPTH_MODES = [("Sur le plan (0)", "plane"), ("Profondeur fixe", "fixed"),
               ("Auto : points voisins (médiane)", "median"),
               ("Auto : le plus en avant", "front"),
               ("Auto : le plus en retrait", "back")]
RASTER_STATS = [("Surface avant (max)", "front"), ("Moyenne", "mean"),
                ("Fond (min)", "back")]
# Palettes : (libellé, nom matplotlib). Les valeurs basses de l'échelle
# (retrait) prennent le début de la palette.
PALETTES = [
    ("Arc-en-ciel : mur bleu, retrait vers le rouge", "jet_r"),
    ("Bleu / jaune / rouge : retrait bleu, saillie rouge", "RdYlBu_r"),
    ("Turbo : mur rouge, retrait vers le bleu", "turbo"),
    ("Viridis", "viridis"),
    ("Niveaux de gris : retrait sombre", "gray"),
]
DEPTH_CMAP = PALETTES[0][1]
ORTHO_MODES = [("Comme l'aperçu : points agrandis, sans trous", "filled"),
               ("Points bruts : 1 pixel par point", "points"),
               ("Carte remplie (mode d'affichage, ombrage)", "raster")]


def default_depth_range(depth: np.ndarray) -> tuple[float, float]:
    """Échelle de couleurs par défaut, arrondie au centimètre : du retrait
    le plus marqué (percentile 2) jusqu'à un peu devant le nu du mur
    (percentile 98, au moins +2 cm). Avec la palette arc-en-ciel, le mur est
    bleu et les retraits passent au cyan, vert, jaune puis rouge."""
    if depth is None or not len(depth):
        return -0.3, 0.02
    lo, hi = np.percentile(depth, [2, 98])
    lo = float(np.floor(min(lo, -0.05) * 100) / 100)
    hi = float(np.ceil(max(hi, 0.02) * 100) / 100)
    return lo, hi


def auto_resolution(uv: np.ndarray) -> float:
    """Résolution de carte de relief adaptée à la densité du nuage : environ
    1,5 fois l'espacement moyen des points, arrondie au centimètre."""
    if uv is None or len(uv) < 10:
        return 0.05
    area = float(np.prod(np.ptp(uv, axis=0)))
    spacing = np.sqrt(max(area, 1e-6) / len(uv))
    return float(np.clip(np.ceil(1.5 * spacing * 100) / 100, 0.01, 0.5))


def fine_resolution(uv: np.ndarray) -> float:
    """Résolution d'affichage fine : la moitié de l'espacement moyen des
    points (les cellules vides sont remplies depuis les points voisins),
    arrondie au millimètre, entre 2 mm et 10 cm."""
    spacing = auto_resolution(uv) / 1.5
    return float(np.clip(np.round(spacing / 2, 3), 0.002, 0.1))


def _dialog_class():
    """Construit la classe Qt à la demande (pas d'import Qt pour les tests)."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
    from matplotlib.figure import Figure
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                   QDialogButtonBox, QDoubleSpinBox,
                                   QFileDialog, QFormLayout, QGroupBox,
                                   QHBoxLayout, QInputDialog, QLabel,
                                   QMessageBox, QPushButton, QRadioButton,
                                   QScrollArea, QSpinBox, QVBoxLayout,
                                   QWidget)

    from . import relief

    def dspin(lo, hi, val, step, dec=2, suffix=" m"):
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        sp.setSuffix(suffix)
        sp.setKeyboardTracking(False)
        return sp

    class DigitizeDialog(QDialog):
        """Élévation 2D + digitalisation. Si ``depth`` est fourni (façade),
        les réglages de relief sont proposés : couleurs par profondeur,
        carte de relief, ombrage, coupe horizontale et profondeur de saisie."""

        def __init__(self, plane: WorkPlane, pts: np.ndarray, parent=None,
                     max_points: int = 1_000_000, depth: np.ndarray | None = None):
            super().__init__(parent)
            self.setWindowTitle(f"Digitalisation — {plane.title}")
            self.resize(1350, 820)
            self.core = DigitizerCore(plane)
            self.has_depth = depth is not None and len(depth) == len(pts)
            # Tous les points pour la carte de relief, un sous-échantillon
            # pour l'affichage en points (matplotlib).
            self.uv_all = plane.project(pts) if len(pts) else np.zeros((0, 2))
            self.depth_all = (np.asarray(depth, dtype=np.float64)
                              if self.has_depth else np.zeros(len(pts)))
            self._subsample(max_points)
            self._base_res = auto_resolution(self.uv_all)  # pas « naturel »
            self._export_res = None  # pas du relief pendant un export HD
            self._grid_cache = None  # dernière carte de relief calculée
            self._overlay = []
            self._last_depth = None

            fig = Figure(figsize=(10, 6), layout="constrained")
            self.fig = fig
            self.canvas = FigureCanvasQTAgg(fig)
            self.canvas.setFocusPolicy(Qt.StrongFocus)
            self.toolbar = NavigationToolbar2QT(self.canvas, self)

            self.rb_poly = QRadioButton("Polygone (p)")
            self.rb_line = QRadioButton("Ligne (l)")
            self.rb_poly.setChecked(True)
            self.rb_poly.toggled.connect(
                lambda on: on and self._set_mode("polygon"))
            self.rb_line.toggled.connect(lambda on: on and self._set_mode("line"))
            self.info = QLabel()
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)

            top = QHBoxLayout()
            top.addWidget(self.rb_poly)
            top.addWidget(self.rb_line)
            top.addStretch(1)
            top.addWidget(self.info)
            b = QPushButton("Image HD…")
            b.setToolTip("Enregistre la vue actuelle (zoom compris) en PNG, "
                         "PDF ou SVG à la résolution choisie (DPI)")
            b.clicked.connect(self.export_view_dialog)
            top.addWidget(b)
            center = QVBoxLayout()
            center.addLayout(top)
            center.addWidget(self.toolbar)
            center.addWidget(self.canvas, 1)
            hint = QLabel("Clic gauche : sommet · clic droit / Entrée : terminer · "
                          "Retour arrière : annuler · Échap : abandonner"
                          + (" · Maj+clic : placer la coupe horizontale"
                             if self.has_depth else ""))
            center.addWidget(hint)
            center.addWidget(buttons)

            lay = QHBoxLayout(self)
            if self.has_depth:
                panel = self._build_panel()
                scroll = QScrollArea()
                scroll.setWidget(panel)
                scroll.setWidgetResizable(True)
                scroll.setMinimumWidth(320)
                scroll.setMaximumWidth(380)
                lay.addWidget(scroll)
            lay.addLayout(center, 1)

            self.canvas.mpl_connect("button_press_event", self._on_click)
            self.canvas.mpl_connect("key_press_event", self._on_key)
            self._draw(full=True)

        # ------------------------------------------------------ panneau
        def _build_panel(self):
            w = QWidget()
            v = QVBoxLayout(w)
            d = self.depth_all
            lo, hi = default_depth_range(d)
            dmin = float(d.min()) if len(d) else -1.0
            dmax = float(d.max()) if len(d) else 1.0

            g = QGroupBox("Affichage du relief")
            f = QFormLayout(g)
            self.cb_display = QComboBox()
            for label, key in DISPLAY_MODES:
                self.cb_display.addItem(label, key)
            self.cb_display.setCurrentIndex(2)  # carte de relief
            f.addRow("Mode", self.cb_display)
            self.cb_cmap = QComboBox()
            for label, key in PALETTES:
                self.cb_cmap.addItem(label, key)
            f.addRow("Palette", self.cb_cmap)
            self.sp_dmin = dspin(-10, 10, lo, 0.01)
            self.sp_dmax = dspin(-10, 10, hi, 0.01)
            self.sp_dmin.setToolTip("Profondeur affichée en bleu foncé "
                                    "(négatif = en retrait du mur)")
            self.sp_dmax.setToolTip("Profondeur affichée en rouge foncé "
                                    "(positif = en saillie)")
            f.addRow("Échelle : retrait", self.sp_dmin)
            f.addRow("Échelle : saillie", self.sp_dmax)
            self.ck_clip = QCheckBox("Masquer ce qui sort de l'échelle")
            self.ck_clip.setToolTip("Pour isoler une couche : par ex. de "
                                    "−0,40 à −0,15 m pour ne voir que les "
                                    "vitrages en retrait.")
            f.addRow(self.ck_clip)
            self.sp_psize = dspin(0.1, 20, 1.0, 0.2, 1, " px")
            f.addRow("Taille des points", self.sp_psize)
            self.sp_res = dspin(0.002, 1.0, fine_resolution(self.uv_all),
                                0.005, 3)
            self.sp_res.setToolTip("Taille des cellules de la carte de relief. "
                                   "Plus petit = plus de détails mais plus de "
                                   "trous si le nuage est peu dense.")
            f.addRow("Résolution raster", self.sp_res)
            self.cb_stat = QComboBox()
            for label, key in RASTER_STATS:
                self.cb_stat.addItem(label, key)
            self.cb_stat.setToolTip("Valeur gardée par cellule : surface avant = "
                                    "ce qu'on voit de l'extérieur.")
            f.addRow("Valeur par cellule", self.cb_stat)
            self.sp_fill = dspin(0, 5, 1, 1, 0, " passe(s)")
            self.sp_fill.setToolTip("0 = pixels bruts, sans remplissage "
                                    "(chaque point visible tel quel)")
            f.addRow("Combler les trous", self.sp_fill)
            self.sp_exag = dspin(1, 100, 3, 1, 0, " ×")
            self.sp_exag.setToolTip("Exagération du relief pour l'ombrage : "
                                    "révèle les détails de quelques cm.")
            f.addRow("Exagération ombrage", self.sp_exag)
            self.sp_az = dspin(0, 360, 315, 15, 0, " °")
            f.addRow("Direction lumière", self.sp_az)
            v.addWidget(g)

            g = QGroupBox("Coupe horizontale (vue de dessus)")
            f = QFormLayout(g)
            self.ck_prof = QCheckBox("Afficher la coupe sous l'élévation")
            f.addRow(self.ck_prof)
            zmid = float(np.median(self.uv_all[:, 1])) if len(self.uv_all) else 0
            self.sp_pz = dspin(-1000, 10000, zmid, 0.1)
            self.sp_pz.setToolTip("Hauteur de la coupe (Maj+clic dans "
                                  "l'élévation pour la placer)")
            f.addRow("Hauteur Z", self.sp_pz)
            self.sp_pt = dspin(0.01, 2, 0.10, 0.02)
            f.addRow("Épaisseur", self.sp_pt)
            v.addWidget(g)

            g = QGroupBox("Profondeur des sommets saisis")
            f = QFormLayout(g)
            self.cb_zmode = QComboBox()
            for label, key in DEPTH_MODES:
                self.cb_zmode.addItem(label, key)
            self.cb_zmode.setToolTip(
                "Où placer les sommets perpendiculairement au mur. "
                "Auto : la profondeur est lue dans les points autour du clic.")
            f.addRow("Mode", self.cb_zmode)
            self.sp_zfix = dspin(-10, 10, 0.0, 0.01)
            self.sp_zfix.setToolTip("Négatif = en retrait (ex. −0,20 pour un "
                                    "vitrage à 20 cm du nu du mur)")
            f.addRow("Profondeur fixe", self.sp_zfix)
            self.sp_zrad = dspin(0.01, 1, 0.08, 0.01)
            f.addRow("Rayon de recherche", self.sp_zrad)
            v.addWidget(g)

            g = QGroupBox("Finesse et export haute résolution")
            f = QFormLayout(g)
            self.sp_maxpts = QSpinBox()
            self.sp_maxpts.setRange(50_000, 50_000_000)
            self.sp_maxpts.setSingleStep(500_000)
            self.sp_maxpts.setValue(len(self.uv))
            self.sp_maxpts.setGroupSeparatorShown(True)
            self.sp_maxpts.setKeyboardTracking(False)
            self.sp_maxpts.setToolTip("Points dessinés en mode points (la carte "
                                      "de relief utilise toujours tous les "
                                      "points). Plus = plus fin, plus lent.")
            self.sp_maxpts.valueChanged.connect(self._on_maxpts)
            f.addRow("Points affichés max.", self.sp_maxpts)
            self.cb_ortho = QComboBox()
            for label, key in ORTHO_MODES:
                self.cb_ortho.addItem(label, key)
            self.cb_ortho.setToolTip(
                "Comme l'aperçu : même palette et même échelle que la vue, "
                "chaque point agrandi pour boucher les vides entre points. "
                "Points bruts : 1 pixel par point (blanc entre les points si "
                "le nuage est moins dense que le pixel). Carte remplie : "
                "carte de relief interpolée, avec l'ombrage s'il est choisi.")
            f.addRow("Rendu orthoimage", self.cb_ortho)
            self.sp_ptpx = QSpinBox()
            self.sp_ptpx.setRange(0, 25)
            self.sp_ptpx.setValue(0)
            self.sp_ptpx.setSpecialValueText("auto")
            self.sp_ptpx.setSuffix(" px")
            self.sp_ptpx.setToolTip(
                "Taille d'un point dans l'orthoimage « comme l'aperçu ». "
                "Auto : deux fois l'espacement des points, en pixels. "
                "Augmenter s'il reste des trous, diminuer pour des bords "
                "plus nets.")
            f.addRow("Taille des points", self.sp_ptpx)
            self.ck_legend = QCheckBox("Exporter aussi la légende des couleurs")
            self.ck_legend.setChecked(True)
            f.addRow(self.ck_legend)
            self.ck_transp = QCheckBox("Fond transparent (sinon blanc)")
            self.ck_transp.setChecked(True)
            self.ck_transp.setToolTip("Pixels sans point transparents dans "
                                      "le TIFF ou le PNG (canal alpha)")
            f.addRow(self.ck_transp)
            self.sp_ortho_res = dspin(0.0005, 0.5, 0.001, 0.0005, 4)
            self.sp_ortho_res.setToolTip(
                "Taille d'un pixel de l'orthoimage. 0,001 m = 1 mm = 1000 "
                "pixels par mètre (image à l'échelle 1:1 à 25,4 DPI). Plus petit que l'espacement des points = trous "
                "(compensés par « Combler les trous »).")
            f.addRow("Pixel orthoimage", self.sp_ortho_res)
            b = QPushButton("Exporter l'orthoimage TIFF / PNG + calage…")
            b.setToolTip("Image de la façade entière, 1 pixel = la taille "
                         "choisie, avec fichier .pgw : à caler en fond dans "
                         "AutoCAD ou QGIS pour digitaliser finement.")
            b.clicked.connect(self.export_ortho_dialog)
            f.addRow(b)
            v.addWidget(g)

            lb = QLabel(f"{len(d):,} points dans la bande "
                        f"(profondeur {dmin:+.2f} à {dmax:+.2f} m)"
                        .replace(",", "\u202f"))
            lb.setWordWrap(True)
            v.addWidget(lb)
            v.addStretch(1)

            for wdg in (self.sp_dmin, self.sp_dmax, self.sp_psize, self.sp_res,
                        self.sp_fill, self.sp_exag, self.sp_az, self.sp_pz,
                        self.sp_pt):
                wdg.valueChanged.connect(lambda *_: self._draw())
            for wdg in (self.cb_display, self.cb_stat, self.cb_cmap):
                wdg.currentIndexChanged.connect(lambda *_: self._draw())
            self.ck_clip.toggled.connect(lambda *_: self._draw())
            self.ck_prof.toggled.connect(lambda *_: self._draw())
            return w

        # ------------------------------------------------------ finesse
        def _subsample(self, max_points: int):
            step = max(1, int(np.ceil(len(self.uv_all) / max(1, max_points))))
            self.uv = self.uv_all[::step]
            self.depth = self.depth_all[::step]

        def _on_maxpts(self, n):
            self._subsample(int(n))
            self._draw()

        # ------------------------------------------------------ export
        def export_view(self, path, dpi: int = 300,
                        width_px: int | None = 6000) -> str:
            """Enregistre la vue courante (zoom compris) avec ``width_px``
            pixels de large à ``dpi``, quelle que soit la taille de la
            fenêtre à l'écran (même proportions). ``width_px=None`` : taille
            de la fenêtre. Le relief est recalculé pour l'image : une cellule
            de carte ne couvre pas plus d'un pixel de l'image (dans la
            limite de la résolution raster minimale, 2 mm)."""
            fig = self.fig
            size = fig.get_size_inches().copy()
            target = size
            if width_px:
                target = size * (width_px / dpi) / size[0]
            res0 = self._export_res
            try:
                fig.set_size_inches(target, forward=False)
                if width_px and self._mode() not in ("gray", "points"):
                    x0, x1 = self.ax.get_xlim()
                    bbox = self.ax.get_window_extent()
                    px = max(1.0, bbox.width * dpi / fig.dpi)
                    self._export_res = max(0.002, abs(x1 - x0) / px)
                    self._draw()
                fig.savefig(str(path), dpi=dpi)
            finally:
                self._export_res = res0
                fig.set_size_inches(size, forward=False)
                self._draw()
            return str(path)

        def export_view_dialog(self):
            w, h = self.fig.get_size_inches()
            width, ok = QInputDialog.getInt(
                self, "Image HD",
                "Largeur de l'image (pixels) :\n"
                f"(hauteur ≈ {int(h / w * 6000)} px pour 6000 px de large)",
                6000, 500, 30000, 500)
            if not ok:
                return
            dpi, ok = QInputDialog.getInt(
                self, "Image HD", "Résolution (DPI, taille des textes) :",
                300, 72, 1200, 50)
            if not ok:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Enregistrer la vue", "facade.png",
                "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
            if not path:
                return
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.export_view(path, dpi, width)
            finally:
                QApplication.restoreOverrideCursor()
            QMessageBox.information(
                self, "Image HD", f"Enregistré : {path}\n"
                f"{width} × {int(width * h / w)} pixels à {dpi} DPI")

        def orthoimage(self, res: float | None = None,
                       mode: str | None = None):
            """Orthoimage de la façade (image, étendue, pixel). ``mode`` :
            ``'filled'`` (comme l'aperçu : points agrandis), ``'points'``
            (un pixel par point) ou ``'raster'`` (carte remplie selon le mode
            d'affichage) ; par défaut, le choix du panneau."""
            res = float(res or self.sp_ortho_res.value())
            m = self._clip_mask(self.depth_all)
            mode = mode or self.cb_ortho.currentData()
            if mode in ("points", "filled"):
                stat = "back" if self.cb_stat.currentData() == "back" else "front"
                uv = self.uv_all[m]
                bg = None if self.ck_transp.isChecked() else (255, 255, 255)
                args = (uv, self.depth_all[m], res, self.sp_dmin.value(),
                        self.sp_dmax.value(), self._cmap(), stat, bg)
                if mode == "filled":
                    rgb, ext, px = relief.splat_filled(
                        *args, point_px=self.sp_ptpx.value() or None)
                else:
                    rgb, ext = relief.splat_points(*args)
                    px = 1
                self._last_point_px = px
                return rgb, ext, res
            # Pixel plus fin que le nuage : les pixels sans point prennent la
            # valeur de la carte au pas de la densité (pas de criblage).
            grid, ext = relief.depth_grid_fine(
                self.uv_all[m], self.depth_all[m], res,
                self._base_res, self.cb_stat.currentData(),
                int(self.sp_fill.value()))
            res = (ext[1] - ext[0]) / grid.shape[1]  # garde-fou mémoire
            mode = self._mode()
            if mode not in ("raster", "shade", "shade_only"):
                mode = "raster"
            shade = None
            if mode in ("shade", "shade_only"):
                shade = relief.hillshade(grid, res, self.sp_az.value(), 45.0,
                                         self.sp_exag.value())
            rgba = relief.relief_rgba(grid, self.sp_dmin.value(),
                                      self.sp_dmax.value(), self._cmap(), shade,
                                      color=mode != "shade_only")
            return rgba, ext, res

        def export_ortho(self, path, res: float | None = None,
                         mode: str | None = None) -> list[str]:
            rgba, ext, res = self.orthoimage(res, mode)
            return relief.write_orthoimage(path, rgba, ext, res)

        def export_ortho_dialog(self):
            path, filt = QFileDialog.getSaveFileName(
                self, "Exporter l'orthoimage", "facade_relief.tif",
                "TIFF + calage (*.tif);;PNG + calage (*.png)")
            if not path:
                return
            if not path.lower().endswith((".tif", ".tiff", ".png")):
                path += ".png" if "PNG" in filt else ".tif"
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                rgba, ext, res = self.orthoimage()
                files = relief.write_orthoimage(path, rgba, ext, res)
                h, w = rgba.shape[:2]
                del rgba
                if self.ck_legend.isChecked():
                    files.append(relief.write_legend(
                        str(Path(files[0]).with_suffix("")) + "_legende.png",
                        self.sp_dmin.value(), self.sp_dmax.value(),
                        self._cmap()))
            except (ValueError, MemoryError) as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(self, "Orthoimage", str(exc))
                return
            finally:
                QApplication.restoreOverrideCursor()
            dpi = 0.0254 / res
            QMessageBox.information(
                self, "Orthoimage",
                f"{w} × {h} pixels, 1 pixel = {res * 1000:g} mm "
                f"({dpi:.1f} DPI = échelle 1:1) :\n" + "\n".join(files) +
                "\n\nCoordonnées du calage : u le long de la façade (X) et "
                "Z (Y), en mètres, comme dans cette fenêtre.")

        # ------------------------------------------------------ saisie
        def _set_mode(self, mode):
            self.core.set_mode(mode)
            self._draw_overlay()

        def vertex_depth(self, u: float, v: float) -> float:
            """Profondeur à donner au sommet cliqué selon le mode choisi."""
            if not self.has_depth:
                return 0.0
            mode = self.cb_zmode.currentData()
            if mode == "plane":
                return 0.0
            if mode == "fixed":
                return float(self.sp_zfix.value())
            got = relief.depth_at(self.uv_all, self.depth_all, u, v,
                                  self.sp_zrad.value(), mode)
            return 0.0 if got is None else got

        def _on_click(self, ev):
            if self.toolbar.mode:
                return  # zoom/déplacement actif dans la barre d'outils
            if ev.inaxes is not self.ax:
                return
            if self.has_depth and ev.key == "shift" and ev.button == 1:
                self.sp_pz.setValue(ev.ydata)
                if not self.ck_prof.isChecked():
                    self.ck_prof.setChecked(True)
                return
            if ev.button == 1:
                w = self.vertex_depth(ev.xdata, ev.ydata)
                self._last_depth = w
                self.core.add_vertex(ev.xdata, ev.ydata, w)
            elif ev.button == 3:
                self.core.finish()
            self._draw_overlay()

        def _on_key(self, ev):
            k = ev.key
            if k == "enter":
                self.core.finish()
            elif k == "l":
                self.rb_line.setChecked(True)
            elif k == "p":
                self.rb_poly.setChecked(True)
            elif k == "backspace":
                self.core.undo()
            elif k == "escape":
                self.core.cancel()
            self._draw_overlay()

        def keyPressEvent(self, ev):  # Entrée/Échap ne ferment pas le dialogue
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
                return
            super().keyPressEvent(ev)

        # ------------------------------------------------------ dessin
        def _mode(self):
            return self.cb_display.currentData() if self.has_depth else "gray"

        def _cmap(self):
            return self.cb_cmap.currentData() if self.has_depth else DEPTH_CMAP

        def _norm(self):
            from matplotlib.colors import Normalize
            lo, hi = self.sp_dmin.value(), self.sp_dmax.value()
            if hi <= lo:
                hi = lo + 0.01
            return Normalize(lo, hi)

        def _clip_mask(self, depth):
            if not (self.has_depth and self.ck_clip.isChecked()):
                return np.ones(len(depth), dtype=bool)
            return ((depth >= self.sp_dmin.value())
                    & (depth <= self.sp_dmax.value()))

        def _draw(self, full=False):
            """Redessine le fond (points / relief) puis les entités."""
            old = getattr(self, "ax", None)
            xlim = ylim = None
            if old is not None and not full:
                xlim, ylim = old.get_xlim(), old.get_ylim()
            fig = self.fig
            fig.clear()
            profile = self.has_depth and self.ck_prof.isChecked()
            if profile:
                gs = fig.add_gridspec(2, 1, height_ratios=[3, 1])
                self.ax = fig.add_subplot(gs[0])
                self.ax_prof = fig.add_subplot(gs[1], sharex=self.ax)
            else:
                self.ax = fig.add_subplot(111)
                self.ax_prof = None
            ax = self.ax
            mode = self._mode()
            mappable = None
            if mode == "gray":
                ps = self.sp_psize.value() if self.has_depth else 1.0
                ax.scatter(self.uv[:, 0], self.uv[:, 1], s=0.3 * ps, c="0.4",
                           lw=0, rasterized=True)
            elif mode == "points":
                m = self._clip_mask(self.depth)
                order = np.argsort(self.depth[m])  # saillies dessinées dessus
                uv, d = self.uv[m][order], self.depth[m][order]
                mappable = ax.scatter(uv[:, 0], uv[:, 1],
                                      s=0.5 * self.sp_psize.value(), c=d,
                                      cmap=self._cmap(), norm=self._norm(),
                                      lw=0, rasterized=True)
            else:
                m = self._clip_mask(self.depth_all)
                res = self.sp_res.value()
                if self._export_res:
                    res = min(res, self._export_res)
                key = (res, self.cb_stat.currentData(),
                       int(self.sp_fill.value()), self.ck_clip.isChecked(),
                       self.sp_dmin.value(), self.sp_dmax.value())
                if key[3] is False:
                    key = key[:4]  # l'échelle ne change pas la grille
                if self._grid_cache and self._grid_cache[0] == key:
                    grid, ext = self._grid_cache[1]
                else:
                    grid, ext = relief.depth_grid_fine(
                        self.uv_all[m], self.depth_all[m], res,
                        self._base_res, self.cb_stat.currentData(),
                        int(self.sp_fill.value()))
                    self._grid_cache = (key, (grid, ext))
                res = (ext[1] - ext[0]) / grid.shape[1]
                if mode in ("shade", "shade_only"):
                    sh = relief.hillshade(grid, res, self.sp_az.value(),
                                          45.0, self.sp_exag.value())
                    ax.imshow(sh, origin="lower", extent=ext, cmap="gray",
                              vmin=0, vmax=1, interpolation="antialiased")
                if mode != "shade_only":
                    mappable = ax.imshow(
                        grid, origin="lower", extent=ext, cmap=self._cmap(),
                        norm=self._norm(), interpolation="antialiased",
                        alpha=0.55 if mode == "shade" else 1.0)
            if mappable is not None:
                cb = fig.colorbar(mappable, ax=[a for a in (ax, self.ax_prof)
                                                if a is not None],
                                  fraction=0.03, pad=0.01, shrink=0.9)
                cb.set_label("profondeur (m) : − retrait / + saillie",
                             fontsize=9)
                cb.ax.tick_params(labelsize=8)
            # Avec la coupe, l'élévation garde la largeur de la coupe
            # (axes u partagés) : l'échelle 1:1 joue alors sur les limites.
            ax.set_aspect("equal", adjustable="datalim" if profile else "box")
            ax.set_ylabel(self.core.plane.labels[1])
            if profile:
                self._draw_profile()
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(self.core.plane.labels[0])
            for a in (ax, self.ax_prof):
                if a is not None:
                    a.tick_params(labelsize=8)
                    a.xaxis.label.set_size(9)
                    a.yaxis.label.set_size(9)
            if xlim is not None:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            self._overlay = []
            self._draw_overlay()

        def _draw_profile(self):
            axp = self.ax_prof
            m = relief.slice_mask(self.uv_all[:, 1], self.sp_pz.value(),
                                  self.sp_pt.value())
            uv, d = self.uv_all[m], self.depth_all[m]
            if len(uv) > 200_000:
                k = int(np.ceil(len(uv) / 200_000))
                uv, d = uv[::k], d[::k]
            axp.axhline(0, color="0.6", lw=0.8, ls="--", zorder=0)
            axp.scatter(uv[:, 0], d, s=3.0 * self.sp_psize.value(), c=d,
                        cmap=self._cmap(), norm=self._norm(), lw=0.2,
                        edgecolors="0.3", rasterized=True)
            axp.set_ylabel("profondeur (m)")
            axp.set_xlabel(self.core.plane.labels[0])
            lo, hi = self.sp_dmin.value(), self.sp_dmax.value()
            pad = 0.1 * max(hi - lo, 0.05)
            axp.set_ylim(min(lo, d.min() if len(d) else lo) - pad,
                         max(hi, d.max() if len(d) else hi) + pad)
            axp.set_title(f"Coupe horizontale à Z = {self.sp_pz.value():.2f} m "
                          "(haut = extérieur)", fontsize=9, loc="left")
            axp.grid(alpha=0.3)

        def _draw_overlay(self):
            """Entités et repères, sans redessiner le fond (rapide)."""
            for a in self._overlay:
                a.remove()
            self._overlay = []
            ax = self.ax
            add = self._overlay.append
            if self.ax_prof is not None:
                add(ax.axhline(self.sp_pz.value(), color="magenta", lw=1,
                               ls="--"))
            for kind, uvw in self.core.done:
                ring = np.vstack([uvw, uvw[:1]]) if kind == "polygon" else uvw
                add(ax.plot(ring[:, 0], ring[:, 1],
                            "b-" if kind == "polygon" else "r-", lw=2)[0])
            if self.core.current:
                c = np.array(self.core.current)
                add(ax.plot(c[:, 0], c[:, 1], "o--", color="orange", lw=1.5,
                            ms=4)[0])
            mode = "polygone" if self.core.mode == "polygon" else "ligne"
            txt = f"Mode : {mode} — {len(self.core.done)} entité(s)"
            if self.has_depth and self._last_depth is not None:
                txt += f" — dernier sommet à {self._last_depth:+.3f} m"
            self.info.setText(txt)
            self.canvas.draw_idle()

        def entities(self) -> list[Entity]:
            self.core.finish()  # termine une entité en cours si elle est valide
            return self.core.entities()

    return DigitizeDialog


def facade_band(facade: Facade, xyz: np.ndarray, front: float = 0.3,
                back: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Points du nuage complet dans la bande de profondeur de la façade et
    leur profondeur (m, + = saillie, − = retrait)."""
    from .relief import facade_band_indices, facade_depth
    idx = facade_band_indices(xyz, facade, front, back)
    pts = xyz[idx]
    return pts, facade_depth(pts, facade)


def digitize_facade(facade: Facade, xyz: np.ndarray, parent=None,
                    front: float = 0.3, back: float = 0.5) -> list[Entity]:
    """Ouvre la fenêtre de digitalisation (modale) et renvoie les entités 3D
    digitalisées, ou une liste vide si l'utilisateur annule.

    Les points affichés sont ceux du nuage complet situés entre ``back`` m
    derrière et ``front`` m devant le plan de la façade (et non plus les seuls
    points du plan RANSAC) : retraits de fenêtres, vitrages, petits bois et
    modénature restent visibles et colorés par profondeur."""
    plane = WorkPlane.from_facade(facade)
    plane.title = facade.label()
    pts, depth = facade_band(facade, xyz, front, back)
    return digitize_plane(plane, pts, parent, depth=depth)


def digitize_plane(plane: WorkPlane, pts: np.ndarray, parent=None,
                   depth: np.ndarray | None = None) -> list[Entity]:
    """Digitalisation sur un plan quelconque (par ex. la coupe courante dans
    le SCU) à partir des points ``pts`` (SCG) projetés sur ce plan.
    ``depth`` (optionnel) : profondeur de chaque point, pour l'affichage en
    relief et la saisie à une profondeur donnée."""
    dlg = _dialog_class()(plane, pts, parent, depth=depth)
    if dlg.exec():
        return dlg.entities()
    return []
