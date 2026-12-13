"""Fenêtre principale Qt : vue 3D (pyvistaqt) + panneau de contrôle."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QMainWindow, QMessageBox, QProgressDialog,
                               QPushButton,
                               QScrollArea, QSpinBox, QSplitter, QVBoxLayout,
                               QWidget)
from pyvistaqt import QtInteractor

from . import dxf_io
from .core import (auto_step, detect_facades, facade_entities,
                   load_point_cloud, point_count, read_geojson, save_slice_laz,
                   write_geojson)
from .digitize import PALETTES, digitize_facade, digitize_plane
from .navcube import HOME_VIEW, STANDARD_VIEWS
from .slice3d import (DEPTH_RULES, LAYER_PRESETS, SNAP_RULES, FacadeSlice,
                      SliceDigitizer)
from .ucs import UCS, WorkPlane
from .viewer import LidarScene

CUT_MODES = [("Nuage complet", "full"), ("Horizontale (Z SCU)", "z"),
             ("Verticale X SCU = const", "x"), ("Verticale Y SCU = const", "y")]
PICK_PROMPTS = ["SCU 3 points : cliquez l'origine dans la vue 3D (Échap : annuler)",
                "SCU 3 points : cliquez un point sur l'axe X positif",
                "SCU 3 points : cliquez un point du plan XY, côté Y positif"]


class UcsDialog(QDialog):
    """Saisie numérique d'un SCU : origine + rotation autour de Z."""

    def __init__(self, ucs: UCS, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SCU : origine et rotation")
        form = QFormLayout(self)
        self.sp = []
        for k, axis in enumerate("XYZ"):
            sp = QDoubleSpinBox()
            sp.setRange(-1e8, 1e8)
            sp.setDecimals(3)
            sp.setSuffix(" m")
            sp.setValue(float(ucs.origin[k]))
            form.addRow(f"Origine {axis}", sp)
            self.sp.append(sp)
        import math
        self.sp_rot = QDoubleSpinBox()
        self.sp_rot.setRange(-360, 360)
        self.sp_rot.setDecimals(3)
        self.sp_rot.setSuffix(" °")
        self.sp_rot.setValue(math.degrees(math.atan2(ucs.x[1], ucs.x[0])))
        self.sp_rot.setToolTip("Rotation autour de Z, sens trigonométrique, "
                               "0 = axe X vers l'Est")
        form.addRow("Rotation Z", self.sp_rot)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def ucs(self) -> UCS:
        o = [sp.value() for sp in self.sp]
        return UCS.from_rotation(o, self.sp_rot.value())


class _Busy:
    """Curseur d'attente pendant un traitement long."""

    def __enter__(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()

    def __exit__(self, *exc):
        QApplication.restoreOverrideCursor()


class MainWindow(QMainWindow):
    def __init__(self, initial_file: str | None = None):
        super().__init__()
        self.setWindowTitle("Lidar Façades")
        self.resize(1400, 900)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1e1e28")
        self.scene = LidarScene(self.plotter)
        self.scene.on_change = self._sync_from_scene
        cube = self.scene.enable_navcube()
        cube.on_hover = lambda name: self.statusBar().showMessage(
            f"Vue : {name}" if name else self.scene.status_text())
        self.digitized = []  # entités digitalisées / importées
        self.slice_dig: SliceDigitizer | None = None  # saisie dans la tranche
        self._syncing = False

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.plotter.interactor)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._build_panel())
        scroll.setMinimumWidth(340)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        self.setCentralWidget(splitter)
        self._build_actions()
        self.statusBar().showMessage("Ouvrez un fichier LAS/LAZ (Ctrl+O)")
        self._set_enabled(False)
        if initial_file:
            self.open_file(initial_file)

    # ------------------------------------------------------------------ UI
    def _build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        g = QGroupBox("Fichier")
        f = QVBoxLayout(g)
        b = QPushButton("Ouvrir LAS/LAZ…")
        b.clicked.connect(self.open_dialog)
        f.addWidget(b)
        row = QHBoxLayout()
        row.addWidget(QLabel("Garder 1 point sur"))
        self.sp_step = QSpinBox()
        self.sp_step.setRange(1, 1000)
        self.sp_step.setToolTip("Sous-échantillonnage à la lecture (gros nuages)")
        row.addWidget(self.sp_step)
        f.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Points max. chargés"))
        self.sp_maxpts = QSpinBox()
        self.sp_maxpts.setRange(0, 2000)
        self.sp_maxpts.setValue(20)
        self.sp_maxpts.setSuffix(" M")
        self.sp_maxpts.setSpecialValueText("sans limite")
        self.sp_maxpts.setToolTip(
            "Au-delà, le fichier est sous-échantillonné à la lecture pour "
            "protéger la mémoire (0 = sans limite). Compter environ 60 octets "
            "par point chargé.")
        row.addWidget(self.sp_maxpts)
        f.addLayout(row)
        self.lb_info = QLabel("Aucun fichier")
        self.lb_info.setWordWrap(True)
        f.addWidget(self.lb_info)
        lay.addWidget(g)

        g = QGroupBox("Coupes")
        form = QFormLayout(g)
        self.cb_cut = QComboBox()
        for label, mode in CUT_MODES:
            self.cb_cut.addItem(label, mode)
        self.cb_cut.currentIndexChanged.connect(self._on_cut_mode)
        form.addRow("Type", self.cb_cut)
        self.sp_pos = QDoubleSpinBox()
        self.sp_pos.setRange(-1e8, 1e8)
        self.sp_pos.setDecimals(2)
        self.sp_pos.setSingleStep(0.5)
        self.sp_pos.setSuffix(" m")
        form.addRow("Position", self.sp_pos)
        self.sp_thick = QDoubleSpinBox()
        self.sp_thick.setRange(0.01, 100)
        self.sp_thick.setValue(0.5)
        self.sp_thick.setSingleStep(0.1)
        self.sp_thick.setSuffix(" m")
        form.addRow("Épaisseur", self.sp_thick)
        self.sp_stepcut = QDoubleSpinBox()
        self.sp_stepcut.setRange(0.01, 100)
        self.sp_stepcut.setValue(0.5)
        self.sp_stepcut.setSuffix(" m")
        self.sp_stepcut.setToolTip("Pas de déplacement au clavier (z/Z, x/X, y/Y)")
        form.addRow("Pas clavier", self.sp_stepcut)
        for sp in (self.sp_pos, self.sp_thick):
            sp.editingFinished.connect(self.apply_cut)
        self.sp_stepcut.valueChanged.connect(
            lambda v: setattr(self.scene, "step", v))
        row = QHBoxLayout()
        b = QPushButton("Appliquer")
        b.clicked.connect(self.apply_cut)
        row.addWidget(b)
        b = QPushButton("Exporter la coupe (LAZ)…")
        b.clicked.connect(self.export_slice)
        row.addWidget(b)
        form.addRow(row)
        lay.addWidget(g)
        self.grp_cut = g

        g = QGroupBox("SCU (système de coordonnées utilisateur)")
        v = QVBoxLayout(g)
        self.lb_ucs = QLabel("SCG (général)")
        self.lb_ucs.setWordWrap(True)
        v.addWidget(self.lb_ucs)
        row = QHBoxLayout()
        b = QPushButton("SCG")
        b.setToolTip("Revenir au système de coordonnées général")
        b.clicked.connect(self.ucs_world)
        row.addWidget(b)
        b = QPushButton("3 points…")
        b.setToolTip("Cliquer dans la vue 3D : origine, point sur X, point "
                     "dans le plan XY")
        b.clicked.connect(self.ucs_3_points)
        row.addWidget(b)
        b = QPushButton("Origine / rotation…")
        b.clicked.connect(self.ucs_numeric)
        row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        b = QPushButton("Sur la façade (plan)")
        b.setToolTip("X le long de la façade sélectionnée, Z vertical : les "
                     "coupes X/Y deviennent parallèles et perpendiculaires au mur")
        b.clicked.connect(lambda: self.ucs_facade(vertical=False))
        row.addWidget(b)
        b = QPushButton("Sur la façade (élévation)")
        b.setToolTip("Plan XY = plan de la façade sélectionnée, Z vers "
                     "l'extérieur : la coupe Z découpe le mur en profondeur")
        b.clicked.connect(lambda: self.ucs_facade(vertical=True))
        row.addWidget(b)
        v.addLayout(row)
        self.ck_ucs_icon = QCheckBox("Afficher l'icône SCU")
        self.ck_ucs_icon.setChecked(True)
        self.ck_ucs_icon.toggled.connect(self._on_ucs_icon)
        v.addWidget(self.ck_ucs_icon)
        lay.addWidget(g)
        self.grp_ucs = g

        g = QGroupBox("Façades (RANSAC)")
        form = QFormLayout(g)
        self.sp_dist = QDoubleSpinBox()
        self.sp_dist.setRange(0.005, 2.0)
        self.sp_dist.setDecimals(3)
        self.sp_dist.setSingleStep(0.01)
        self.sp_dist.setValue(0.05)
        self.sp_dist.setSuffix(" m")
        self.sp_dist.setToolTip("Distance max au plan (à régler selon la rugosité)")
        form.addRow("Tolérance", self.sp_dist)
        self.sp_min = QSpinBox()
        self.sp_min.setRange(10, 10_000_000)
        self.sp_min.setValue(1000)
        self.sp_min.setToolTip("Comptés sur l'échantillon de détection "
                               "(1 million de points au plus)")
        form.addRow("Points min.", self.sp_min)
        self.sp_max = QSpinBox()
        self.sp_max.setRange(1, 500)
        self.sp_max.setValue(20)
        form.addRow("Façades max.", self.sp_max)
        b = QPushButton("Détecter les façades")
        b.clicked.connect(self.run_detection)
        form.addRow(b)
        self.lst_fac = QListWidget()
        self.lst_fac.currentRowChanged.connect(self._on_facade_selected)
        self.lst_fac.itemDoubleClicked.connect(lambda _: self.digitize_selected())
        form.addRow(self.lst_fac)
        self.sp_front = QDoubleSpinBox()
        self.sp_front.setRange(0.0, 5.0)
        self.sp_front.setDecimals(2)
        self.sp_front.setSingleStep(0.05)
        self.sp_front.setValue(0.30)
        self.sp_front.setSuffix(" m")
        self.sp_front.setToolTip(
            "Points gardés DEVANT le plan de la façade pour la digitalisation "
            "(appuis, corniches, balcons, volets…)")
        form.addRow("Relief : devant", self.sp_front)
        self.sp_back = QDoubleSpinBox()
        self.sp_back.setRange(0.0, 5.0)
        self.sp_back.setDecimals(2)
        self.sp_back.setSingleStep(0.05)
        self.sp_back.setValue(0.50)
        self.sp_back.setSuffix(" m")
        self.sp_back.setToolTip(
            "Points gardés DERRIÈRE le plan (tableaux, vitrages en retrait, "
            "petits bois). Augmentez pour des murs épais.")
        form.addRow("Relief : derrière", self.sp_back)
        self.ck_fac = QCheckBox("Afficher les façades (f)")
        self.ck_fac.setChecked(True)
        self.ck_fac.toggled.connect(self._on_show_facades)
        form.addRow(self.ck_fac)
        lay.addWidget(g)
        self.grp_fac = g

        lay.addWidget(self._build_slice_group())

        g = QGroupBox("Digitalisation et export")
        v = QVBoxLayout(g)
        b = QPushButton("Digitaliser la façade sélectionnée…")
        b.clicked.connect(self.digitize_selected)
        v.addWidget(b)
        b = QPushButton("Digitaliser sur la coupe courante (SCU)…")
        b.setToolTip("Coupe Z : vue en plan du SCU ; coupes X/Y : élévations. "
                     "Nuage complet : plan XY du SCU (Z = 0).")
        b.clicked.connect(self.digitize_cut)
        v.addWidget(b)
        self.lb_ent = QLabel("0 entité digitalisée")
        v.addWidget(self.lb_ent)
        self.ck_rect = QCheckBox("Inclure les contours de façades à l'export")
        self.ck_rect.setChecked(True)
        v.addWidget(self.ck_rect)
        self.ck_export_ucs = QCheckBox("Coordonnées exportées dans le SCU courant")
        self.ck_export_ucs.setToolTip(
            "Décoché : coordonnées réelles (SCG) ; le SCU est alors enregistré "
            "comme SCU nommé dans le DXF.")
        v.addWidget(self.ck_export_ucs)
        row = QHBoxLayout()
        b = QPushButton("Exporter DXF / GeoJSON…")
        b.clicked.connect(self.export_vectors)
        row.addWidget(b)
        b = QPushButton("Importer…")
        b.clicked.connect(self.import_vectors)
        row.addWidget(b)
        v.addLayout(row)
        b = QPushButton("Effacer les entités")
        b.clicked.connect(self.clear_entities)
        v.addWidget(b)
        lay.addWidget(g)
        self.grp_dig = g

        help_ = QLabel("<b>Clavier (vue 3D)</b><br>z / Z : tranche horizontale "
                       "−/+<br>x / X, y / Y : coupes verticales −/+<br>"
                       "c : nuage complet · f : façades on/off · "
                       "h : vue Accueil<br>"
                       "Souris : gauche = rotation, molette = zoom, "
                       "Maj+gauche = déplacement<br>"
                       "<b>Cube de navigation</b> (en haut à droite) : clic sur "
                       "une face, une arête ou un coin pour changer de vue. "
                       "Les vues et les coupes suivent le SCU.")
        help_.setWordWrap(True)
        lay.addWidget(help_)
        lay.addStretch(1)
        return w

    def _build_slice_group(self) -> QGroupBox:
        """Tranche 3D de façade colorée par profondeur + dessin DXF 3D."""
        g = QGroupBox("Tranche 3D de façade : dessin DXF dans le nuage")
        form = QFormLayout(g)
        row = QHBoxLayout()
        b = QPushButton("Isoler la tranche")
        b.setToolTip("Façade sélectionnée : garde les points entre « Relief : "
                     "derrière » et « Relief : devant », colorés par profondeur, "
                     "et place la vue face au mur")
        b.clicked.connect(self.slice_isolate)
        row.addWidget(b)
        b = QPushButton("Nuage complet")
        b.clicked.connect(self.slice_exit)
        row.addWidget(b)
        form.addRow(row)
        self.cb_slice_cmap = QComboBox()
        for label, name in PALETTES:
            self.cb_slice_cmap.addItem(label, name)
        self.cb_slice_cmap.currentIndexChanged.connect(self._slice_style)
        form.addRow("Palette", self.cb_slice_cmap)
        row = QHBoxLayout()
        self.sp_dmin = QDoubleSpinBox()
        self.sp_dmax = QDoubleSpinBox()
        for sp, val in ((self.sp_dmin, -0.30), (self.sp_dmax, 0.02)):
            sp.setRange(-5, 5)
            sp.setDecimals(2)
            sp.setSingleStep(0.01)
            sp.setSuffix(" m")
            sp.setValue(val)
            sp.editingFinished.connect(self._slice_style)
            row.addWidget(sp)
        b = QPushButton("Auto")
        b.setToolTip("Échelle par défaut, comme les orthoimages")
        b.clicked.connect(self.slice_auto_scale)
        row.addWidget(b)
        form.addRow("Échelle", row)
        self.sp_slice_pt = QDoubleSpinBox()
        self.sp_slice_pt.setRange(1, 20)
        self.sp_slice_pt.setDecimals(0)
        self.sp_slice_pt.setValue(3)
        self.sp_slice_pt.setSuffix(" px")
        self.sp_slice_pt.valueChanged.connect(self._slice_style)
        form.addRow("Taille des points", self.sp_slice_pt)

        self.bt_draw = QPushButton("Dessiner dans la vue 3D")
        self.bt_draw.setCheckable(True)
        self.bt_draw.setToolTip(
            "Clic gauche : sommet accroché au point du nuage ; clic droit ou "
            "Entrée : terminer ; Retour arrière : annuler le dernier sommet ; "
            "Échap : abandonner. Glisser garde la rotation / le zoom.")
        self.bt_draw.toggled.connect(self.slice_draw_toggled)
        form.addRow(self.bt_draw)
        self.cb_draw_mode = QComboBox()
        self.cb_draw_mode.addItem("Polygone (fermé)", "polygon")
        self.cb_draw_mode.addItem("Polyligne (ouverte)", "line")
        self.cb_draw_mode.currentIndexChanged.connect(self._slice_dig_settings)
        form.addRow("Entité", self.cb_draw_mode)
        self.cb_layer = QComboBox()
        self.cb_layer.setEditable(True)
        self.cb_layer.addItems(list(LAYER_PRESETS))
        self.cb_layer.setCurrentText("FENETRES")
        self.cb_layer.setToolTip("Calque DXF de l'entité (nom libre possible)")
        self.cb_layer.currentTextChanged.connect(self._slice_dig_settings)
        form.addRow("Calque", self.cb_layer)
        self.cb_snap = QComboBox()
        for label, key in SNAP_RULES:
            self.cb_snap.addItem(label, key)
        form.addRow("Accrochage", self.cb_snap)
        self.sp_snap_px = QSpinBox()
        self.sp_snap_px.setRange(1, 50)
        self.sp_snap_px.setValue(6)
        self.sp_snap_px.setSuffix(" px")
        form.addRow("Rayon d'accrochage", self.sp_snap_px)
        self.cb_depth_rule = QComboBox()
        for label, key in DEPTH_RULES:
            self.cb_depth_rule.addItem(label, key)
        self.cb_depth_rule.currentIndexChanged.connect(self._slice_dig_settings)
        form.addRow("Profondeur", self.cb_depth_rule)
        self.sp_fixed_depth = QDoubleSpinBox()
        self.sp_fixed_depth.setRange(-5, 5)
        self.sp_fixed_depth.setDecimals(3)
        self.sp_fixed_depth.setSingleStep(0.01)
        self.sp_fixed_depth.setSuffix(" m")
        self.sp_fixed_depth.valueChanged.connect(self._slice_dig_settings)
        form.addRow("Profondeur fixe", self.sp_fixed_depth)
        self.ck_ortho = QCheckBox("Ortho (segments horizontaux / verticaux)")
        self.ck_ortho.toggled.connect(self._slice_dig_settings)
        form.addRow(self.ck_ortho)
        self.ck_snap_vertex = QCheckBox("Accrocher aux sommets déjà saisis")
        self.ck_snap_vertex.setChecked(True)
        form.addRow(self.ck_snap_vertex)
        row = QHBoxLayout()
        for text, fn in (("Terminer", self.slice_draw_finish),
                         ("Annuler sommet", self.slice_draw_undo),
                         ("Abandonner", self.slice_draw_cancel)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        form.addRow(row)
        self.lb_slice = QLabel("Sélectionnez une façade puis « Isoler la tranche ».")
        self.lb_slice.setWordWrap(True)
        form.addRow(self.lb_slice)
        self.grp_slice = g
        return g

    def _build_actions(self):
        m = self.menuBar().addMenu("&Fichier")
        a = QAction("Ouvrir…", self, shortcut=QKeySequence.Open)
        a.triggered.connect(self.open_dialog)
        m.addAction(a)
        a = QAction("Exporter DXF / GeoJSON…", self, shortcut="Ctrl+E")
        a.triggered.connect(self.export_vectors)
        m.addAction(a)
        m.addSeparator()
        a = QAction("Quitter", self, shortcut=QKeySequence.Quit)
        a.triggered.connect(self.close)
        m.addAction(a)

        # Raccourcis de coupe, identiques à la visionneuse autonome. Ce sont
        # des QAction de fenêtre : Qt les traite avant VTK, sans conflit avec
        # les touches par défaut de PyVista.
        keys = [("Z", lambda: self.scene.move_cut("z", -1)),
                ("Shift+Z", lambda: self.scene.move_cut("z", +1)),
                ("X", lambda: self.scene.move_cut("x", -1)),
                ("Shift+X", lambda: self.scene.move_cut("x", +1)),
                ("Y", lambda: self.scene.move_cut("y", -1)),
                ("Shift+Y", lambda: self.scene.move_cut("y", +1)),
                ("C", lambda: self.scene.set_cut("full")),
                ("F", lambda: self.ck_fac.toggle())]
        mv = self.menuBar().addMenu("&Vue")
        for seq, fn in keys:
            a = QAction(f"Touche {seq}", self, shortcut=QKeySequence(seq))
            a.setShortcutContext(Qt.WindowShortcut)
            a.triggered.connect(lambda _=False, fn=fn: self._key(fn))
            mv.addAction(a)
        self._key_actions = mv.actions()
        a = QAction("Vue Accueil (ISO Sud-Ouest)", self, shortcut="H")
        a.triggered.connect(lambda: self._key(lambda: self.scene.set_view(HOME_VIEW)))
        mv.addAction(a)
        a = QAction("Annuler la saisie de points", self, shortcut="Escape")
        a.triggered.connect(self._cancel_pick)
        mv.addAction(a)
        # Dessin dans la tranche 3D : Entrée termine, Retour arrière annule le
        # dernier sommet (sans effet hors du mode dessin).
        for seq in ("Return", "Enter"):
            a = QAction("Terminer l'entité (tranche 3D)", self,
                        shortcut=QKeySequence(seq))
            a.triggered.connect(lambda: self._draw_key(self.slice_draw_finish))
            mv.addAction(a)
        a = QAction("Annuler le dernier sommet (tranche 3D)", self,
                    shortcut=QKeySequence("Backspace"))
        a.triggered.connect(lambda: self._draw_key(self.slice_draw_undo))
        mv.addAction(a)
        mv.addSeparator()
        sub = mv.addMenu("Vues standard (SCU)")
        for name, region in STANDARD_VIEWS.items():
            a = QAction(name, self)
            a.triggered.connect(lambda _=False, r=region: self._key(
                lambda: self.scene.set_view(r)))
            sub.addAction(a)
        a = QAction("Projection parallèle", self, checkable=True)
        a.toggled.connect(self._on_parallel)
        mv.addAction(a)
        self.act_parallel = a
        a = QAction("Cube de navigation", self, checkable=True, checked=True)
        a.toggled.connect(self._on_navcube)
        mv.addAction(a)
        self.act_navcube = a

    def _key(self, fn):
        # Les touches ne doivent pas agir pendant la saisie dans un champ.
        if isinstance(QApplication.focusWidget(), (QDoubleSpinBox, QSpinBox)):
            return
        if self.scene.cloud is not None:
            fn()

    def _draw_key(self, fn):
        if self.scene.drawing and not isinstance(
                QApplication.focusWidget(), (QDoubleSpinBox, QSpinBox)):
            fn()

    def _set_enabled(self, on: bool):
        for g in (self.grp_cut, self.grp_ucs, self.grp_fac, self.grp_slice,
                  self.grp_dig):
            g.setEnabled(on)

    # ----------------------------------------------------------- fichiers
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Ouvrir un nuage de points", "",
            "Nuages LiDAR (*.las *.laz *.LAS *.LAZ);;Tous (*)")
        if path:
            self.open_file(path)

    def open_file(self, path: str):
        max_pts = self.sp_maxpts.value() * 1_000_000 or None
        try:
            total = point_count(path)
        except Exception as exc:
            QMessageBox.critical(self, "Erreur de lecture", f"{path}\n\n{exc}")
            return
        step = max(self.sp_step.value(), auto_step(total, max_pts))
        dlg = QProgressDialog(f"Lecture de {Path(path).name}…", "Annuler",
                              0, 1000, self)
        dlg.setWindowTitle("Ouverture")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)

        class _Cancelled(Exception):
            pass

        def progress(frac):
            dlg.setValue(int(frac * 1000))
            QApplication.processEvents()  # la fenêtre reste réactive
            if dlg.wasCanceled():
                raise _Cancelled()

        try:
            with _Busy():
                cloud = load_point_cloud(path, step=step, progress=progress)
                dlg.setLabelText("Affichage…")
                QApplication.processEvents()
                self.digitized = []
                self.lst_fac.clear()
                self.bt_draw.setChecked(False)
                self.slice_dig = None
                self.scene.set_cloud(cloud)
        except _Cancelled:
            self.statusBar().showMessage("Ouverture annulée")
            return
        except MemoryError:
            QMessageBox.critical(
                self, "Mémoire insuffisante",
                f"{path}\n\n{total:,} points : mémoire insuffisante. Baissez "
                "« Points max. chargés » ou augmentez « Garder 1 point sur ».")
            return
        except Exception as exc:
            QMessageBox.critical(self, "Erreur de lecture", f"{path}\n\n{exc}")
            return
        finally:
            dlg.close()
        lo, hi = cloud.bounds
        crs = "CRS présent" if cloud.crs_wkt else "pas de CRS"
        loaded = f"{len(cloud):,} points"
        if cloud.step > 1:
            loaded += f" chargés sur {total:,} (1 sur {cloud.step})"
        self.lb_info.setText(
            f"<b>{Path(path).name}</b><br>{loaded} — {crs}<br>"
            f"X {lo[0]:.2f} → {hi[0]:.2f}<br>Y {lo[1]:.2f} → {hi[1]:.2f}<br>"
            f"Z {lo[2]:.2f} → {hi[2]:.2f}".replace(",", " "))
        self._set_enabled(True)
        self._update_entity_label()
        self.setWindowTitle(f"Lidar Façades — {Path(path).name}")

    # ------------------------------------------------------------- coupes
    def _on_cut_mode(self):
        mode = self.cb_cut.currentData()
        if self.scene.cloud is None or self._syncing:
            return
        self.scene.set_cut(mode)

    def apply_cut(self):
        if self.scene.cloud is None or self._syncing:
            return
        self.scene.set_cut(self.cb_cut.currentData(), self.sp_pos.value(),
                           self.sp_thick.value())

    def _sync_from_scene(self, scene):
        """Recopie l'état de la scène (modifié au clavier) dans le panneau."""
        self._syncing = True
        try:
            i = self.cb_cut.findData(scene.mode)
            self.cb_cut.setCurrentIndex(i)
            self.sp_pos.setEnabled(scene.mode != "full")
            if scene.mode != "full":
                self.sp_pos.setValue(scene.position[scene.mode])
            self.sp_thick.setValue(scene.thickness)
            self.lb_ucs.setText("SCG (général)" if scene.ucs.is_world
                                else scene.ucs.describe())
            if not scene.picking:
                self.statusBar().showMessage(scene.status_text())
        finally:
            self._syncing = False

    def export_slice(self):
        if self.scene.cloud is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Exporter la coupe", "coupe.laz",
                                              "LAZ (*.laz);;LAS (*.las)")
        if not path:
            return
        mask = self.scene.visible_mask()
        with _Busy():
            save_slice_laz(self.scene.cloud, mask, path)
        self.statusBar().showMessage(f"{mask.sum()} points écrits dans {path}")

    # ---------------------------------------------------------------- SCU
    def _apply_ucs(self, ucs: UCS):
        self.scene.cancel_point_pick()
        self.scene.set_ucs(ucs)
        self.statusBar().showMessage(f"SCU courant : {ucs.describe()}")

    def ucs_world(self):
        if self.scene.cloud is not None:
            self._apply_ucs(UCS.world())

    def ucs_numeric(self):
        if self.scene.cloud is None:
            return
        cur = self.scene.ucs
        if cur.is_world:  # proposer une origine lisible : coin du nuage
            cur = UCS(self.scene.cloud.bounds[0].round(3))
        dlg = UcsDialog(cur, self)
        if dlg.exec():
            self._apply_ucs(dlg.ucs())

    def ucs_facade(self, vertical: bool):
        row = self.lst_fac.currentRow()
        if row < 0 or row >= len(self.scene.facades):
            QMessageBox.information(self, "SCU",
                                    "Détectez puis sélectionnez une façade.")
            return
        self._apply_ucs(UCS.from_facade(self.scene.facades[row], vertical))
        if vertical:  # vue de face sur le mur
            self.scene.set_view((0, 0, 1))

    def ucs_3_points(self):
        if self.scene.cloud is None:
            return

        def prompt(k):
            self.statusBar().showMessage(PICK_PROMPTS[k])

        def done(pts):
            try:
                ucs = UCS.from_3_points(*pts)
            except ValueError:
                self.scene.cancel_point_pick()
                QMessageBox.warning(self, "SCU 3 points",
                                    "Points alignés : SCU impossible.")
                return
            self.scene.pick_markers = []
            self._apply_ucs(ucs)

        if not self.scene.start_point_pick(3, done, prompt):
            QMessageBox.information(self, "SCU", "Saisie impossible ici.")
        self.plotter.interactor.setFocus()

    def _cancel_pick(self):
        if self.scene.drawing:
            self.slice_draw_cancel()
            return
        if self.scene.picking:
            self.scene.cancel_point_pick()
            self.statusBar().showMessage("Saisie annulée")

    def _on_ucs_icon(self, on: bool):
        self.scene.show_ucs_icon = on
        if self.scene.cloud is not None:
            self.scene.refresh()

    def _on_parallel(self, on: bool):
        cam = self.plotter.renderer.GetActiveCamera()
        cam.SetParallelProjection(on)
        self.plotter.renderer.ResetCamera()
        self.plotter.render()

    def _on_navcube(self, on: bool):
        self.scene.navcube.set_visible(on)
        self.plotter.render()

    # ------------------------------------------------------------ façades
    def run_detection(self):
        cloud = self.scene.cloud
        if cloud is None:
            return
        self.bt_draw.setChecked(False)
        self.slice_dig = None
        with _Busy():
            facades = detect_facades(cloud.xyz, dist_thresh=self.sp_dist.value(),
                                     min_inliers=self.sp_min.value(),
                                     max_facades=self.sp_max.value())
            self.scene.set_facades(facades)
        self.lst_fac.clear()
        for f in facades:
            self.lst_fac.addItem(f.label())
        self.statusBar().showMessage(f"{len(facades)} façade(s) détectée(s)")

    def _on_facade_selected(self, row: int):
        self.scene.highlight = row if row >= 0 else None
        if self.scene.cloud is not None:
            self.scene.refresh()

    def _on_show_facades(self, on: bool):
        self.scene.show_facades = on
        if self.scene.cloud is not None:
            self.scene.refresh()

    # ----------------------------------------------------- digitalisation
    def digitize_selected(self):
        row = self.lst_fac.currentRow()
        if row < 0 or row >= len(self.scene.facades):
            QMessageBox.information(self, "Digitalisation",
                                    "Détectez puis sélectionnez une façade.")
            return
        ents = digitize_facade(self.scene.facades[row], self.scene.cloud.xyz,
                               self, self.sp_front.value(), self.sp_back.value())
        if ents:
            self.digitized.extend(ents)
            self.scene.set_entities(self.digitized)
        self._update_entity_label()

    def digitize_cut(self):
        sc = self.scene
        if sc.cloud is None:
            return
        pos = sc.position.get(sc.mode, 0.0)
        plane = WorkPlane.from_ucs_cut(sc.ucs, sc.mode, pos)
        if sc.mode == "full":
            idx = sc.display_indices()  # nuage complet : déjà décimé
            pts = sc.cloud.xyz[idx]
        else:
            pts = sc.cloud.xyz[sc.visible_mask()]
        if not len(pts):
            QMessageBox.information(self, "Digitalisation",
                                    "Aucun point dans la coupe courante.")
            return
        # Coupe X/Y/Z : profondeur de chaque point par rapport au plan de
        # coupe (relief visible dans l'épaisseur de la tranche).
        depth = None if sc.mode == "full" else (pts - plane.origin) @ plane.normal
        ents = digitize_plane(plane, pts, self, depth=depth)
        if ents:
            self.digitized.extend(ents)
            sc.set_entities(self.digitized)
        self._update_entity_label()

    # ---------------------------------------------- tranche 3D de façade
    def _selected_facade(self):
        row = self.lst_fac.currentRow()
        if row < 0 or row >= len(self.scene.facades):
            return None
        return self.scene.facades[row]

    def slice_isolate(self):
        f = self._selected_facade()
        if f is None:
            QMessageBox.information(self, "Tranche de façade",
                                    "Détectez puis sélectionnez une façade.")
            return
        with _Busy():
            sl = FacadeSlice.build(self.scene.cloud.xyz, f,
                                   self.sp_front.value(), self.sp_back.value())
        if not len(sl):
            QMessageBox.information(self, "Tranche de façade",
                                    "Aucun point dans la tranche.")
            return
        self._syncing = True
        self.sp_dmin.setValue(sl.dmin)
        self.sp_dmax.setValue(sl.dmax)
        self._syncing = False
        self._apply_slice_style(sl)
        if self.slice_dig is None or self.slice_dig.facade is not f:
            self.slice_dig = SliceDigitizer(f)
            self._slice_dig_settings()
        self.act_parallel.setChecked(True)  # vue de face sans perspective
        self.scene.set_slice(sl)
        self.lb_slice.setText(
            f"Façade {f.id} : {len(sl):,} points entre −{sl.back:.2f} m et "
            f"+{sl.front:.2f} m. Activez « Dessiner dans la vue 3D »."
            .replace(",", "\u202f"))

    def slice_exit(self):
        self.bt_draw.setChecked(False)
        if self.scene.slice is not None:
            self.scene.set_slice(None)
        self.lb_slice.setText("Sélectionnez une façade puis « Isoler la tranche ».")

    def _apply_slice_style(self, sl=None):
        sc = self.scene
        sl = sl or sc.slice
        sc.slice_cmap = self.cb_slice_cmap.currentData()
        sc.slice_point_size = self.sp_slice_pt.value()
        if sl is not None:
            sl.dmin, sl.dmax = self.sp_dmin.value(), self.sp_dmax.value()

    def _slice_style(self, *_):
        if self._syncing:
            return
        self._apply_slice_style()
        if self.scene.slice is not None:
            self.scene.refresh()

    def slice_auto_scale(self):
        sl = self.scene.slice
        if sl is None:
            return
        from .digitize import default_depth_range
        lo, hi = default_depth_range(sl.depth)
        self._syncing = True
        self.sp_dmin.setValue(lo)
        self.sp_dmax.setValue(hi)
        self._syncing = False
        self._slice_style()

    def _slice_dig_settings(self, *_):
        d = self.slice_dig
        if d is None:
            return
        d.set_mode(self.cb_draw_mode.currentData())
        d.layer = self.cb_layer.currentText().strip() or "FACADE_LIGNES"
        d.depth_rule = self.cb_depth_rule.currentData()
        d.fixed_depth = self.sp_fixed_depth.value()
        d.ortho = self.ck_ortho.isChecked()
        self._update_sketch()

    def slice_draw_toggled(self, on: bool):
        sc = self.scene
        if not on:
            sc.stop_drawing()
            if self.slice_dig is not None and self.slice_dig.current:
                self.slice_draw_finish()
            return
        if sc.slice is None:
            self.slice_isolate()
            if sc.slice is None:
                self.bt_draw.setChecked(False)
                return
        ok = sc.start_drawing(self._on_draw_click, self.slice_draw_finish)
        if not ok:
            self.bt_draw.setChecked(False)
            QMessageBox.information(self, "Dessin", "Saisie impossible ici.")
            return
        self.plotter.interactor.setFocus()
        self.statusBar().showMessage(
            "Dessin : clic gauche = sommet, clic droit / Entrée = terminer, "
            "Retour arrière = annuler le sommet, Échap = abandonner")

    def _on_draw_click(self, x, y):
        d = self.slice_dig
        if d is None:
            return
        extra = d.vertices() if self.ck_snap_vertex.isChecked() else None
        p = self.scene.pick_slice_point(x, y, self.sp_snap_px.value(),
                                        self.cb_snap.currentData(), extra)
        if p is None:
            self.statusBar().showMessage("Aucun point du nuage sous le curseur "
                                         "(augmentez le rayon d'accrochage)")
            return
        # Clic sur le premier sommet d'un polygone : fermeture.
        if d.mode == "polygon" and len(d.current) >= 3 and \
                np.allclose(p, d.current[0]):
            self.slice_draw_finish()
            return
        q = d.add_point(p)
        self._update_sketch()
        self.statusBar().showMessage(
            f"Sommet {len(d.current)} — {d.describe(q)}")

    def _update_sketch(self):
        d = self.slice_dig
        if d is None or self.scene.cloud is None:
            return
        self.scene.set_sketch(d.current, closed=d.mode == "polygon")

    def slice_draw_finish(self):
        d = self.slice_dig
        if d is None:
            return
        e = d.finish()
        if e is None:
            if d.current:
                self.statusBar().showMessage(
                    "Pas assez de sommets (2 pour une polyligne, 3 pour un "
                    "polygone)")
            return
        self.scene.sketch = []
        self.digitized.append(e)
        self.scene.set_entities(self.digitized)
        self._update_entity_label()
        self.statusBar().showMessage(
            f"{'Polygone' if e.closed else 'Polyligne'} de {len(e.points)} "
            f"sommets ajouté(e) au calque {e.layer}")

    def slice_draw_undo(self):
        d = self.slice_dig
        if d is None:
            return
        if not d.current and d.done:
            last = d.done[-1]
            self.digitized = [e for e in self.digitized if e is not last]
            d.undo()
            self.cb_draw_mode.setCurrentIndex(
                self.cb_draw_mode.findData(d.mode))
            self.cb_layer.setCurrentText(d.layer)
            self.scene.sketch = list(d.current)
            self.scene.set_entities(self.digitized)
            self._update_entity_label()
        else:
            d.undo()
        self._update_sketch()

    def slice_draw_cancel(self):
        if self.slice_dig is not None:
            self.slice_dig.cancel()
            self._update_sketch()
            self.statusBar().showMessage("Entité abandonnée")

    def clear_entities(self):
        self.digitized = []
        if self.slice_dig is not None:
            self.slice_dig.done, self.slice_dig.current = [], []
            self.scene.sketch = []
        self.scene.set_entities([])
        self._update_entity_label()

    def _update_entity_label(self):
        self.lb_ent.setText(f"{len(self.digitized)} entité(s) digitalisée(s)")

    def _export_list(self):
        ents = list(self.digitized)
        if self.ck_rect.isChecked():
            ents = facade_entities(self.scene.facades) + ents
        return ents

    def export_vectors(self):
        ents = self._export_list()
        if not ents:
            QMessageBox.information(self, "Export", "Rien à exporter.")
            return
        path, flt = QFileDialog.getSaveFileName(
            self, "Exporter les entités", "facades.dxf",
            "DXF R2010 (*.dxf);;GeoJSON (*.geojson *.json)")
        if not path:
            return
        ucs = self.scene.ucs
        in_ucs = self.ck_export_ucs.isChecked() and not ucs.is_world
        if in_ucs:
            ents = [e.__class__(e.kind, ucs.to_local(e.points), e.layer,
                                dict(e.properties)) for e in ents]
        try:
            if path.lower().endswith((".geojson", ".json")) or "GeoJSON" in flt:
                if not path.lower().endswith((".geojson", ".json")):
                    path += ".geojson"
                # En SCU, les coordonnées ne sont plus dans le CRS du nuage.
                write_geojson(path, ents,
                              None if in_ucs else self.scene.cloud.crs_wkt)
            else:
                if not path.lower().endswith(".dxf"):
                    path += ".dxf"
                dxf_io.write_dxf(path, ents, None if in_ucs else ucs)
        except Exception as exc:
            QMessageBox.critical(self, "Erreur d'export", str(exc))
            return
        self.statusBar().showMessage(f"{len(ents)} entité(s) exportée(s) : {path}")

    def import_vectors(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Importer des entités", "",
            "DXF / GeoJSON (*.dxf *.geojson *.json)")
        if not path:
            return
        try:
            if path.lower().endswith(".dxf"):
                ents = dxf_io.read_entities(path)
            else:
                ents = read_geojson(path)
        except Exception as exc:
            QMessageBox.critical(self, "Erreur d'import", str(exc))
            return
        # Les contours de façades importés sont affichés mais pas ré-exportés
        # en double avec ceux détectés.
        self.digitized.extend(e for e in ents if e.kind != "facade")
        self.scene.set_entities(self.digitized)
        self._update_entity_label()

    def closeEvent(self, ev):
        self.scene.cancel_point_pick()
        self.scene.stop_drawing()
        if self.scene.navcube is not None:
            self.scene.navcube.close()
        self.plotter.close()
        super().closeEvent(ev)
