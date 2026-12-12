"""Fenêtre principale Qt : vue 3D (pyvistaqt) + panneau de contrôle."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout,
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
from .digitize import digitize_facade
from .viewer import LidarScene

CUT_MODES = [("Nuage complet", "full"), ("Horizontale (Z)", "z"),
             ("Verticale X = const", "x"), ("Verticale Y = const", "y")]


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
        self.digitized = []  # entités digitalisées / importées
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
        self.ck_fac = QCheckBox("Afficher les façades (f)")
        self.ck_fac.setChecked(True)
        self.ck_fac.toggled.connect(self._on_show_facades)
        form.addRow(self.ck_fac)
        lay.addWidget(g)
        self.grp_fac = g

        g = QGroupBox("Digitalisation et export")
        v = QVBoxLayout(g)
        b = QPushButton("Digitaliser la façade sélectionnée…")
        b.clicked.connect(self.digitize_selected)
        v.addWidget(b)
        self.lb_ent = QLabel("0 entité digitalisée")
        v.addWidget(self.lb_ent)
        self.ck_rect = QCheckBox("Inclure les contours de façades à l'export")
        self.ck_rect.setChecked(True)
        v.addWidget(self.ck_rect)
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
                       "c : nuage complet · f : façades on/off<br>"
                       "Souris : gauche = rotation, molette = zoom, "
                       "Maj+gauche = déplacement")
        help_.setWordWrap(True)
        lay.addWidget(help_)
        lay.addStretch(1)
        return w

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

    def _key(self, fn):
        # Les touches ne doivent pas agir pendant la saisie dans un champ.
        if isinstance(QApplication.focusWidget(), (QDoubleSpinBox, QSpinBox)):
            return
        if self.scene.cloud is not None:
            fn()

    def _set_enabled(self, on: bool):
        for g in (self.grp_cut, self.grp_fac, self.grp_dig):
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

    # ------------------------------------------------------------ façades
    def run_detection(self):
        cloud = self.scene.cloud
        if cloud is None:
            return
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
        ents = digitize_facade(self.scene.facades[row], self.scene.cloud.xyz, self)
        if ents:
            self.digitized.extend(ents)
            self.scene.set_entities(self.digitized)
        self._update_entity_label()

    def clear_entities(self):
        self.digitized = []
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
        try:
            if path.lower().endswith((".geojson", ".json")) or "GeoJSON" in flt:
                if not path.lower().endswith((".geojson", ".json")):
                    path += ".geojson"
                write_geojson(path, ents, self.scene.cloud.crs_wkt)
            else:
                if not path.lower().endswith(".dxf"):
                    path += ".dxf"
                dxf_io.write_dxf(path, ents)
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
        self.plotter.close()
        super().closeEvent(ev)
