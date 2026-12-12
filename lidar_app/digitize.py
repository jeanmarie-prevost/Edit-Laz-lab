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
        self.current: list[tuple[float, float]] = []
        self.done: list[tuple[str, np.ndarray]] = []  # (kind, uv)

    def set_mode(self, mode: str) -> None:
        if mode not in ("line", "polygon"):
            raise ValueError(mode)
        self.mode = mode

    def add_vertex(self, u: float, v: float) -> None:
        self.current.append((float(u), float(v)))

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
        for kind, uv in self.done:
            out.append(Entity(kind, self.plane.to_xyz(uv),
                              properties=dict(self.plane.properties)))
        return out


def _dialog_class():
    """Construit la classe Qt à la demande (pas d'import Qt pour les tests)."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
    from matplotlib.figure import Figure
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout,
                                   QLabel, QRadioButton, QVBoxLayout)

    class DigitizeDialog(QDialog):
        def __init__(self, plane: WorkPlane, pts: np.ndarray, parent=None,
                     max_points: int = 300_000):
            super().__init__(parent)
            self.setWindowTitle(f"Digitalisation — {plane.title}")
            self.resize(1100, 750)
            self.core = DigitizerCore(plane)

            if len(pts) > max_points:
                pts = pts[:: int(np.ceil(len(pts) / max_points))]
            self.uv = plane.project(pts)

            fig = Figure(figsize=(10, 6))
            self.canvas = FigureCanvasQTAgg(fig)
            self.canvas.setFocusPolicy(Qt.StrongFocus)
            self.ax = fig.add_subplot(111)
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
            lay = QVBoxLayout(self)
            lay.addLayout(top)
            lay.addWidget(self.toolbar)
            lay.addWidget(self.canvas, 1)
            hint = QLabel("Clic gauche : sommet · clic droit / Entrée : terminer · "
                          "Retour arrière : annuler · Échap : abandonner")
            lay.addWidget(hint)
            lay.addWidget(buttons)

            self.canvas.mpl_connect("button_press_event", self._on_click)
            self.canvas.mpl_connect("key_press_event", self._on_key)
            self._draw(full=True)

        def _set_mode(self, mode):
            self.core.set_mode(mode)
            self._draw()

        def _on_click(self, ev):
            if ev.inaxes is not self.ax or self.toolbar.mode:
                return  # zoom/déplacement actif dans la barre d'outils
            if ev.button == 1:
                self.core.add_vertex(ev.xdata, ev.ydata)
            elif ev.button == 3:
                self.core.finish()
            self._draw()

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
            self._draw()

        def keyPressEvent(self, ev):  # Entrée/Échap ne ferment pas le dialogue
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
                return
            super().keyPressEvent(ev)

        def _draw(self, full=False):
            ax = self.ax
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            ax.clear()
            ax.scatter(self.uv[:, 0], self.uv[:, 1], s=0.3, c="0.4",
                       rasterized=True)
            for kind, uv in self.core.done:
                ring = np.vstack([uv, uv[:1]]) if kind == "polygon" else uv
                ax.plot(ring[:, 0], ring[:, 1],
                        "b-" if kind == "polygon" else "r-", lw=2)
            if self.core.current:
                c = np.array(self.core.current)
                ax.plot(c[:, 0], c[:, 1], "o--", color="orange", lw=1.5, ms=4)
            ax.set_aspect("equal")
            ax.set_xlabel(self.core.plane.labels[0])
            ax.set_ylabel(self.core.plane.labels[1])
            if not full:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            mode = "polygone" if self.core.mode == "polygon" else "ligne"
            self.info.setText(f"Mode : {mode} — {len(self.core.done)} entité(s)")
            self.canvas.draw_idle()

        def entities(self) -> list[Entity]:
            self.core.finish()  # termine une entité en cours si elle est valide
            return self.core.entities()

    return DigitizeDialog


def digitize_facade(facade: Facade, xyz: np.ndarray, parent=None) -> list[Entity]:
    """Ouvre la fenêtre de digitalisation (modale) et renvoie les entités 3D
    digitalisées, ou une liste vide si l'utilisateur annule."""
    plane = WorkPlane.from_facade(facade)
    plane.title = facade.label()
    return digitize_plane(plane, xyz[facade.indices], parent)


def digitize_plane(plane: WorkPlane, pts: np.ndarray, parent=None) -> list[Entity]:
    """Digitalisation sur un plan quelconque (par ex. la coupe courante dans
    le SCU) à partir des points ``pts`` (SCG) projetés sur ce plan."""
    dlg = _dialog_class()(plane, pts, parent)
    if dlg.exec():
        return dlg.entities()
    return []
