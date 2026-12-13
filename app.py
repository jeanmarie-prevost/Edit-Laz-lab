"""Point d'entrée de l'application graphique Lidar Façades.

    python app.py [nuage.laz]
"""
import sys


def main():
    from pathlib import Path

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from lidar_app.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Lidar Façades")
    app.setDesktopFileName("lidar-facades")  # associe la fenêtre au .desktop (Linux)
    icon = Path(__file__).resolve().parent / "lidar_app" / "resources" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    win = MainWindow(sys.argv[1] if len(sys.argv) > 1 else None)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
