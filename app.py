"""Point d'entrée de l'application graphique Lidar Façades.

    python app.py [nuage.laz]
"""
import sys


def main():
    from PySide6.QtWidgets import QApplication

    from lidar_app.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Lidar Façades")
    win = MainWindow(sys.argv[1] if len(sys.argv) > 1 else None)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
