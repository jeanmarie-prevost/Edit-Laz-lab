# -*- mode: python ; coding: utf-8 -*-
# Gel de l'application avec PyInstaller (mode dossier).
#   pyinstaller packaging/lidar_facades.spec --noconfirm
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
ICONS = Path(SPECPATH) / "icons"
NAME = "LidarFacades"
VERSION = re.search(r'__version__ = "([^"]+)"',
                    (ROOT / "lidar_app" / "__init__.py").read_text()).group(1)

datas = [(str(ROOT / "lidar_app" / "resources"), "lidar_app/resources")]
datas += collect_data_files("pyvista")
datas += collect_data_files("matplotlib")
datas += collect_data_files("ezdxf")

hiddenimports = []
hiddenimports += collect_submodules("vtkmodules", filter=lambda n: not n.startswith(("vtkmodules.test", "vtkmodules.web", "vtkmodules.qt")))
hiddenimports += collect_submodules("pyvistaqt")
hiddenimports += ["lazrs", "laspy.lasappender", "matplotlib.backends.backend_qtagg"]

# Modules Qt inutiles et volumineux.
excludes = [
    "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia",
    "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    "PySide6.QtBluetooth", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PyQt5", "PyQt6", "IPython", "jupyter", "trame", "pytest",
]

if sys.platform == "win32":
    icon = str(ICONS / "lidar-facades.ico")
elif sys.platform == "darwin":
    icon = str(ICONS / "lidar-facades.icns")
else:
    icon = None

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    icon=icon,
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Lidar Façades.app",
        icon=icon,
        bundle_identifier="io.github.jeanmarie-prevost.lidarfacades",
        info_plist={
            "CFBundleDisplayName": "Lidar Façades",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "CFBundleDocumentTypes": [{
                "CFBundleTypeName": "Nuage de points LAS/LAZ",
                "CFBundleTypeExtensions": ["las", "laz"],
                "CFBundleTypeRole": "Viewer",
            }],
        },
    )
