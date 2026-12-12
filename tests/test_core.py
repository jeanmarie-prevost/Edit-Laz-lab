"""Tests sans interface graphique.

    python tests/test_core.py      (ou : python -m pytest tests)

Les tests de rendu 3D et de la fenêtre Qt sont ignorés automatiquement si
aucun contexte OpenGL n'est disponible (serveur sans écran).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demo_data  # noqa: E402
from lidar_app import dxf_io  # noqa: E402
from lidar_app.core import (Entity, auto_step, detect_facades, point_count, facade_entities,  # noqa: E402
                            facade_rect_xyz, horizontal_slice, load_point_cloud,
                            project_to_facade, read_geojson, save_slice_laz,
                            uv_to_xyz, vertical_slice, write_geojson)
from lidar_app.digitize import DigitizerCore  # noqa: E402
from lidar_app.ucs import UCS, WorkPlane, ucs_slice  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="lidar_test_"))
_CACHE: dict = {}


class Skip(Exception):
    pass


def sample_cloud():
    if "cloud" not in _CACHE:
        path = demo_data.write_sample(TMP / "sample.laz")
        _CACHE["cloud"] = load_point_cloud(path)
    return _CACHE["cloud"]


def facades():
    if "facades" not in _CACHE:
        _CACHE["facades"] = detect_facades(sample_cloud().xyz, min_inliers=1000)
    return _CACHE["facades"]


# ---------------------------------------------------------------- lecture
def test_read_laz():
    c = sample_cloud()
    assert 200_000 <= len(c) <= 206_000, len(c)
    assert c.rgb is not None and c.classification is not None
    lo, hi = c.bounds
    assert abs(lo[0] - (demo_data.X0 - 10)) < 0.1
    assert abs(hi[2] - demo_data.HEIGHT) < 0.1


def test_subsample():
    c = load_point_cloud(TMP / "sample.laz", step=10)
    assert abs(len(c) - len(sample_cloud()) / 10) <= 1
    assert c.step == 10 and c.total_points == len(sample_cloud())


def test_chunked_read_matches_stride():
    """Lecture par petits blocs = même résultat qu'un pas global."""
    full = sample_cloud()
    for step in (1, 7):
        c = load_point_cloud(TMP / "sample.laz", step=step, chunk_size=10_007)
        assert np.array_equal(c.xyz, full.xyz[::step])
        assert np.array_equal(c.rgb, full.rgb[::step])
        assert np.array_equal(c.classification, full.classification[::step])


def test_max_points_and_progress():
    seen = []
    c = load_point_cloud(TMP / "sample.laz", max_points=50_000,
                         chunk_size=20_000, progress=seen.append)
    assert len(c) <= 50_000 and c.step == auto_step(len(sample_cloud()), 50_000)
    assert point_count(TMP / "sample.laz") == len(sample_cloud())
    assert seen and seen[-1] == 1.0 and seen == sorted(seen)
    assert auto_step(10, None) == 1 and auto_step(10, 20) == 1
    assert auto_step(100, 30) == 4


# ---------------------------------------------------------------- coupes
def test_horizontal_slice():
    xyz = sample_cloud().xyz
    m = horizontal_slice(xyz, 4.5, 0.2)
    assert m.sum() > 1000
    assert np.all(np.abs(xyz[m, 2] - 4.5) <= 0.1)
    # À mi-hauteur : seulement les murs, donc rien au centre du bâtiment.
    cx, cy = demo_data.X0 + 10, demo_data.Y0 + 6
    inner = (np.abs(xyz[m, 0] - cx) < 8) & (np.abs(xyz[m, 1] - cy) < 4)
    assert inner.sum() == 0


def test_vertical_slice_and_export():
    c = sample_cloud()
    x = demo_data.X0 + 10
    m = vertical_slice(c.xyz, "x", x, 0.3)
    assert m.sum() > 500
    assert np.all(np.abs(c.xyz[m, 0] - x) <= 0.15)
    my = vertical_slice(c.xyz, "Y", demo_data.Y0 + 6, 0.3)
    assert my.sum() > 500
    out = TMP / "coupe.laz"
    save_slice_laz(c, m, out)
    back = load_point_cloud(out)
    assert len(back) == m.sum()
    assert np.allclose(np.sort(back.xyz[:, 2]), np.sort(c.xyz[m, 2]), atol=1e-3)


# --------------------------------------------------------------- façades
def test_detect_four_facades():
    fs = facades()
    assert len(fs) == 4, [f.label() for f in fs]
    az = sorted(round(f.azimuth) % 360 for f in fs)
    expected = [0, 90, 180, 270]
    for a, e in zip(az, expected):
        assert min(abs(a - e), 360 - abs(a - e)) <= 2, az
    widths = sorted(round(f.width) for f in fs)
    assert widths == [12, 12, 20, 20], widths
    for f in fs:
        assert f.z_min < 0.2 and f.z_max > 8.8


def test_detect_on_sample():
    """Gros nuage : détection sur un échantillon, indices valides dans le
    nuage complet, et pas de fausses façades (bandes sol + toit)."""
    xyz = sample_cloud().xyz
    fs = detect_facades(xyz, min_inliers=500, max_points=60_000)
    assert len(fs) == 4, [f.label() for f in fs]
    for f in fs:
        assert f.indices.max() < len(xyz)
        d = np.abs((xyz[f.indices, :2] - f.origin[:2]) @ f.normal[:2])
        assert np.all(d < 0.05)
    # Sans limite de taille d'échantillon ni filtre, un nuage dense accepte
    # des bandes de sol ; avec le filtre de couverture verticale, non.
    fs = detect_facades(xyz, min_inliers=150, max_points=None)
    assert len(fs) == 4, [f.label() for f in fs]


def test_facade_coordinates():
    xyz = sample_cloud().xyz
    for f in facades():
        rect = facade_rect_xyz(f)
        # Le plan de la façade est sur un des murs du bâtiment.
        on_x = min(abs(rect[:, 0].mean() - demo_data.X0),
                   abs(rect[:, 0].mean() - demo_data.X0 - demo_data.LENGTH))
        on_y = min(abs(rect[:, 1].mean() - demo_data.Y0),
                   abs(rect[:, 1].mean() - demo_data.Y0 - demo_data.WIDTH))
        assert min(on_x, on_y) < 0.05
        # Aller-retour xyz → uv → xyz sur les inliers.
        pts = xyz[f.indices[:200]]
        uv = project_to_facade(pts, f)
        back = uv_to_xyz(f, uv)
        dist = np.abs((pts[:, :2] - back[:, :2]) @ f.normal[:2])
        assert np.allclose(back[:, 2], pts[:, 2])
        assert np.all(np.linalg.norm(pts[:, :2] - back[:, :2], axis=1)
                      - dist < 1e-6)
        assert np.all(dist < 0.06)


# ----------------------------------------------------------- vectoriel
def _sample_entities():
    f = facades()[0]
    d = DigitizerCore(f)
    d.set_mode("polygon")
    for u, v in [(-2, 1), (-1, 1), (-1, 2.4), (-2, 2.4)]:
        d.add_vertex(u, v)
    assert d.finish()
    d.set_mode("line")
    d.add_vertex(-5, 3)
    assert not d.finish()  # une ligne demande 2 sommets
    d.add_vertex(5, 3)
    assert d.finish()
    return facade_entities(facades()) + d.entities()


def test_digitizer_core():
    f = facades()[0]
    d = DigitizerCore(f)
    d.add_vertex(0, 0)
    d.add_vertex(1, 0)
    assert not d.finish()  # polygone : 3 sommets minimum
    d.add_vertex(1, 1)
    d.undo()
    assert len(d.current) == 2
    d.add_vertex(1, 1)
    assert d.finish()
    d.undo()  # rouvre l'entité terminée
    assert len(d.current) == 3 and not d.done
    d.cancel()
    assert not d.current
    ents = _sample_entities()
    poly = [e for e in ents if e.kind == "polygon"][0]
    assert np.allclose(poly.points[:, 2], [1, 1, 2.4, 2.4])
    # Les sommets sont sur le plan de la façade.
    dist = (poly.points[:, :2] - f.origin[:2]) @ f.normal[:2]
    assert np.allclose(dist, 0, atol=1e-9)


def test_dxf_roundtrip():
    ents = _sample_entities()
    out = TMP / "facades.dxf"
    dxf_io.write_dxf(out, ents)
    assert dxf_io.audit_dxf(out) == 0
    import ezdxf
    doc = ezdxf.readfile(str(out))
    assert doc.dxfversion == "AC1024"  # R2010
    assert doc.layers.get("FACADES").color == 3
    assert doc.layers.get("FACADE_LIGNES").color == 1
    assert doc.layers.get("FACADE_POLYGONES").color == 5
    back = dxf_io.read_entities(out)
    assert len(back) == len(ents)
    for a, b in zip(ents, back):
        assert a.kind == b.kind and a.layer == b.layer
        assert np.allclose(a.points, b.points, atol=1e-6)
    polys = [e for e in doc.modelspace() if e.dxf.layer != "FACADE_LIGNES"]
    assert polys and all(p.is_closed for p in polys)
    lines = doc.modelspace().query('POLYLINE[layer=="FACADE_LIGNES"]')
    assert len(lines) == 1 and not lines[0].is_closed


def test_geojson_roundtrip():
    ents = _sample_entities()
    out = TMP / "facades.geojson"
    write_geojson(out, ents)
    back = read_geojson(out)
    assert len(back) == len(ents)
    for a, b in zip(ents, back):
        assert a.kind == b.kind
        assert np.allclose(a.points, b.points)
    import json
    doc = json.loads(out.read_text(encoding="utf-8"))
    ring = doc["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring[0]) == 3


def test_entity_defaults():
    assert Entity("line", [[0, 0, 0], [1, 1, 1]]).layer == "FACADE_LIGNES"
    assert Entity("polygon", [[0, 0, 0]]).closed


# -------------------------------------------------------------------- SCU
def test_ucs_conversions():
    u = UCS.from_3_points([10, 20, 5], [12, 22, 5], [9, 21, 5])
    assert np.allclose(u.axes @ u.axes.T, np.eye(3))            # orthonormé
    assert np.isclose(np.linalg.det(u.axes), 1)                 # direct
    assert np.allclose(u.z, [0, 0, 1])
    pts = np.random.default_rng(0).normal(size=(50, 3)) * 10
    assert np.allclose(u.to_world(u.to_local(pts)), pts)
    assert np.allclose(u.to_local([12, 22, 5])[0], [np.sqrt(8), 0, 0])
    for k, a in enumerate("xyz"):
        assert np.allclose(u.local_coord(pts, a), u.to_local(pts)[:, k])
    r = UCS.from_rotation([1, 2, 3], 90)
    assert np.allclose(r.to_local([1, 3, 3])[0], [1, 0, 0])
    assert np.allclose(r.matrix() @ [1, 0, 0, 1], [1, 3, 3, 1])
    assert UCS.world().is_world and not r.is_world
    try:
        UCS.from_3_points([0, 0, 0], [1, 0, 0], [2, 0, 0])
        raise AssertionError("points alignés acceptés")
    except ValueError:
        pass


def test_ucs_facade_and_slice():
    f = facades()[0]
    c = sample_cloud()
    u = UCS.from_facade(f)
    assert np.allclose(u.z, [0, 0, 1]) and np.allclose(u.x[:2], f.u_dir[:2])
    # Les points de la façade sont à Y_SCU ≈ 0 (le plan du mur).
    y = u.local_coord(c.xyz[f.indices], "y")
    assert np.abs(y).max() < 0.2, np.abs(y).max()
    m = ucs_slice(c.xyz, u, "y", 0.0, 0.3)
    assert m[f.indices].mean() > 0.95
    v = UCS.from_facade(f, vertical=True)
    assert np.allclose(v.y, [0, 0, 1])
    assert np.abs(v.local_coord(c.xyz[f.indices], "z")).max() < 0.2
    # SCG : identique aux coupes historiques.
    w = UCS.world()
    assert (ucs_slice(c.xyz, w, "z", 3.0, 0.5)
            == horizontal_slice(c.xyz, 3.0, 0.5)).all()


def test_workplane_and_digitizer_on_cut():
    u = UCS.from_rotation([100, 200, 0], 30)
    for mode, pos in (("z", 2.0), ("x", 1.5), ("y", -3.0), ("full", 0)):
        wp = WorkPlane.from_ucs_cut(u, mode, pos)
        uv = np.array([[0, 0], [4, 0], [4, 2]])
        xyz = wp.to_xyz(uv)
        assert np.allclose(wp.project(xyz), uv)
        k = {"z": 2, "x": 0, "y": 1, "full": 2}[mode]
        assert np.allclose(u.to_local(xyz)[:, k], pos if mode != "full" else 0)
    # Élévation vue de l'avant : X vers la droite, Z vers le haut.
    wp = WorkPlane.from_ucs_cut(u, "y", 0)
    assert np.allclose(wp.e2, [0, 0, 1]) and np.allclose(wp.e1, u.x)
    d = DigitizerCore(wp)
    for p in ((0, 0), (1, 0), (1, 1)):
        d.add_vertex(*p)
    assert d.finish()
    e = d.entities()[0]
    assert e.properties["coupe"] == "y"
    assert np.allclose(u.to_local(e.points)[:, 1], 0)
    # Façade : même résultat qu'avec l'ancienne conversion uv_to_xyz.
    f = facades()[0]
    uv = np.array([[1.0, 2.0], [3.5, 4.0]])
    assert np.allclose(WorkPlane.from_facade(f).to_xyz(uv), uv_to_xyz(f, uv))


def test_dxf_named_ucs():
    import ezdxf
    u = UCS.from_rotation([10, 20, 0], 45, name="Façade 1")
    out = TMP / "scu.dxf"
    dxf_io.write_dxf(out, _sample_entities(), ucs=u)
    assert dxf_io.audit_dxf(out) == 0
    doc = ezdxf.readfile(str(out))
    entry = doc.ucs.get(dxf_io.dxf_ucs_name(u.name))
    assert np.allclose(entry.dxf.origin, [10, 20, 0])
    assert np.allclose(entry.dxf.xaxis, u.x)


def test_navcube_views():
    from lidar_app.navcube import REGIONS, region_name, view_vectors
    assert len(REGIONS) == 26
    d, up = view_vectors((0, 0, 1))
    assert np.allclose(d, [0, 0, 1]) and np.allclose(up, [0, 1, 0])
    d, up = view_vectors((0, -1, 0))
    assert np.allclose(d, [0, -1, 0]) and np.allclose(up, [0, 0, 1])
    u = UCS.from_rotation([0, 0, 0], 90)
    d, _ = view_vectors((1, 0, 0), u)        # Droite du SCU = +Y du SCG
    assert np.allclose(d, [0, 1, 0])
    assert region_name((0, 0, 1)) == "Dessus"
    assert region_name((1, -1, 0)) == "Avant / Droite"


# ----------------------------------------------------- rendu (optionnel)
_PROBE = """
import pyvista as pv
pl = pv.Plotter(off_screen=True, window_size=(64, 48))
pl.add_mesh(pv.Sphere())
assert pl.screenshot(return_img=True).std() > 0
"""


def _offscreen_plotter():
    # VTK peut faire planter le processus sans contexte OpenGL : on sonde
    # d'abord dans un sous-processus.
    if "probe" not in _CACHE:
        import subprocess
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True,
                           text=True, timeout=120)
        _CACHE["probe"] = r.returncode == 0
    if not _CACHE["probe"]:
        raise Skip("rendu hors écran indisponible (pas de contexte OpenGL)")
    try:
        import pyvista as pv
        pl = pv.Plotter(off_screen=True, window_size=(640, 480))
        pl.add_mesh(pv.Sphere())
        img = pl.screenshot(return_img=True)
        pl.clear()
        assert img is not None
        return pl
    except Exception as exc:  # pas de contexte OpenGL
        raise Skip(f"rendu hors écran indisponible : {exc}")


def test_scene_offscreen():
    from lidar_app.viewer import LidarScene
    pl = _offscreen_plotter()
    scene = LidarScene(pl)
    scene.set_cloud(sample_cloud())
    scene.set_facades(facades())
    scene.set_entities(_sample_entities())
    scene.move_cut("z", +1)          # active la coupe Z
    z0 = scene.position["z"]
    scene.move_cut("z", +1)
    assert abs(scene.position["z"] - z0 - scene.step) < 1e-9
    assert scene.visible_mask().sum() < len(sample_cloud())
    scene.set_cut("full")
    assert scene.visible_mask().all()
    scene.toggle_facades()
    assert not scene.show_facades
    img = pl.screenshot(str(TMP / "vue.png"), return_img=True)
    assert img.std() > 0
    pl.close()


def test_navcube_offscreen():
    from lidar_app.navcube import REGIONS
    from lidar_app.viewer import LidarScene
    pl = _offscreen_plotter()
    scene = LidarScene(pl)
    cube = scene.enable_navcube()
    scene.set_cloud(sample_cloud())
    pl.render()
    w, h = pl.window_size
    # Le centre du cube (coin haut droit) est cliquable.
    x0, y0, x1, y1 = cube.renderer.GetViewport()
    cx, cy = int((x0 + x1) / 2 * w), int((y0 + y1) / 2 * h)
    region = cube.region_at(cx, cy)
    assert region in REGIONS, region
    cube.apply_view((0, 0, 1))                 # clic sur « HAUT »
    cam = pl.renderer.GetActiveCamera()
    assert np.allclose(cam.GetDirectionOfProjection(), [0, 0, -1], atol=1e-6)
    pl.render()
    assert cube.region_at(cx, cy) == (0, 0, 1)
    # SCU tourné de 90° : la vue de droite regarde vers −Y du SCG.
    scene.set_ucs(UCS.from_rotation(sample_cloud().bounds[0], 90))
    scene.set_view((1, 0, 0))
    assert np.allclose(cam.GetDirectionOfProjection(), [0, -1, 0], atol=1e-6)
    scene.move_cut("z", +1)
    assert 0 < scene.visible_mask().sum() < len(sample_cloud())
    img = pl.screenshot(str(TMP / "navcube.png"), return_img=True)
    assert img.std() > 0
    pl.close()


def test_main_window_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _offscreen_plotter().close()
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from lidar_app.main_window import MainWindow
        win = MainWindow()
    except Exception as exc:
        raise Skip(f"fenêtre Qt/VTK indisponible : {exc}")
    win.open_file(str(TMP / "sample.laz"))
    win.run_detection()
    assert win.lst_fac.count() == 4
    win.scene.move_cut("x", 1)
    assert win.cb_cut.currentData() == "x"
    win.lst_fac.setCurrentRow(0)
    win.digitized = _sample_entities()[4:]
    win.scene.set_entities(win.digitized)
    assert len(win._export_list()) == 6
    win.ucs_facade(vertical=False)
    assert not win.scene.ucs.is_world and "Façade" in win.lb_ucs.text()
    win.ucs_world()
    assert win.scene.ucs.is_world
    win.close()
    app.processEvents()


def main() -> int:
    tests = [(n, f) for n, f in globals().items()
             if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK      {name}")
        except Skip as s:
            skipped += 1
            print(f"IGNORÉ  {name} ({s})")
        except Exception as exc:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"ÉCHEC   {name}: {exc!r}")
    print(f"\n{len(tests) - failed - skipped} réussi(s), {skipped} ignoré(s), "
          f"{failed} échec(s)")
    return 1 if failed else 0


# Intégration pytest (uniquement quand le fichier est collecté par pytest).
if "pytest" in sys.modules:
    import pytest

    def _wrap(fn):
        def inner():
            try:
                fn()
            except Skip as s:
                pytest.skip(str(s))
        inner.__name__ = fn.__name__
        return inner

    for _n in [n for n in list(globals()) if n.startswith("test_")]:
        globals()[_n] = _wrap(globals()[_n])

if __name__ == "__main__":
    sys.exit(main())
