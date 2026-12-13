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
from lidar_app.digitize import (DigitizerCore, auto_resolution,  # noqa: E402
                                default_depth_range, facade_band)
from lidar_app.relief import (depth_at, depth_grid, depth_grid_fine,  # noqa: E402
                              facade_band_indices,
                              facade_depth, fill_gaps, hillshade, relief_rgba,
                              slice_mask, world_file_lines, write_orthoimage)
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


# ------------------------------------------------------------- relief
def relief_cloud():
    """Bâtiment avec vitrages en retrait de 20 cm, petits bois et appuis."""
    if "relief" not in _CACHE:
        xyz, _, _ = demo_data.make_building(relief=True)
        _CACHE["relief"] = (xyz, detect_facades(xyz))
    return _CACHE["relief"]


def test_relief_detail_planes_not_facades():
    """Le plan des vitrages en retrait n'est pas pris pour une 5e façade."""
    xyz, fs = relief_cloud()
    assert len(fs) == 4, [f.label() for f in fs]
    # Sans le filtre, le plan des vitrages/petits bois ressort.
    more = detect_facades(xyz, detail_dist=0)
    assert len(more) == 5, [f.label() for f in more]


def test_relief_band_keeps_recessed_glazing():
    xyz, fs = relief_cloud()
    f = [f for f in fs if abs(f.azimuth - 180) < 5][0]  # façade Y = Y0
    d_inliers = facade_depth(xyz[f.indices], f)
    assert np.all(np.abs(d_inliers) < 0.05)  # le plan RANSAC seul : rien
    idx = facade_band_indices(xyz, f, front=0.3, back=0.5)
    assert set(f.indices.tolist()) <= set(idx.tolist())
    d = facade_depth(xyz[idx], f)
    assert d.min() >= -0.5 and d.max() <= 0.3
    glass = np.abs(d + demo_data.GLASS_DEPTH) < 0.03
    bars = np.abs(d + demo_data.BAR_DEPTH) < 0.015
    sills = np.abs(d - demo_data.SILL_PROJ) < 0.02
    assert glass.sum() > 300 and bars.sum() > 300 and sills.sum() > 100
    # Petite bande : les vitrages disparaissent.
    idx2 = facade_band_indices(xyz, f, front=0.05, back=0.05, chunk=50_000)
    assert np.all(np.abs(facade_depth(xyz[idx2], f)) <= 0.05)
    pts, dd = facade_band(f, xyz, 0.3, 0.5)
    assert len(pts) == len(idx) and np.allclose(dd, d)
    lo, hi = default_depth_range(d)
    assert -0.5 <= lo <= -0.15 and 0.02 <= hi <= 0.1, (lo, hi)


def test_relief_grid_and_depth_at():
    xyz, fs = relief_cloud()
    f = [f for f in fs if abs(f.azimuth - 180) < 5][0]
    idx = facade_band_indices(xyz, f)
    pts = xyz[idx]
    d = facade_depth(pts, f)
    plane = WorkPlane.from_facade(f)
    uv = plane.project(pts)
    # Un point de vitrage, puis le mur plein entre deux niveaux (Z = 3 m).
    g = uv[np.abs(d + demo_data.GLASS_DEPTH) < 0.01][0]
    back = depth_at(uv, d, g[0], g[1], radius=0.1, stat="back")
    assert abs(back + demo_data.GLASS_DEPTH) < 0.03, back
    wall = depth_at(uv, d, g[0], 3.0, radius=0.2)
    assert wall is not None and abs(wall) < 0.03, wall
    assert depth_at(uv, d, 1e6, 0) is None
    grid, ext = depth_grid(uv, d, res=0.1, stat="front")
    assert grid.shape == (int(np.ceil((ext[3] - ext[2]) / 0.1)),
                          int(np.ceil((ext[1] - ext[0]) / 0.1)))
    assert np.nanmin(grid) < -0.1 and np.nanmax(grid) > 0.03
    gb, _ = depth_grid(uv, d, res=0.1, stat="back", bounds=ext)
    gm, _ = depth_grid(uv, d, res=0.1, stat="mean", bounds=ext)
    ok = ~np.isnan(grid)
    assert np.all(gb[ok] <= gm[ok] + 1e-9) and np.all(gm[ok] <= grid[ok] + 1e-9)
    assert 0.01 <= auto_resolution(uv) <= 0.5
    sh = hillshade(grid, 0.1, exaggeration=5)
    assert sh.shape == grid.shape and np.nanmax(sh) <= 1 and np.nanmin(sh) >= 0


def test_relief_small_helpers():
    g = np.array([[1.0, 1.0, 1.0], [1.0, np.nan, 1.0], [1.0, 1.0, 1.0]])
    assert np.allclose(fill_gaps(g), 1.0)
    big_hole = np.full((7, 7), np.nan)
    big_hole[0, 0] = 1.0
    assert np.isnan(fill_gaps(big_hole)[3, 3])  # grand vide : laissé vide
    uv = np.array([[0.05, 0.05], [0.06, 0.04], [0.95, 0.95]])
    grid, ext = depth_grid(uv, np.array([-0.2, 0.1, 0.0]), res=0.5,
                           bounds=(0, 1, 0, 1))
    assert grid.shape == (2, 2) and grid[0, 0] == 0.1 and np.isnan(grid[0, 1])
    grid, _ = depth_grid(uv, np.array([-0.2, 0.1, 0.0]), res=0.5,
                         stat="back", bounds=(0, 1, 0, 1))
    assert grid[0, 0] == -0.2
    # Croissance : bords sans blocs, grands vides gardés.
    from lidar_app.relief import grow_fill
    g = np.full((20, 20), np.nan)
    g[10, 10] = 1.0
    out = grow_fill(g, 3)
    assert np.allclose(out[7:14, 7:14], 1.0) and np.isnan(out[0, 0])
    # Grille fine : un point tous les 10 cm, pixels de 2 cm sans trous.
    uu, vv = np.meshgrid(np.arange(0, 2, 0.1) + 0.05, np.arange(0, 1, 0.1) + 0.05)
    uv2 = np.column_stack([uu.ravel(), vv.ravel()])
    dd = np.where(uv2[:, 0] > 1, -0.2, 0.0)
    raw, _ = depth_grid(uv2, dd, 0.02)
    fine, ext = depth_grid_fine(uv2, dd, 0.02, 0.1)
    assert np.isnan(raw).mean() > 0.9 and not np.isnan(fine).any()
    assert fine.shape == raw.shape
    col = np.searchsorted(np.linspace(ext[0], ext[1], fine.shape[1] + 1), 1.5) - 1
    assert np.allclose(fine[:, col], -0.2)
    assert slice_mask(np.array([0.9, 1.0, 1.2]), 1.0, 0.25).tolist() == \
        [True, True, False]


def test_digitizer_depth():
    """Sommets saisis à une profondeur : décalés perpendiculairement au mur."""
    xyz, fs = relief_cloud()
    f = fs[0]
    d = DigitizerCore(f)
    for u, v in [(0, 1), (1, 1), (1, 2)]:
        d.add_vertex(u, v, -0.2)
    assert d.finish()
    d.set_mode("line")
    d.add_vertex(0, 3, 0.05)
    d.add_vertex(2, 3)
    assert d.finish()
    d.undo()
    assert len(d.current) == 2 and d.current[0][2] == 0.05
    assert d.finish()
    poly, line = d.entities()
    assert np.allclose(facade_depth(poly.points, f), -0.2)
    assert poly.properties["profondeur"] == -0.2
    assert np.allclose(WorkPlane.from_facade(f).project(poly.points),
                       [(0, 1), (1, 1), (1, 2)])
    assert np.allclose(facade_depth(line.points, f), [0.05, 0])
    assert line.properties["profondeur_min"] == 0.0


def test_relief_dialog_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from lidar_app.digitize import DISPLAY_MODES, _dialog_class
    except Exception as exc:
        raise Skip(f"Qt indisponible : {exc}")
    xyz, fs = relief_cloud()
    f = [f for f in fs if abs(f.azimuth - 180) < 5][0]
    pts, depth = facade_band(f, xyz)
    plane = WorkPlane.from_facade(f)
    dlg = _dialog_class()(plane, pts, depth=depth)
    for i in range(len(DISPLAY_MODES)):
        dlg.cb_display.setCurrentIndex(i)
    dlg.ck_clip.setChecked(True)
    dlg.ck_prof.setChecked(True)
    assert dlg.ax_prof is not None
    uv = plane.project(pts)
    g = uv[np.abs(depth + demo_data.GLASS_DEPTH) < 0.01][0]
    dlg.cb_zmode.setCurrentIndex(4)  # le plus en retrait
    assert abs(dlg.vertex_depth(*g) + demo_data.GLASS_DEPTH) < 0.03
    dlg.cb_zmode.setCurrentIndex(1)
    dlg.sp_zfix.setValue(-0.12)
    assert dlg.vertex_depth(0, 0) == -0.12
    dlg.cb_zmode.setCurrentIndex(0)
    assert dlg.vertex_depth(*g) == 0.0
    dlg.close()
    app.processEvents()


def test_orthoimage_png_and_world_file():
    import matplotlib.image as mpimg
    grid = np.array([[-0.2, 0.0, np.nan], [0.0, 0.05, 0.0]])  # ligne 0 = bas
    rgba = relief_rgba(grid, -0.3, 0.3)
    assert rgba.shape == (2, 3, 4) and rgba.dtype == np.uint8
    assert rgba[1, 2, 3] == 0 and rgba[0, 0, 3] == 255  # vide : transparent
    assert rgba[1, 0, 2] > rgba[1, 0, 0]  # retrait (bas gauche) : bleu
    from lidar_app.relief import splat_points
    rgb, e = splat_points(np.array([[0, 0], [0.0005, 0.0002], [0.01, 0.005]]),
                          np.array([0.0, -0.2, 0.0]), 0.001, -0.3, 0.02)
    assert rgb.shape == (6, 11, 4) and np.allclose(e, (0, 0.011, -0.001, 0.005))
    assert rgb[0, 0, 3] == 0 and rgb[-1, 0, 3] == 255  # pas de point : transparent
    white, _ = splat_points(np.array([[0, 0], [0.01, 0.005]]), np.zeros(2),
                            0.001, -0.3, 0.02, background=(255, 255, 255))
    assert white.shape == (6, 11, 3) and tuple(white[0, 0]) == (255, 255, 255)
    assert rgb[-1, 0, 2] > 150 and rgb[-1, 0, 0] == 0  # mur (front) : bleu
    from lidar_app.relief import auto_point_px, point_spacing
    rng = np.random.default_rng(0)
    pts_r = rng.uniform(0, 1, (40_000, 2))  # espacement 5 mm
    assert abs(point_spacing(pts_r) - 0.005) < 0.0005
    assert auto_point_px(pts_r, 0.001) in (12, 13)
    big, _ = splat_points(pts_r, np.zeros(len(pts_r)), 0.001, -0.3, 0.02,
                          point_px=10)
    assert (big[..., 3] == 0).mean() < 0.03
    one, _ = splat_points(pts_r, np.zeros(len(pts_r)), 0.001, -0.3, 0.02)
    assert (one[..., 3] == 0).mean() > 0.9
    rgb, _ = splat_points(np.array([[0, 0], [0.0005, 0.0002]]),
                          np.array([0.0, -0.28]), 0.001, -0.3, 0.02,
                          stat="back")
    assert rgb[-1, 0, 0] > 100  # le plus en retrait : rouge
    gray = relief_rgba(grid, -0.3, 0.3, shade=np.full(grid.shape, 0.5),
                       color=False)
    assert np.all(gray[0, 0, :3] == 128)
    ext = (10.0, 10.3, 2.0, 2.2)
    lines = world_file_lines(ext, 0.1)
    assert float(lines[0]) == 0.1 and float(lines[3]) == -0.1
    assert abs(float(lines[4]) - 10.05) < 1e-9 and abs(float(lines[5]) - 2.15) < 1e-9
    files = write_orthoimage(TMP / "ortho", rgba, ext, 0.1)
    assert files[0].endswith(".png") and files[1].endswith(".pgw")
    back = mpimg.imread(files[0])
    assert back.shape == (2, 3, 4)


def test_relief_dialog_hd_exports():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from lidar_app.digitize import _dialog_class
    except Exception as exc:
        raise Skip(f"Qt indisponible : {exc}")
    import matplotlib.image as mpimg
    xyz, fs = relief_cloud()
    f = [f for f in fs if abs(f.azimuth - 180) < 5][0]
    pts, depth = facade_band(f, xyz)
    plane = WorkPlane.from_facade(f)
    dlg = _dialog_class()(plane, pts, depth=depth)
    assert len(dlg.uv) == len(pts)  # tous les points affichés par défaut
    dlg.sp_maxpts.setValue(50_000)
    assert len(dlg.uv) <= 50_000
    # Largeur en pixels indépendante de la taille de la fenêtre.
    size = tuple(dlg.fig.get_size_inches())
    dlg.cb_display.setCurrentIndex(2)
    dlg.ax.set_xlim(-4.6, -1.4)
    dlg.ax.set_ylim(0.6, 2.5)
    out = dlg.export_view(TMP / "vue.png", dpi=300, width_px=4000)
    h, w = mpimg.imread(out).shape[:2]
    assert abs(w - 4000) <= 2 and h > 1000, (w, h)
    assert tuple(dlg.fig.get_size_inches()) == size  # fenêtre inchangée
    assert dlg._export_res is None
    assert np.allclose(dlg.ax.get_xlim(), (-4.6, -1.4))
    for i in (2, 3, 4):  # relief, relief + ombrage, ombrage seul
        dlg.cb_display.setCurrentIndex(i)
        rgba, ext, res = dlg.orthoimage(0.01, "raster")
        assert res == 0.01
        assert rgba.shape[1] == round((ext[1] - ext[0]) / 0.01)
        assert rgba.shape[1] > 2000  # façade de 20 m (+ marges) à 1 cm
    files = dlg.export_ortho(TMP / "facade.png", 0.02, "raster")
    img = mpimg.imread(files[0])
    assert img.shape[1] == round((ext[1] - ext[0]) / 0.02)
    # Trous comblés automatiquement quand le pixel est plus fin que le nuage.
    assert (img[..., 3] > 0).mean() > 0.6
    # Rendu « points » à 1 mm, TIFF à l'échelle 1:1 (25,4 DPI) + .tfw.
    from PIL import Image
    dlg.ax.set_xlim(-4.6, -1.4)
    files = dlg.export_ortho(TMP / "facade_pts.tif", 0.001, "points")
    assert files[1].endswith(".tfw")
    im = Image.open(files[0])
    assert im.mode == "RGBA" and abs(im.info["dpi"][0] - 25.4) < 0.01
    u_span = np.ptp(plane.project(pts)[:, 0])
    assert abs(im.size[0] - u_span / 0.001) <= 2
    a = np.asarray(im)
    # Nuage de démo peu dense : beaucoup de blanc entre les points, et des
    # pixels bleus (mur, palette arc-en-ciel) et chauds (vitrages en retrait).
    empty = a[..., 3] == 0  # fond transparent
    assert 0.5 < empty.mean() < 1.0
    px = a[~empty]
    assert (px[:, 2] > 150).mean() > 0.5
    assert ((px[:, 0] > 150) & (px[:, 2] < 120)).any()
    png = dlg.export_ortho(TMP / "facade_pts.png", 0.002, "points")
    assert Image.open(png[0]).mode == "RGBA" and png[1].endswith(".pgw")
    dlg.ck_transp.setChecked(False)
    rgb, _, _ = dlg.orthoimage(0.002, "points")
    assert rgb.shape[2] == 3 and (rgb == 255).all(axis=2).any()
    # « Comme l'aperçu » : points agrandis automatiquement, mur sans trous.
    dlg.ck_transp.setChecked(True)
    full, ext2, _ = dlg.orthoimage(0.005, "filled")
    assert dlg._last_point_px > 1
    wall = full[int((ext2[3] - 3.0) / 0.005), :, 3]  # ligne Z = 3 m (mur plein)
    inside = wall[int(1.5 / 0.005):-int(1.5 / 0.005)]
    assert (inside > 0).mean() > 0.97, (inside > 0).mean()
    dlg.sp_ptpx.setValue(1)
    sparse, _, _ = dlg.orthoimage(0.005, "filled")
    assert (sparse[..., 3] > 0).mean() < (full[..., 3] > 0).mean()
    files2 = dlg.export_ortho(TMP / "apercu.tif", 0.01)
    assert len(files2) == 2  # export direct : pas de légende
    from lidar_app.relief import write_legend
    leg = write_legend(TMP / "legende.png", -0.3, 0.2)
    assert Image.open(leg).size[1] > 1000
    tfw = [float(x) for x in Path(files[1]).read_text().split()]
    assert tfw[0] == 0.001 and tfw[3] == -0.001
    dlg.close()
    app.processEvents()


# ------------------------------------------------- tranche 3D de façade
def _south_slice():
    from lidar_app.slice3d import FacadeSlice
    xyz, fs = relief_cloud()
    f = [f for f in fs if abs(f.azimuth - 180) < 5][0]
    return xyz, f, FacadeSlice.build(xyz, f, front=0.3, back=0.5)


def test_slice3d_build_and_frame():
    from lidar_app.slice3d import FacadeFrame
    xyz, f, sl = _south_slice()
    assert len(sl) == len(facade_band_indices(xyz, f, 0.3, 0.5))
    assert sl.depth.min() >= -0.5 and sl.depth.max() <= 0.3
    assert (np.abs(sl.depth + demo_data.GLASS_DEPTH) < 0.03).sum() > 300
    assert -0.5 <= sl.dmin <= -0.15 and 0.02 <= sl.dmax <= 0.1
    fr = FacadeFrame.from_facade(f)
    pts = xyz[sl.indices[:1000]]
    uzd = fr.to_uzd(pts)
    assert np.allclose(uzd[:, 2], sl.depth[:1000], atol=1e-5)
    assert np.allclose(fr.to_xyz(uzd), pts, atol=1e-9)
    assert "façade" in sl.label()


def test_slice3d_pick_on_ray():
    from lidar_app.slice3d import pick_on_ray
    # Deux points alignés sur le rayon (mur à y=0, vitrage à y=0,2) et un
    # point décalé : vu depuis y=-10, le visible est le mur.
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.5, 0.0, 0.0]])
    o, d = np.array([0.0, -10.0, 0.001]), np.array([0.0, 1.0, 0.0])
    assert pick_on_ray(pts, o, d, 5, px_size=0.01) == 0
    assert pick_on_ray(pts, o, d, 5, px_size=0.01, chunk=1) == 0
    # Le plus proche du rayon : égalité entre 0 et 1, puis le décalage.
    o2 = np.array([0.0, -10.0, 0.0])
    assert pick_on_ray(pts[1:], o2, d, 5, px_size=0.01, prefer="nearest") == 0
    assert pick_on_ray(pts, np.array([0.45, -10, 0]), d, 10, 0.01) == 2
    # Trop loin du curseur : rien ; derrière la caméra : rien.
    assert pick_on_ray(pts, np.array([5.0, -10, 0]), d, 5, 0.01) is None
    assert pick_on_ray(pts, o, -d, 5, 0.01) is None
    # Perspective : la tolérance grandit avec la distance.
    assert pick_on_ray(pts, np.array([0.0, -10, 0.05]), d, 5, 0, 0.001) == 0
    assert pick_on_ray(pts, np.array([0.0, -1, 0.05]), d, 5, 0, 0.001) is None


def test_slice3d_digitizer_and_dxf():
    from lidar_app.slice3d import FacadeFrame, SliceDigitizer
    _, f, _ = _south_slice()
    fr = FacadeFrame.from_facade(f)
    d = SliceDigitizer(f, layer="FENETRES")
    corners = [(1.0, 1.0, -0.2), (2.0, 1.02, -0.18), (2.01, 2.4, -0.21),
               (1.0, 2.4, -0.2)]
    for c in corners:
        d.add_point(fr.to_xyz(c)[0])
    e = d.finish()
    assert e is not None and e.closed and e.layer == "FENETRES"
    assert np.allclose(fr.to_uzd(e.points), corners, atol=1e-9)  # 3D réel
    assert "profondeur_min" in e.properties
    # Profondeur du 1er sommet + ortho : contour plan et rectangle exact.
    d.depth_rule, d.ortho = "first", True
    for c in corners:
        d.add_point(fr.to_xyz(c)[0])
    d.add_point(fr.to_xyz(corners[0])[0])  # retour au départ : pas de doublon
    e2 = d.finish()
    uzd = fr.to_uzd(e2.points)
    assert len(uzd) == 4 and np.allclose(uzd[:, 2], -0.2)
    assert e2.properties["profondeur"] == -0.2
    assert np.isclose(uzd[1, 1], 1.0) and np.isclose(uzd[2, 0], 2.0)
    # Profondeur fixe, polyligne, sommet manquant puis annulations.
    d.depth_rule, d.fixed_depth, d.ortho = "fixed", 0.05, False
    d.set_mode("line")
    d.add_point(fr.to_xyz([0, 3, 0])[0])
    assert d.finish() is None and len(d.current) == 1
    d.add_point(fr.to_xyz([5, 3, -0.4])[0])
    e3 = d.finish()
    assert not e3.closed and np.allclose(fr.to_uzd(e3.points)[:, 2], 0.05)
    assert len(d.vertices()) == 4 + 4 + 2
    d.undo()                      # rouvre la polyligne
    assert len(d.current) == 2 and len(d.done) == 2
    d.cancel()
    assert not d.current
    assert "profondeur" in d.describe(e.points[0])
    path = TMP / "tranche.dxf"
    dxf_io.write_dxf(path, d.done)
    assert dxf_io.audit_dxf(path) == 0
    back = dxf_io.read_entities(path)
    assert [b.layer for b in back] == ["FENETRES", "FENETRES"]
    assert np.allclose(back[0].points, e.points)
    import ezdxf
    assert ezdxf.readfile(str(path)).layers.get("FENETRES").color == 4


def test_slice3d_scene_offscreen():
    from lidar_app.core import PointCloud
    from lidar_app.viewer import LidarScene
    xyz, f, sl = _south_slice()
    pl = _offscreen_plotter()
    scene = LidarScene(pl)
    scene.set_cloud(PointCloud(xyz=xyz))
    scene.set_facades(relief_cloud()[1])
    scene.set_slice(sl)
    assert scene.visible_mask().sum() == len(sl)
    assert "tranche" in scene.status_text()
    cam = pl.renderer.GetActiveCamera()
    assert np.allclose(cam.GetDirectionOfProjection(), -f.normal, atol=1e-6)
    pl.render()
    # Un point de la tranche projeté à l'écran est retrouvé par le clic.
    target = scene.slice_points()[len(sl) // 2]
    ren = pl.renderer
    ren.SetWorldPoint(*(target - scene._offset), 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    p = scene.pick_slice_point(x, y, radius_px=3)
    assert p is not None and np.linalg.norm((p - target)[[0, 2]]) < 0.15
    scene.set_sketch([target, target + [1, 0, 0]])
    img = pl.screenshot(str(TMP / "tranche.png"), return_img=True)
    assert img.std() > 0
    scene.set_slice(None)
    assert scene.visible_mask().all()
    pl.close()


def test_slice3d_main_window_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _offscreen_plotter().close()
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from lidar_app.main_window import MainWindow
        win = MainWindow()
    except Exception as exc:
        raise Skip(f"fenêtre Qt/VTK indisponible : {exc}")
    path = TMP / "relief.laz"
    if not path.exists():
        demo_data.write_sample(path, relief=True)
    win.plotter.ren_win.SetSize(800, 600)  # fenêtre non affichée
    win.open_file(str(path))
    win.run_detection()
    row = [k for k, f in enumerate(win.scene.facades)
           if abs(f.azimuth - 180) < 5][0]
    win.lst_fac.setCurrentRow(row)
    win.slice_isolate()
    sc = win.scene
    assert sc.slice is not None and win.slice_dig is not None
    assert win.act_parallel.isChecked()
    win.cb_layer.setCurrentText("FENETRES")
    win.cb_draw_mode.setCurrentIndex(win.cb_draw_mode.findData("polygon"))
    sc.plotter.render()
    ren = sc.plotter.renderer
    if min(ren.GetSize()) < 10:
        win.close()
        raise Skip("vue 3D sans taille (plateforme Qt hors écran)")
    pts = sc.slice_points()
    picks = pts[np.linspace(0, len(pts) - 1, 4).astype(int)]
    for t in picks:
        ren.SetWorldPoint(*(t - sc._offset), 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        win._on_draw_click(x, y)
    assert len(win.slice_dig.current) == 4 and len(sc.sketch) == 4
    win.slice_draw_undo()
    assert len(win.slice_dig.current) == 3
    win.slice_draw_finish()
    assert len(win.digitized) == 1
    e = win.digitized[0]
    assert e.layer == "FENETRES" and e.closed and len(e.points) == 3
    win.slice_draw_undo()          # rouvre le polygone
    assert not win.digitized and len(win.slice_dig.current) == 3
    win.slice_draw_finish()
    out = TMP / "tranche_win.dxf"
    from lidar_app import dxf_io as dx
    dx.write_dxf(out, win._export_list())
    assert any(b.layer == "FENETRES" for b in dx.read_entities(out))
    win.cb_slice_cmap.setCurrentIndex(1)
    win.slice_auto_scale()
    win.slice_exit()
    assert sc.slice is None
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
