"""Pictures and videos: argument checks, choice of results and image handling, plus real renders when ParaView is there."""

import ast
import importlib.util
import io
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import numpy as np
import pytest
from PIL import Image

from openfoam_mcp import gpu, render
from openfoam_mcp import server as S
from openfoam_mcp.config import Settings
from openfoam_mcp.errors import FoamError


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "ws").mkdir()
    S.configure(Settings(workspace=tmp_path / "ws"))
    return tmp_path / "ws"


def make_case(ws, name="c", times=("0",), split=(), mesh=True, patches=("walls", "wall")):
    c = ws / name
    for root, ts, on in [(c, times, mesh), *((c / f"processor{i}", split, True) for i in range(2 if split else 0))]:
        for t in ts:
            (root / t).mkdir(parents=True)
            (root / t / "U").write_text("internalField uniform (0 0 0);")
        if on:
            (root / "constant" / "polyMesh").mkdir(parents=True)
            (root / "constant" / "polyMesh" / "points").write_text("")
            (root / "constant" / "polyMesh" / "boundary").write_text(
                f"2\n(\n    {patches[0]} {{ type {patches[1]}; nFaces 1; startFace 0; }}\n    sides {{ type empty; nFaces 1; startFace 1; }}\n)\n"
            )
    (c / "system").mkdir()
    return c


# ---------------------------------------------------------------- wind direction of the GPU tunnel


def rotation_to_x(direction):
    """The function of the GPU worker, which cannot be imported without JAX and XLB."""
    tree = ast.parse(gpu.WORKER.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rotation_to_x")
    scope = {"np": np, "math": math}
    exec(compile(ast.Module([node], []), "worker", "exec"), scope)
    return scope["rotation_to_x"](direction)[:3, :3]


@pytest.mark.parametrize("d", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (-1, 1, 0), (-0.2, 1, 0), (-1, -0.01, 0), (3, -4, 0)])
def test_horizontal_wind_keeps_the_body_upright(d):
    m = rotation_to_x(d)
    assert np.allclose(m @ (np.array(d) / np.linalg.norm(d)), [1, 0, 0]) and np.allclose(m @ [0, 0, 1], [0, 0, 1])
    assert np.isclose(np.linalg.det(m), 1)


@pytest.mark.parametrize("d", [(0, 0, 1), (0, 0, -1), (1, 1, 1), (-1, 0, 0.5)])
def test_inclined_wind(d):
    m = rotation_to_x(d)
    assert np.allclose(m @ (np.array(d) / np.linalg.norm(d)), [1, 0, 0]) and np.isclose(np.linalg.det(m), 1)


# ---------------------------------------------------------------- images


def flat(tmp_path, colours):
    out = []
    for i, c in enumerate(colours):
        out.append(tmp_path / f"f{i}.png")
        Image.new("RGB", (160, 90), c).save(out[-1])
    return out


@pytest.mark.parametrize("n,size", [(1, 1), (2, 1), (3, 2), (5, 2)])
def test_contact_sheet_ends_with_the_last_frame(tmp_path, n, size):
    frames = flat(tmp_path, [(10 * i, 0, 0) for i in range(n)])
    sheet = Image.open(io.BytesIO(gpu.contact_sheet(frames)))
    k = min(n, 4) - 1
    assert sheet.size[1] == 450 * size
    assert sheet.getpixel(((k % 2) * 800 + 400, (k // 2) * 450 + 200))[0] == 10 * (n - 1)


def test_stack(tmp_path):
    out = gpu.stack(flat(tmp_path, ["red", "blue"]), tmp_path / "s.png")
    im = Image.open(out)
    assert im.size == (160, 180) and im.getpixel((5, 5)) == (255, 0, 0) and im.getpixel((5, 175)) == (0, 0, 255)


def test_a_failed_encoding_keeps_the_old_video(tmp_path, monkeypatch):
    import imageio.v2 as imageio

    target = tmp_path / "U.mp4"
    target.write_text("old")
    monkeypatch.setattr(imageio, "get_writer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no encoder")))
    with pytest.raises(RuntimeError):
        gpu.encode(flat(tmp_path, ["red"]), target, 24)
    assert target.read_text() == "old" and len(list(tmp_path.glob("*.mp4"))) == 1


# ---------------------------------------------------------------- arguments and sources


@pytest.mark.parametrize(
    "bad", [{"view": "upwards"}, {"view": [0, 0, 0]}, {"slice_normal": "w"}, {"slice_normal": [1, 0]}, {"range": [5]}, {"range": [1, 1]},
            {"zoom": 0}, {"time": "abc"}, {"time": "7"}],
)
def test_wrong_options_are_reported_before_paraview_starts(ws, bad):
    make_case(ws)
    with pytest.raises(FoamError):
        S.render("c", "U", **bad)
    assert not (ws / "c" / "images").exists()


def test_no_mesh(ws):
    c = make_case(ws, mesh=False)
    with pytest.raises(FoamError, match=r"c has no mesh yet: run the mesh generator, e.g. blockMesh\."):
        S.render("c", "U")
    (c / "Allrun").write_text("")
    with pytest.raises(FoamError, match="see Allrun"):
        S.render("c", "U")
    (c / gpu.MARKER).write_text("{}")
    with pytest.raises(FoamError, match="made by gpu_simulate: animate shows"):
        S.render("c", "U")


def test_which_of_two_cases_lacks_the_time(ws):
    make_case(ws, times=("0", "3"))
    make_case(ws, "other")
    with pytest.raises(FoamError, match="other has no results at time 3. Available: .'0'"):
        S.render("c", "U", time="3", compare_case="other")


def test_where_the_results_are(ws):
    c = make_case(ws, times=("0", "0.1"), split=("0", "0.1", "0.2"))
    assert S._picture_source(c, "latest")["decomposed"] and S._picture_source(c, "0.2")["decomposed"]
    assert not S._picture_source(c, "0.10")["decomposed"] and not S._picture_source(c, "first")["decomposed"]
    assert S._picture_source(c, "latest")["empty_patches"] == ["sides"]
    with pytest.raises(FoamError, match="Available: .'0', '0.1', '0.2'"):
        S._picture_source(c, "5")
    assert S._saved_times(c)[1:] == (True, None)


def test_a_mesh_made_in_parallel_is_the_one_to_draw(ws):
    c = make_case(ws, times=(), split=("0", "1"), mesh=False)
    for i in (0, 1):
        (c / f"processor{i}/constant/polyMesh/faces").write_text("")
    for time in ("0", "first", "1", "latest"):
        assert S._picture_source(c, time)["decomposed"]
    (c / "2").mkdir()
    (c / "2" / "U").write_text("")
    with pytest.raises(FoamError, match=r"mesh is only in processor\*/, which has no time 2"):
        S._picture_source(c, "2")


def test_a_mesh_without_results_can_be_drawn_at_time_0(ws):
    c = make_case(ws, times=())
    assert S._picture_source(c, "0") and S._picture_source(c, "latest")
    with pytest.raises(FoamError, match="Nothing has been saved yet"):
        S._picture_source(c, "3")


def test_results_of_an_earlier_parallel_run_are_not_the_latest(ws):
    c = make_case(ws, times=("0", "10"), split=("0", "10", "20"))
    for i, root in enumerate((c / "processor0", c / "processor1", c)):
        for p in root.glob("*0/U"):
            os.utime(p, (1000 + i, 1000 + i))
    (c / "log.foamRun").write_text("Exec   : foamRun\nnProcs : 1\nTime = 10s\nExecutionTime = 1 s\nEnd\n")
    source = S._picture_source(c, "latest")
    assert not source["decomposed"] and "up to 20, but from an earlier run" in source["_notes"]["note"]
    times, split, note = S._saved_times(c)
    assert times == ["0", "10"] and not split and "belong to an earlier run" in note


def test_wedge_patches_are_passed_on(ws):
    source = S._picture_source(make_case(ws, patches=("front", "wedge")), "latest")
    assert source["wedge_patches"] == ["front"] and source["empty_patches"] == ["sides"]


def test_collated_results_cannot_be_drawn(ws):
    c = make_case(ws, times=("0", "0.1"), split=("0", "0.1", "0.2"))
    (c / "processor0").rename(c / "processors2")
    import shutil

    shutil.rmtree(c / "processor1")
    source = S._picture_source(c, "latest")
    assert not source["decomposed"] and "0.2" in source["_notes"]["warning"]
    with pytest.raises(FoamError, match="reconstructPar"):
        S._picture_source(c, "0.2")


def test_a_field_of_the_main_mesh_or_of_a_region_is_found_on_either_side(ws):
    c = make_case(ws, times=("0", "1"), split=("0", "1"))
    procs = [c / "processor0", c / "processor1"]
    for root in (c, *procs):
        (root / "constant/film/polyMesh").mkdir(parents=True)
        (root / "1/film").mkdir()
        for name in ("rho", "film/deltaf"):
            (root / "1" / name).write_text("internalField uniform 1;")
    for name, roots in {"mag(U)": [c], "vorticity": procs, "film/thickness": [c], "film/mag(Uf)": procs}.items():
        for root in roots:
            (root / "1" / name).write_text("internalField uniform 1;")

    def decomposed(field, region=None):
        return S._picture_source(c, "latest", name=S._field_place(c, "latest", field, region))["decomposed"]

    for region in (None, "main mesh", "region0"):
        assert not decomposed("mag(U)", region) and decomposed("vorticity", region)
        assert S.field_stats("c", "mag(U)", region=region)["internal"] == S.field_stats("c", "vorticity", region=region)["internal"] == {"value": 1}
    for region in (None, "film"):
        assert not decomposed("thickness", region) and decomposed("mag(Uf)", region)
        assert decomposed("deltaf", region) == decomposed("rho") == decomposed(None, region) == decomposed("nonsense", region)
    with pytest.raises(FoamError, match="'thickness' not found.*Regions that have it: film"):
        S.field_stats("c", "thickness")
    assert {"mag(U)", "film/thickness"} < set(S._picture_source(c, "latest", name="mag(U)")["files"])


@pytest.mark.parametrize("left_by_the_split", ["constant/cellToRegion", "1/cellToRegion.gz", "processor0/constant/cellToRegion"])
def test_a_field_left_on_the_unsplit_mesh_does_not_hide_newer_ones_of_the_regions(ws, left_by_the_split):
    c = make_case(ws, times=("0", "1"), split=("0", "1"))
    for root in (c, c / "processor0", c / "processor1"):
        (root / "constant/heater/polyMesh").mkdir(parents=True)
        (root / "1/heater").mkdir()
        (root / "1/heater/T").write_text("internalField uniform 1;")
    for name in ("1/T", "1/p", "processor0/1/heater/new", "processor1/1/heater/new"):
        (c / name).write_text("internalField uniform 1;")

    def decomposed(field, region=None):
        return S._picture_source(c, "latest", name=S._field_place(c, "latest", field, region))["decomposed"]

    assert decomposed("new") and not decomposed("T")
    (c / left_by_the_split).write_text("")
    assert decomposed("T") and decomposed("T", "heater")
    assert not decomposed("T", "main mesh") and not decomposed("p")  # no region has p


def test_two_pictures_share_the_exact_colour_range(ws, monkeypatch):
    data = {"a": [101325.04, 101326.46], "b": [101326.54, 101327.96]}
    drawn = []

    def draw(p, timeout=300):
        Image.new("RGB", (40, 20)).save(p["out"])
        drawn.append(p["range"])
        return {"image": p["out"], "color": {"range": [101330, 101330], "exact": p["range"] or data[p["case_name"]]}}

    monkeypatch.setattr(S._app().paraview, "render", draw)
    monkeypatch.setattr(S._app().paraview, "resolve", lambda: None)
    for name in data:
        make_case(ws, name)
    assert S.render("a", "U", compare_case="b")[0]["color"] == {"range": [101330, 101330]}
    assert drawn == [None, None, [101325.04, 101327.96], [101325.04, 101327.96]]
    assert S.render("a", "U")[0]["color"] == {"range": [101330, 101330]}


def test_only_own_pictures_are_pruned():
    ours = ["U_slice_latest_1798042019.png", "U_slice_latest_1798042019_ab12.png"]
    assert all(S._RENDERS.search(n) for n in ours)
    assert not any(S._RENDERS.search(n) for n in ("photo.png", "my_photo_01.png", "U_1798042019.jpg", "x_1798042019_ab12_final.png"))


@pytest.mark.parametrize("kind", ["../victim", "/tmp/victim", "..", "a/b"])
def test_animate_kind_is_not_a_path(ws, kind):
    c = make_case(ws, times=("0", "1", "2"))
    (ws / "victim").mkdir()
    with pytest.raises(FoamError, match="not a field name"):
        S.animate("c", kind=kind)
    assert (ws / "victim").is_dir() and not (c / "animation").exists()


@pytest.mark.parametrize("times, written, drawn", [
    (("0", "1", "2"), ("1", "2"), [1, 2]),
    (("-30", "-20", "0", "10"), ("-20", "0", "10"), [-20, 0, 10]),  # an engine: crank angles
    (("5", "6", "7"), ("5", "6", "7"), [5, 6, 7]),  # purgeWrite has removed what it started from
])
def test_a_film_begins_after_the_initial_fields(ws, monkeypatch, times, written, drawn):
    c, seen = make_case(ws, times=times), []
    for t in written:
        (c / t / "uniform").mkdir()
        (c / t / "uniform" / "time").write_text("")

    def render(p, timeout=300):
        seen.extend(p["sequence"]["times"])
        raise FoamError("enough")

    monkeypatch.setattr(S._app().paraview, "render", render)
    with pytest.raises(FoamError, match="enough"):
        S.animate("c")
    assert seen == drawn


def test_gpu_arguments_are_checked_before_anything_is_deleted(ws, monkeypatch):
    c = make_case(ws)
    (c / gpu.MARKER).write_text("{}")
    (c / "body.stl").write_text("solid x\nendsolid x\n")
    monkeypatch.setattr(S._app().gpu, "python", lambda: "/bin/false")
    stl = str(c / "body.stl")
    for bad in ({"geometry": str(c / "none.stl")}, {"geometry": stl, "fluid": "helium"}, {"geometry": stl, "direction": "up"},
                {"geometry": stl, "direction": "-z", "ground": True}, {"geometry": stl}):
        with pytest.raises(FoamError):
            S.gpu_simulate("c", overwrite=True, **bad)
        assert (c / "body.stl").is_file()


# ---------------------------------------------------------------- the ParaView script, with a stand-in for ParaView


class Data:
    """An array of a source: one range per component."""

    def __init__(self, *ranges):
        self.ranges = ranges

    def GetNumberOfComponents(self):
        return len(self.ranges)

    def GetRange(self, i):
        return self.ranges[i]


def a_source(bounds=(0, 4, 0, 1, -0.5, 0.5), **arrays):
    s = MagicMock(PointData=arrays, CellData=arrays)
    type(s).SliceType = PropertyMock()  # assigning "Plane" makes a plane
    s.GetDataInformation().GetBounds.return_value = bounds
    s.GetDataInformation().GetNumberOfCells.return_value = 8
    return s


@pytest.fixture
def worker(monkeypatch, tmp_path, capsys):
    """A function that runs the script on a made-up case and returns its result; `.pvs` is what it takes for ParaView."""
    pvs = MagicMock()
    monkeypatch.setitem(sys.modules, "paraview", MagicMock(simple=pvs))
    monkeypatch.setitem(sys.modules, "paraview.simple", pvs)
    spec = importlib.util.spec_from_file_location("_pv_render", render.SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.known_presets = lambda: None

    def run(parts, times=(0.0,), arrays=None, thin=(), **params):
        reader = a_source(**(arrays or {}))
        reader.TimestepValues, reader.CellArrays = list(times), []
        reader.GetProperty = lambda name: MagicMock(Available=parts if name == "MeshRegions" else [])
        pvs.OpenFOAMReader.side_effect = lambda **_: reader
        for name in ("Slice", "StreamTracer", "Outline"):
            getattr(pvs, name).side_effect = lambda **_: a_source(**(arrays or {}))
        script.empty_axes = lambda *_: list(thin)
        params = {"foam_file": str(tmp_path / "c.foam"), "out": "x.png", **params}
        monkeypatch.setattr(sys, "argv", ["_pv_render.py", json.dumps(params)])
        try:
            script.main()
        except SystemExit:
            pass
        run.reader = reader
        return json.loads(capsys.readouterr().out.split("OFMCP_RESULT ")[-1])

    run.pvs, run.script = pvs, script
    return run


@pytest.mark.parametrize(
    "files,time,shown",
    [
        (["0/U"], 0.0, ["main mesh", "film"]),  # the gas around a film
        (["0/film/U", "0.5/U", "0.5/film/U"], 0.5, ["main mesh", "film"]),
        (["constant/film/polyMesh/points"], 0.0, ["main mesh", "film"]),  # no fields yet
        (["0/cellToRegion", "0/film/T"], 0.0, ["film"]),  # what splitMeshRegions leaves
        (["0/cellToRegion", "constant/cellToRegion", "0/T", "0/film/T"], 0.0, ["film"]),  # with openfoam.com, initial fields too
        (["constant/cellToRegion.gz", "0/T", "0/film/T"], 0.0, ["film"]),
        (["0/T", "0.5/film/T", "0.5/uniform/time"], 0.5, ["film"]),
    ],
)
def test_the_main_mesh_is_shown_next_to_regions_when_it_is_in_use(worker, tmp_path, files, time, shown):
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("")
    parts = ["internalMesh", "patch/wall", "/film/internalMesh", "/film/patch/wall"]
    rep = worker(parts, times=(time,), mode="mesh")
    assert rep["region"] == shown and rep["regions"] == ["main mesh", "film"]


@pytest.mark.parametrize(
    "files,shown",
    [
        (["constant/cellToRegion", "0/T", "0/film/T"], ["film"]),  # what the regions got their initial fields from
        (["0/cellToRegion", "0/T.gz", "0/film/T.gz"], ["film"]),
        (["constant/cellToRegion", "0/T", "0/film/p"], "main mesh"),  # no region has it
        (["0/T", "0/film/T"], "main mesh"),  # the gas around a film
    ],
)
@pytest.mark.parametrize("root", ["", "processor0/"])
def test_the_mesh_that_a_field_is_shown_on(worker, tmp_path, files, shown, root):
    for f in files:
        (tmp_path / root / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / root / f).write_text("")
    parts = ["internalMesh", "patch/wall", "/film/internalMesh", "/film/patch/wall"]
    assert worker(parts, arrays={"T": Data((0, 1))}, field="T", decomposed=bool(root))["region"] == shown


@pytest.mark.parametrize(
    "files,region,error",
    [
        (["T", "film/h"], "film", "'T' not found at t=0. Available fields: ['U']"),
        (["film/T"], "main mesh", "'T' not found"),
        (["U", "film/h"], None, "'T' not found"),
        (["T", "film/T"], "film", "cannot read T"),
        (["film/T"], None, "cannot read T"),
        (["T", "film/h"], None, "cannot read T"),
        (["T"], "region0", "cannot read T"),
    ],
)
def test_a_field_that_the_region_lacks_is_not_called_unreadable(worker, tmp_path, files, region, error):
    for f in files:
        (tmp_path / "0" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "0" / f).write_text("")
    parts = ["internalMesh", "patch/wall", "/film/internalMesh", "/film/patch/wall"]
    assert error in worker(parts, arrays={"U": Data((0, 1))}, field="T", files=files, region=region)["error"]


def test_choosing_the_main_mesh(worker):
    parts = ["internalMesh", "patch/wall", "/film/internalMesh", "/film/patch/wall"]
    for name in ("main mesh", "region0"):
        assert worker(parts, mode="mesh", region=name)["region"] == "main mesh"
    assert worker(parts, mode="mesh", region="film")["region"] == ["film"]
    assert "['main mesh', 'film']" in worker(parts, mode="mesh", region="gas")["error"]
    assert "has one mesh" in worker(["internalMesh"], mode="mesh", region="gas")["error"]


@pytest.mark.parametrize(
    "data,reported,digits",
    [
        ((0, 3.52471234), [0, 3.5247], 5),
        ((-24383.123, 12654.321), [-24383, 12654], 5),
        ((297.0125, 297.2975), [297.012, 297.298], 6),
        ((101325.0390625, 101326.4609375), [101325.04, 101326.46], 8),
        ((100000.0078125, 100000.390625), [100000.008, 100000.391], 9),
        ((101325, 101325.0078125), [101325, 101325.008], 9),
        ((101325.1015625, 101325.1015625), [101325.1, 101325.1], 5),
        ((0, 0), [0, 0], 5),
        ((0, math.inf), [0, math.inf], 5),
    ],
)
def test_the_ends_of_a_colour_range_can_be_told_apart(worker, data, reported, digits):
    bar = worker.pvs.GetScalarBar.return_value
    bar.AutomaticLabelFormat = 1
    color = worker(["internalMesh"], arrays={"p": Data(data)}, field="p")["color"]
    assert color["range"] == color["data_range"] == reported and color["exact"] == list(data)
    assert bar.RangeLabelFormat == f"%-#.{digits}g" and bar.AutomaticLabelFormat == (digits <= 6)
    color = worker(["internalMesh"], arrays={"p": Data(data)}, field="p", range=[101321, 101327.5])["color"]
    assert color["range"] == [101321, 101327.5] and color["data_range"] == reported


@pytest.mark.parametrize("width,labels", [(1400, 4), (900, 4), (600, 2), (100, 0)])
def test_long_labels_of_a_colour_bar_do_not_run_into_each_other(worker, width, labels):
    bar = worker.pvs.GetScalarBar.return_value
    worker(["internalMesh"], arrays={"p": Data((101324.5, 101325.25))}, field="p", width=width)
    ticks = [101324.5, *bar.CustomLabels, 101325.25]
    assert len(ticks) == labels + 2 and bar.UseCustomLabels == 1 and bar.LabelFormat == "%-.9g"
    assert np.allclose(np.diff(ticks), 0.75 / (labels + 1))


def front(empty_at, peak_at):
    """An iso-surface coloured by C, which is 1..2 except at one time, and which does not exist at some times."""
    s = a_source()

    def update(t):
        s.PointData = s.CellData = {} if t in empty_at else {"C": Data((1, 10 if t == peak_at else 2))}

    s.UpdatePipeline.side_effect = update
    return s


@pytest.mark.parametrize("empty_at", [(), (1, 13, 14), range(1, 15)])
def test_one_colour_range_for_the_whole_film(worker, tmp_path, empty_at):
    worker.pvs.Contour.side_effect = lambda **_: front(empty_at, 6)
    times = list(range(1, 15))
    options = {"field": "C", "mode": "contour", "contour_field": "T", "iso_value": 0.0, "sequence": {"times": times, "dir": str(tmp_path)}}
    arrays = {"C": Data((1, 2)), "T": Data((-1, 1))}
    rep = worker(["internalMesh"], times, arrays, **options)
    if len(empty_at) == len(times):
        assert "at any of these times" in rep["error"]
        return
    assert rep["color"]["range"] == [1, 10]
    assert worker(["internalMesh"], times, arrays, **options, range=[0, 5])["color"]["range"] == [0, 5]


def test_overlay_of_a_2d_case_is_not_behind_the_domain(worker):
    def domain_drawn(**kw):
        worker.pvs.Show.reset_mock()
        rep = worker(["internalMesh", "patch/sides", "patch/body"], arrays={"T": Data((0, 1))}, thin=[2], empty_patches=["sides"], field="T", **kw)
        assert rep["mode"] == "surface" and rep["is_2d"]
        return any(c.args[0] is worker.reader for c in worker.pvs.Show.call_args_list)

    assert domain_drawn() and not domain_drawn(overlay_patches=["body"])


def test_streamlines_of_a_wedge_start_in_its_mid_plane(worker):
    parts, arrays = ["internalMesh", "patch/front"], {"U": Data((0, 1), (0, 1), (0, 1))}
    rep = worker(parts, arrays=arrays, thin=[2], wedge_patches=["front"], field="U", mode="streamlines")
    assert [round(p[2], 3) for p in rep["seed_line"]] == [0, 0] and not rep["is_2d"]
    rep = worker(parts, arrays=arrays, field="U", mode="streamlines")
    assert [round(p[2], 3) for p in rep["seed_line"]] == [-0.499, 0.499]


@pytest.mark.parametrize("towards", [(-1, 1, -1), (-1, 0, -0.2), (0, 0, -1), (1, 0.5, 0.7)])
@pytest.mark.parametrize("size", [(1, 1, 1), (10, 3, 3), (4, 4, 0.1)])
def test_iso_view_shows_the_whole_box_above_the_colour_bar(worker, towards, size):
    f = np.array(towards) / np.linalg.norm(towards)
    up = [0, 1, 0] if abs(f[2]) > 0.99 else [0, 0, 1]
    boxes = [([5, 5, 5], [5 + v / 2 for v in size]), ([5 + v / 2 for v in size], [5 + v for v in size])]

    def seen(points, zoom):
        eye, focus, angle = worker.script.fit_camera(boxes, list(f), up, 1.75, -0.68, zoom)
        assert np.allclose(np.cross(np.subtract(focus, eye), f), 0)
        right = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
        d = np.array(points) - eye
        assert (d @ f > 0).all()
        return np.stack([d @ right / 1.75, d @ np.cross(right, f)], 1) / (d @ f)[:, None] / math.tan(math.radians(angle / 2))

    corners = seen([[5 + a * size[0], 5 + b * size[1], 5 + c * size[2]] for a in (0, 1) for b in (0, 1) for c in (0, 1)], 1.0)
    assert np.abs(corners[:, 0]).max() < 0.951 and corners[:, 1].min() > -0.681 and corners[:, 1].max() < 0.901
    margins = [0.95 - np.abs(corners[:, 0]).max(), max(0.68 + corners[:, 1].min(), 0.9 - corners[:, 1].max())]
    assert min(margins) < 1e-6  # and as large as possible
    middle = [[5 + v / 2 for v in size]]
    assert np.allclose(seen(middle, 1.0), seen(middle, 3.0))


# ---------------------------------------------------------------- with ParaView and OpenFOAM


@pytest.mark.integration
def test_real_renders(tmp_path_factory):
    app = S.configure(Settings(workspace=tmp_path_factory.mktemp("ws"), wait_seconds=300))
    try:
        app.foam, app.paraview.resolve()
    except FoamError as e:
        pytest.skip(str(e)[:200])
    if not app.foam.uses_foam_run:
        pytest.skip("needs an openfoam.org tutorial")
    S.create_case("p", "incompressibleFluid/pitzDailySteady")
    S.run("p", "blockMesh")
    S.set_dict("p", "system/controlDict", {"endTime": "20", "writeInterval": "10"})
    S.run("p", "foamRun")
    S.post_process("p", "vorticity")  # exists at the last time only
    from concurrent.futures import ThreadPoolExecutor

    calls = [
        {"field": "vorticity", "component": "Z", "range": [-100, 100]},
        {"field": "U", "slice_normal": "x", "mode": "slice"},
        {"field": "U", "slice_normal": "z", "mode": "slice"},
        {"field": "p", "mode": "patches"},
        {"field": "p", "range": [101325.1, 101326.2]},
        {"field": "U", "mode": "contour", "contour_field": "p", "iso_value": 0.0},
        {"mode": "mesh"},
        {"field": "U", "time": "10", "compare_time": "20"},
    ]
    wrong = [
        ({"field": "U", "mode": "contour", "contour_field": "p", "iso_value": 1e9}, "does not occur"),
        ({"field": "nope"}, "Available fields"),
        ({"field": "U", "colormap": "nope"}, "Unknown colormap"),
    ]

    def refused(kw):
        with pytest.raises(FoamError) as e:
            S.render("p", **kw)
        return str(e.value)

    with ThreadPoolExecutor(4) as pool:
        film = pool.submit(S.animate, "p", fps=4)
        pictures = [pool.submit(S.render, "p", **kw) for kw in calls]
        errors = [pool.submit(refused, kw) for kw, _ in wrong]
        results = [f.result() for f in pictures]
    for error, (_, message) in zip(errors, wrong, strict=True):
        assert message in error.result()
    paths = [r[0]["image"] for r in results]
    assert len(set(paths)) == len(paths)
    for path in paths:
        assert np.asarray(Image.open(path).convert("RGB")).std() > 3, path  # not blank
    assert results[4][0]["color"]["range"] == [101325.1, 101326.2]
    assert results[0][0]["color"]["data_range"] != [-100, 100] and results[0][0]["is_2d"]
    pictures = results[-1][0]["pictures"]
    assert [p["time"] for p in pictures] == [10, 20] and pictures[0]["color"]["range"] == pictures[1]["color"]["range"]
    rep, _ = film.result()
    assert rep["frames"] == 2 and Path(rep["video"]).stat().st_size > 1000
