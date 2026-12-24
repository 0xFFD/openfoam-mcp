"""geometry_info, flow_calculator, validate_case and compare_cases, without OpenFOAM."""

import gzip
import math
import os
import struct

import numpy as np
import pytest

from openfoam_mcp import compare, fields, flowcalc, geometry, mesh, validate
from openfoam_mcp.errors import FoamError

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]


def ascii_stl(faces=FACES, points=CUBE, name="cube"):
    rows = [f"solid {name}"]
    for f in faces:
        rows += ["facet normal 0 0 0", "outer loop", *("vertex {:g} {:g} {:g}".format(*points[i]) for i in f), "endloop", "endfacet"]
    return "\n".join([*rows, f"endsolid {name}", ""])


def binary_stl(faces=FACES, points=CUBE):
    # Exporters may well start a binary file with the word that marks an ASCII one.
    body = b"".join(struct.pack("<12fH", 0, 0, 0, *points[list(f)].ravel(), 0) for f in faces)
    return b"solid cube".ljust(80) + struct.pack("<I", len(faces)) + body


# ---------------------------------------------------------------- geometry


@pytest.mark.parametrize("kind", ["ascii", "binary", "obj", "obj.gz"])
def test_cube_in_every_format(tmp_path, kind):
    obj = "\n".join(["v {:g} {:g} {:g}".format(*p) for p in CUBE] + ["g cube"] + ["f " + " ".join(f"{i + 1}/1" for i in f) for f in FACES])
    data = {"ascii": ascii_stl().encode(), "binary": binary_stl(), "obj": obj.encode(), "obj.gz": gzip.compress(obj.encode())}[kind]
    p = tmp_path / ("cube." + (kind if "obj" in kind else "stl"))
    p.write_bytes(data)
    rep = geometry.inspect(p, "x")
    assert rep["triangles"] == 12 and rep["size"] == [1, 1, 1] and rep["surface_area"] == 6
    assert rep["watertight"] and rep["consistent_normals"] and rep["volume"] == 1 and rep["normals"] == "outward"
    assert all(abs(v - 1) < 0.01 for v in rep["projected_area"].values() if isinstance(v, float))
    tunnel = rep["wind_tunnel"]
    assert tunnel["domain"] == {"min": [-5, -5, -5], "max": [11, 6, 6]}
    assert all(lo < v < hi for lo, v, hi in zip(tunnel["domain"]["min"], tunnel["locationInMesh"], tunnel["domain"]["max"], strict=True))
    assert geometry.extent(p, 0.001) == [0.001, 0.001, 0.001]


def test_open_and_flipped_surfaces(tmp_path):
    p = tmp_path / "s.stl"
    p.write_text(ascii_stl(FACES[1:]))
    assert geometry.inspect(p)["open_edges"] == 3
    p.write_text(ascii_stl([(a, c, b) for a, b, c in FACES]))
    assert geometry.inspect(p)["normals"] == "inward"
    p.write_text(ascii_stl([FACES[0][::-1], *FACES[1:]]))
    assert not geometry.inspect(p)["consistent_normals"]


def test_edges_of_a_surface_far_from_the_origin():
    points = np.vstack([CUBE, [-1, 0, 0]]) - [2000, 0, 3e4]
    rep = geometry._topology(points[np.array([*FACES[1:], (0, 1, 8), (0, 1, 8), (2, 2, 3)])], 2.0)
    assert rep == {"degenerate_triangles": 1, "open_edges": 2, "edges_shared_by_more_than_two": 1, "watertight": False, "consistent_normals": False}


def test_missing_silhouettes_are_explained(tmp_path, monkeypatch):
    p = tmp_path / "cube.stl"
    p.write_text(ascii_stl())
    monkeypatch.setattr(geometry, "_MAX_PROJECTED", 11)
    rep = geometry.inspect(p)
    assert "projected_area" not in rep and "up to 11 triangles" in rep["notes"][0]


def test_sphere_silhouette(tmp_path):
    th, ph = np.linspace(0, np.pi, 41), np.linspace(0, 2 * np.pi, 81)
    points = np.array([[math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t)] for t in th for f in ph])
    faces = [q for i in range(40) for j in range(80) for a in [i * 81 + j] for q in ((a, a + 81, a + 82), (a, a + 82, a + 1))]
    p = tmp_path / "sphere.stl"
    p.write_text(ascii_stl(faces, points * 1000))
    rep = geometry.inspect(p)
    assert all(abs(v / (math.pi * 1e6) - 1) < 0.01 for v in rep["projected_area"].values() if isinstance(v, float))
    assert any("millimetres" in n for n in rep["notes"])


@pytest.mark.parametrize("angle", [0, 10, 45, 80])
@pytest.mark.parametrize("thickness", [0.02, 0.001, 1e-5])
def test_silhouette_of_a_thin_plate(thickness, angle):
    a = math.radians(angle)
    turn = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    plate = (CUBE * [1, 2, thickness] @ turn)[np.array(FACES)]
    for axis in range(3):  # seen edge-on along x; also with the coordinates in another order
        area = geometry._projected_area(np.roll(plate, axis, axis=2), axis)
        assert area == pytest.approx(2 * thickness, rel=2e-3)
    assert geometry._projected_area(plate, 1) == pytest.approx(2 * math.sin(a) + thickness * math.cos(a), rel=1e-3)


def test_silhouette_with_a_hole_and_overlaps():
    bars = [([3, 1, 1], [0, 0, 0]), ([3, 1, 1], [0, 2, 0]), ([1, 3, 1], [0, 0, 0.5]), ([1, 3, 1], [2, 0, 0.5])]
    frame = np.concatenate([(CUBE * size + at)[np.array(FACES)] for size, at in bars])
    assert geometry._projected_area(frame, 2) == pytest.approx(8, rel=1e-3)
    sheet = frame[:2] * [1, 1, 0]
    assert geometry._projected_area(sheet, 0) == 0


@pytest.mark.parametrize("text", ["", "solid x\nendsolid x\n", "solid x\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nendloop\n"])
def test_broken_stl(tmp_path, text):
    p = tmp_path / "x.stl"
    p.write_text(text)
    with pytest.raises(FoamError):
        geometry.inspect(p)


# ---------------------------------------------------------------- flow calculator


def test_flat_plate_estimate():
    r = flowcalc.estimate(20, 1.5, y_plus=1)
    assert r["reynolds"] == 2e6 and r["regime"].startswith("turbulent")
    wall = r["wall"]
    # The sizes must be consistent with each other: y+ = u_tau * y / nu at the centre of the first cell.
    assert wall["friction_velocity"] * wall["wall_to_first_cell_centre"] / 1.5e-5 == pytest.approx(1, rel=0.01)
    assert wall["first_cell_height"] == pytest.approx(2 * wall["wall_to_first_cell_centre"], rel=0.01)
    assert 0.02 < wall["boundary_layer_thickness"] < 0.04
    n, h, e = wall["layers_to_cover_boundary_layer"], wall["first_cell_height"], wall["expansion_ratio"]
    assert h * (e ** (n - 1) - 1) / (e - 1) < wall["boundary_layer_thickness"] <= h * (e**n - 1) / (e - 1) * 1.01


def test_inlet_turbulence_is_consistent():
    t = flowcalc.estimate(10, 1, intensity=0.05, viscosity_ratio=10)["inlet_turbulence"]
    assert t["k"] == 0.375 and t["nut_over_nu"] == 10
    assert t["epsilon"] == pytest.approx(0.09 * t["k"] * t["omega"], rel=1e-3) and t["nut"] == pytest.approx(t["k"] / t["omega"], rel=1e-3)
    chi = t["nuTilda"] / 1.5e-5
    assert chi**4 / (chi**3 + 7.1**3) == pytest.approx(10, rel=1e-3)


def test_pipe_and_fluids():
    assert flowcalc.estimate(0.01, 0.05, "water", internal=True)["regime"].startswith("laminar")
    assert flowcalc.fluid("air", None, 2e-5) == {"rho": 1.2, "nu": 2e-5}
    for bad in ({"name": "custom", "rho": 1, "nu": None}, {"name": "helium", "rho": 1, "nu": 1}, {"name": "air", "rho": -1, "nu": None}, {"name": "air", "rho": None, "nu": 0},
                {"name": "air", "rho": 0, "nu": None}, {"name": "air", "rho": float("nan"), "nu": None}):
        with pytest.raises(FoamError):
            flowcalc.fluid(**bad)
    for bad in ({"speed": float("inf")}, {"length": 1e300}, {"y_plus": float("nan")}, {"expansion_ratio": 0.9}, {"intensity": 1.0}, {"area": 0}):
        with pytest.raises(FoamError, match=next(iter(bad))):
            flowcalc.estimate(**{"speed": 1.0, "length": 1.0, **bad})


# ---------------------------------------------------------------- validation and comparison

PATCHES = [("inlet", "patch"), ("walls", "wall"), ("frontAndBack", "empty")]
GOOD = {
    "U": "inlet { type fixedValue; value uniform (1 0 0); } walls { type noSlip; } frontAndBack { type empty; }",
    "p": "inlet { type zeroGradient; } walls { type zeroGradient; } frontAndBack { type empty; }",
}

SCHEMES = "ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; } laplacianSchemes { default Gauss linear corrected; }"


@pytest.fixture
def make_case(tmp_path):
    def make(name="c", fields=GOOD, fv="solvers { p { solver PCG; } U { solver smoothSolver; } } SIMPLE { pRefCell 0; pRefValue 0; }", control="", patches=PATCHES):
        c = tmp_path / name
        for sub in ("system", "constant/polyMesh", "0"):
            (c / sub).mkdir(parents=True, exist_ok=True)
        (c / "system" / "controlDict").write_text(f"solver incompressibleFluid; startFrom startTime; startTime 0; stopAt endTime; endTime 10; deltaT 1; writeInterval 5; writeControl timeStep; {control}")
        (c / "system" / "fvSolution").write_text(fv)
        (c / "system" / "fvSchemes").write_text(SCHEMES)
        (c / "constant" / "momentumTransport").write_text("simulationType laminar;")
        (c / "constant" / "physicalProperties").write_text("viscosityModel constant; nu 1e-05;")
        rows = "".join(f"    {n}\n    {{\n        type {t};\n        nFaces 10;\n        startFace {i * 10};\n    }}\n" for i, (n, t) in enumerate(patches))
        (c / "constant" / "polyMesh" / "boundary").write_text(f"{len(patches)}\n(\n{rows})\n")
        for f, bf in fields.items():
            (c / "0" / f).write_text(f"dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{{\n{bf}\n}}\n")
        return c

    return make


def test_good_case(make_case):
    rep = validate.validate(make_case())
    assert rep["verdict"] == "ready" and rep["errors"] == [] and rep["checked"]


@pytest.mark.parametrize(
    "field,entries,expected",
    [
        ("U", "inlet { type noSlip; } frontAndBack { type empty; }", "patch 'walls' has no boundaryField entry"),
        ("U", '".*" { type noSlip; }', None),  # empty patches need no entry, and quoted patterns do not apply to them
        ("U", "inlet { type noSlip; } walls { type noSlip; } frontAndBack { type noSlip; }", "must be 'empty'"),
        ("p", "inlet { type empty; } walls { type zeroGradient; }", "'empty' on patch 'inlet'"),
        ("p", "inlet { type nutkWallFunction; } walls { type zeroGradient; }", "wall function"),
        ("p", "inlet { type kqRWallFunction; value uniform 0; } walls { type zeroGradient; }", None),  # works on any patch
        ("U", "inlet { type fixedValue; } walls { type noSlip; }", "has no value"),
        ("p", "wall { type zeroGradient; } inlet { type zeroGradient; }", None),  # by the group of the patch
    ],
)
def test_boundary_condition_rules(make_case, field, entries, expected):
    errors = validate.validate(make_case(fields={**GOOD, field: entries}))["errors"]
    assert (errors == []) if expected is None else any(expected in e for e in errors), errors


def test_files_that_foamdictionary_has_written(make_case):
    """That of openfoam.org puts what follows a directive on the same line."""
    c = make_case(fields={**GOOD, "U": '    #includeEtc     "caseDicts/setConstraintTypes"    inlet { type fixedValue; } walls { type noSlip; }'})
    control = (c / "system" / "controlDict").read_text()
    (c / "system" / "controlDict").write_text("functions\n{\n    #includeFunc    yPlus    #includeFunc    wallShearStress}\n\n" + control)
    assert validate.validate(c)["errors"] == ["0/U: the fixedValue condition of patch 'inlet' has no value."]


def test_missing_solver_reference_and_left_over_stop(make_case):
    rep = validate.validate(make_case(fv="solvers { U { solver smoothSolver; } } SIMPLE { }", control="stopAt writeNow;"))
    assert any("no solver entry for p" in e for e in rep["errors"]) and any("writeNow" in e for e in rep["errors"])
    assert any("pRefCell" in w for w in rep["warnings"])


def test_compare(make_case):
    a = make_case("a")
    b = make_case("b", control="maxCo 1;")
    (b / "0" / "k").write_text("internalField uniform 1;")
    (b / "system" / "fvSchemes").write_text(SCHEMES.replace("steadyState;", "\n   steadyState; // the same\n"))
    rep = compare.compare(b, a)
    assert rep["only_in_case"] == ["0/k"] and rep["only_in_other"] == []
    assert rep["different"] == {"system/controlDict": {"added": {"maxCo": "1"}}}


@pytest.mark.parametrize(
    "x,y,same",
    [
        ("1e-3", "0.001", True), ("(1.0 -0.70 1E15)", "(1 -0.7 1e+15)", True), ("0.1", "0.10000000000000001", True), ("1e-3", "1.0001e-3", False),
        ("(1 2)", "( 1 2 )", True), ("1 2", "12", False), ("(1 2)", "(1 2 3)", False), ("yes", "no", False), ('"1.0"', '"1"', False), ("PBiCG", "PCG", False),
        ("#eval { 2*$n }", "#eval #{2*$n#}", True), ("(-$a (0 -$b))", "(- $a (0 - $b))", True), ("(1 -$a)", "(1 $a)", False),
        ("(1 -$a)", "(1 - $b)", False), ("({ ${a} } { ${b}; c 1; })", "({ $a ; } { $b ; c 1; })", True), ("nan", "nan", True),
        ("1/s", "1.0/s", True), ("v1.0", "v1", False),
    ],
)
def test_the_same_number_in_another_notation_is_no_change(make_case, x, y, same):
    """Every edit with foamDictionary writes all the numbers of a file again."""
    a, b = make_case("a", control=f"x {x}; ${{y}};"), make_case("b", control=f"x {y}; $y;")
    different = compare.compare(b, a)["different"]
    assert different == ({} if same else {"system/controlDict": {"changed": {"x": [x, y]}}})


def test_compare_shows_where_long_values_differ(make_case):
    blocks = " ".join(f"hex ({i} 1 2 3 4 5 6 7) (10 10 1) simpleGrading (1 1 1)" for i in range(20))
    a, b = make_case("a"), make_case("b")
    for c, text in ((a, blocks), (b, blocks.replace("(19 1 2 3 4 5 6 7) (10 10 1)", "(19 1 2 3 4 5 6 7) (20 10 1)"))):
        (c / "system" / "blockMeshDict").write_text(f"blocks ( {text} );")
    old, new = compare.compare(b, a)["different"]["system/blockMeshDict"]["changed"]["blocks"]
    assert "(10 10 1)" in old and "(20 10 1)" in new and old.startswith("...") and max(len(old), len(new)) < 210


@pytest.mark.parametrize(
    "file,old,new,expected",
    [
        ("0/U", None, None, "incompressibleFluid needs 0/U"),
        ("0/p", None, None, "incompressibleFluid needs 0/p"),
        ("constant/physicalProperties", None, None, "constant/physicalProperties is missing"),
        ("constant/momentumTransport", None, None, "constant/momentumTransport is missing"),
        ("system/fvSolution", "U {", "V {", "no solver entry for U"),
        ("system/fvSchemes", "gradSchemes", "snGradSchemes", "no gradSchemes"),
        ("system/fvSchemes", "div(phi,U)", "div(phi,k)", "div(phi,U)"),
        ("system/controlDict", "endTime 10;", "", "endTime is missing"),
        # None of these stops a solver.
        ("system/fvSchemes", "default none; div(phi,U)", "default", None),
        ("system/fvSolution", "U { solver smoothSolver; } } SIMPLE {", "} SIMPLE { momentumPredictor no;", None),
        ("system/controlDict", "stopAt endTime; endTime 10;", "stopAt nextWrite;", None),
    ],
)
def test_what_a_solver_cannot_do_without(make_case, file, old, new, expected):
    p = make_case() / file
    if old is None:
        p.unlink()
    else:
        assert old in p.read_text()
        p.write_text(p.read_text().replace(old, new))
    errors = validate.validate(p.parents[1])["errors"]
    assert (errors == []) if expected is None else len(errors) == 1 and expected in errors[0], errors


def test_solvers_that_need_less(make_case):
    """Each of these runs, although something is missing that others need."""
    c = make_case(fv="solvers { alpha { solver PCG; } } PIMPLE { frozenFlow yes; }")
    (c / "constant" / "g").write_text("value (0 0 -9.81);")
    for f in ("alpha.water", "T"):
        (c / "0" / f).write_text((c / "0" / "p").read_text())
    control = (c / "system" / "controlDict").read_text()

    def errors(app):
        (c / "system" / "controlDict").write_text(control.replace("solver incompressibleFluid", f"application {app}"))
        return validate.validate(c)["errors"]

    (c / "0" / "p").rename(c / "0" / "p_rgh")
    assert errors("interIsoFoam") == []
    # A left-over p_rgh that the solver has no use for, no U with implicit porosity, no time derivative in a steady laminar flow.
    (c / "0" / "p").write_text((c / "0" / "p_rgh").read_text())
    (c / "system" / "fvSolution").write_text('solvers { p { solver PCG; } "(h|e).*" { solver PCG; } } SIMPLE { nUCorrectors 2; pRefCell 0; }')
    (c / "system" / "fvSchemes").write_text(SCHEMES.replace("ddtSchemes", "other"))
    assert errors("rhoPorousSimpleFoam") == [] and "no ddtSchemes" in errors("rhoPimpleFoam")[-1]
    for f in list((c / "0").iterdir()):
        f.unlink()
    (c / "0").rmdir()
    assert errors("chemFoam") == [] and errors("blockMesh") == [] and "No initial fields" in errors("simpleFoam")[0]


def test_dot_orig_files_count_on_openfoam_org_only(make_case):
    c = make_case(fields={**GOOD, "p": "inlet { type zeroGradient; }"}, fv="solvers { p { solver PCG; } U { solver PCG; } } SIMPLE { }")
    for f in ("U", "p"):
        (c / "0" / f).rename(c / "0" / f"{f}.orig")
    rep = validate.validate(c, "org")
    assert len(rep["errors"]) == 1 and "0/p.orig: patch 'walls' has no" in rep["errors"][0] and "pRefCell" in rep["warnings"][0]
    assert "needs 0/U, 0/p (missing)" in validate.validate(c, "com")["errors"][0]
    (c / "system" / "controlDict").rename(c / "system" / "controlDict.orig")
    assert "run control" in validate.validate(c, "org")["checked"]
    assert "system/controlDict is missing." in validate.validate(c, "com")["errors"]


WALLS = "inlet { type zeroGradient; } walls { type zeroGradient; }"
KEPSILON = "simulationType RAS; RAS { model kEpsilon; turbulence on; }"


@pytest.fixture
def numerics(make_case):
    """A case for one of openfoam.com's solvers with a turbulence model: `edit` maps files to replacements."""

    def make(app, fields=(), model=KEPSILON, solvers="p U k epsilon", control="SIMPLE { pRefCell 0; }", ddt="steadyState", **kw):
        c = make_case(fields={**GOOD, **dict.fromkeys(fields, WALLS)}, fv="solvers {" + "".join(f"{n} {{ solver PCG; }}" for n in solvers.split()) + "}" + control, **kw)
        text = (c / "system" / "controlDict").read_text()
        (c / "system" / "controlDict").write_text(text.replace("solver incompressibleFluid", f"application {app}"))
        (c / "system" / "fvSchemes").write_text(SCHEMES.replace("steadyState", ddt).replace("default none; div(phi,U)", "default"))
        (c / "constant" / "transportProperties").write_text("nu 1e-05;")
        for name in ("turbulenceProperties", "momentumTransport"):
            (c / "constant" / name).write_text(model)
        return c

    return make


@pytest.mark.parametrize(
    "model,field,read",
    [
        (KEPSILON, "k", True),
        (KEPSILON.replace(" on", " off"), "k", True),  # not solved for, but read
        ("simulationType laminar;", "k", False),
        (KEPSILON, "omega", False),
        (KEPSILON, "T", False),  # for a function object, or left over
        (KEPSILON, "p_rgh", False),
        ("simulationType RAS; RAS { model myModel; }", "omega", True),  # not known, so perhaps
    ],
)
def test_only_fields_that_are_read_can_stop_the_solver(numerics, model, field, read):
    c = numerics("simpleFoam", ["k", "epsilon", "nut", field], model)
    (c / "0" / field).write_text("internalField uniform 0;\nboundaryField { inlet { type zeroGradient; } wall_ { type fixedValue; } }\n")
    rep = validate.validate(c, "com")
    assert any(f"0/{field}: patch 'walls' has no" in x for x in rep["errors" if read else "warnings"]) and bool(rep["errors"]) == read, rep


@pytest.mark.parametrize(
    "file,text,read",
    [
        ("controlDict", "functions { a { type scalarTransport; field T; } }", True),
        ("controlDict", "functions { a { type energyTransport; } }", True),
        ("controlDict", "functions { a { type scalarTransport; field T; enabled no; } b { type scalarTransport; } c { type mag; field T; } }", False),
        ("controlDict", "functions\n{\n    #includeFunc scalarTransport(T)\n}\n", True),
        ("functions", "#includeFunc scalarTransport(diffusivity=constant, field=T, D = 0.01)\n", True),
        ("functions", "// #includeFunc scalarTransport(T)\n#includeFunc scalarTransport(s, D = 0.01)\n", False),
        ("scalarTransport", "field T; schemesField U;", True),
    ],
)
def test_function_objects_read_the_fields_they_solve_for(numerics, file, text, read):
    c = numerics("simpleFoam", ["k", "epsilon", "nut"])
    (c / "0" / "T").write_text("internalField uniform 0;\nboundaryField { inlet { type zeroGradient; } }\n")
    with open(c / "system" / file, "a") as f:
        f.write("\n" + text)
    rep = validate.validate(c, "com")
    assert any("0/T: patch 'walls' has no" in x for x in rep["errors" if read else "warnings"]) and bool(rep["errors"]) == read, rep


def test_a_model_that_is_switched_off_still_reads_its_fields(numerics):
    off = KEPSILON.replace(" on", " off")
    rep = validate.validate(numerics("simpleFoam", ["epsilon", "nut"], off, solvers="p U"), "com")
    assert rep["errors"] == ["constant/turbulenceProperties selects kEpsilon, which needs 0/k (missing)."], rep


@pytest.mark.parametrize(
    "app,solvers,control,expected",
    [
        ("pimpleFoam", "p pFinal UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; }", None),  # one outer corrector is the last one
        ("pimpleFoam", "p pFinal U UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nOuterCorrectors 2; }", None),
        ("pimpleFoam", "p pFinal UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nOuterCorrectors 2; }", "for U."),
        ("pimpleFoam", "p U k epsilon", "PIMPLE { pRefCell 0; }", "for UFinal, epsilonFinal, kFinal, pFinal."),
        ("pimpleFoam", "p pFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; momentumPredictor no; }", None),
        ("pimpleFoam", "p", "PIMPLE { frozenFlow yes; }", None),
        ("pisoFoam", "p pFinal U k epsilon", "PISO { pRefCell 0; }", None),
        ("pisoFoam", "p U k epsilon", "PISO { pRefCell 0; }", "for pFinal."),
        # The pressure is solved for once per time step, unless there are more correctors.
        ("pimpleFoam", "pFinal UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nCorrectors 1; nNonOrthogonalCorrectors 0; }", None),
        ("pimpleFoam", "pFinal UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nCorrectors 2; }", "for p."),
        ("pimpleFoam", "pFinal UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nNonOrthogonalCorrectors 1; }", "for p."),
        ("pimpleFoam", "pFinal U UFinal kFinal epsilonFinal", "PIMPLE { pRefCell 0; nOuterCorrectors 2; }", "for p."),
    ],
)
def test_solver_entries_of_transient_runs(numerics, app, solvers, control, expected):
    rep = validate.validate(numerics(app, ["k", "epsilon", "nut"], solvers=solvers, control=control, ddt="Euler"), "com")
    assert (rep["errors"] == []) if expected is None else len(rep["errors"]) == 1 and expected in rep["errors"][0], rep


def test_schemes_of_the_turbulence(numerics):
    c = numerics("simpleFoam", ["k", "epsilon", "nut"])
    (c / "system" / "fvSchemes").write_text(SCHEMES.replace("div(phi,U)", '"div\\(phi,(U|epsilon)\\)"'))
    assert validate.validate(c, "com")["errors"] == ["system/fvSchemes: divSchemes has no entry for div(phi,k) and no default."]
    (c / "system" / "fvSchemes").write_text(SCHEMES.replace("div(phi,U)", '"div\\(phi,.*"').replace("dev2", "dev"))
    assert "for div((nuEff*dev2(T(grad(U))))) and" in " ".join(validate.validate(c, "com")["errors"])
    assert "dev2" not in str(validate.validate(c, "org")["errors"])  # which goes on without it


def test_what_energy_and_two_phases_need(numerics):
    laminar = "simulationType laminar;"
    c = numerics("rhoSimpleFoam", ["T", "k", "epsilon", "nut", "alphat"], solvers="p U k epsilon e")
    assert validate.validate(c, "com")["errors"] == []
    (c / "0" / "T").unlink()
    (c / "0" / "alphat").unlink()
    (c / "system" / "fvSolution").write_text((c / "system" / "fvSolution").read_text().replace("e {", "s {"))
    errors = validate.validate(c, "com")["errors"]
    assert len(errors) == 2 and "needs 0/T, 0/alphat (missing)" in errors[0] and "for h or e." in errors[1], errors

    c = numerics("interFoam", ["alpha.water", "p_rgh"], laminar, "alpha.water p_rgh p_rghFinal", "PIMPLE { momentumPredictor no; p_rghRefCell 0; }", "Euler", name="v")
    (c / "constant" / "g").write_text("value (0 0 -9.81);")
    (c / "0" / "p").write_text("internalField uniform 0;\nboundaryField { }")  # computed from p_rgh, not read
    rep = validate.validate(c, "com")
    assert rep["errors"] == [] and "0/p: patch" in rep["warnings"][0], rep
    (c / "0" / "alpha.water").rename(c / "0" / "beta.water")
    (c / "constant" / "g").unlink()
    errors = validate.validate(c, "com")["errors"]
    assert "0/alpha.<phase> (missing)" in errors[0] and "constant/g (gravity) is missing" in errors[1]


@pytest.mark.parametrize(
    "old,new,line,expected",
    [
        ("walls { type zeroGradient; }", "walls { type zeroGradient }", "org", "a semicolon is missing after 'zeroGradient'"),
        ("walls { type zeroGradient; }", "walls { type fixedValue value uniform 0; }", "org", "a semicolon is missing after 'fixedValue'"),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; ", "com", "1 closing brace missing"),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; ", "org", None),  # the end of the file will do
        ("walls { type zeroGradient; }", "walls { type zeroGradient; } }", "com", "1 closing brace too many"),
        # None of these is a slip.
        ("walls { type zeroGradient; }", "walls { type fixedValue; value nonuniform List<scalar> 4{0.1}; a List<vector> 2{(0 0 0)}; b List<label> 3{7}; }", "org", None),
        ("walls { type zeroGradient; }", "walls { $inlet }", "com", None),
        ("walls { type zeroGradient; }", "walls { type fixedValue; value $internalField }", "org", "a semicolon is missing after '$internalField'"),
        ("walls { type zeroGradient; }", "walls { $inlet $outlet }", "com", None),
        ("walls { type zeroGradient; }", "walls { $inlet\n#include \"more\"\n}", "com", None),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; a #eval{ 2 * $x }; b ${{ $x }}; }", "com", None),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; a #eval{ 2 * 3 }; b ${x}; c constant ${{ 2 * (3) }}; d #calc \"1\"; }", "com", None),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; // }\n }", "com", None),
        ("walls { type zeroGradient; }", "walls { type zeroGradient; code #{ if (x) { y } #}; }", "com", None),
    ],
)
def test_slips_of_syntax(make_case, old, new, line, expected):
    c = make_case(fields={**GOOD, "p": GOOD["p"].replace("frontAndBack { type empty; }", "").replace(old, new)})
    (c / "constant" / "turbulenceProperties").write_text("simulationType laminar;")
    (c / "constant" / "transportProperties").write_text("nu 1e-05;")
    errors = validate.validate(c, line)["errors"]
    assert (errors == []) if expected is None else len(errors) == 1 and expected in errors[0] and errors[0].startswith("0/p: "), errors


@pytest.mark.parametrize(
    "file,old,new,kind,expected",
    [
        ("system/controlDict", "startTime 0;\n", "startTime 0\n", "warnings", "after '0' in line 3: the entry 'startTime' goes on"),
        ("system/controlDict", "writeControl timeStep;", "writeControl timeStep", "errors", "missing after 'timeStep', at the end of the file"),
        ("system/fvSolution", "solver PCG;", "solver PCG", "warnings", "after 'PCG' in line 5: the entry 'solver'"),
        ("system/fvSolution", "relTol 0;", "relTol 0", "errors", "missing after '0', before a closing brace"),
        ("system/fvSolution", "SIMPLE", "} SIMPLE", "errors", "1 closing brace too many"),
        ("constant/transportProperties", "transportModel Newtonian;", "transportModel Newtonian", "warnings", "after 'Newtonian' in line 1"),
        ("constant/turbulenceProperties", "simulationType laminar;", "simulationType laminar", "errors", "after 'laminar', at the end of the file"),
        # Values of several lines, code and a directive after a complete entry are none.
        ("system/fvSchemes", "div(phi,U) Gauss linear;", "div(phi,U) Gauss DEShybrid\n        linear\n        limitedLinear 1\n    0.65 1;", None, None),
        ("system/controlDict", "startTime 0;\n", "startTime 0;\nlibs\n(\n    a\n    b\n);\nx #calc\n\"1\";\ncode #{ int a\nint b #};\n", None, None),
    ],
)
def test_slips_of_syntax_in_other_files(make_case, file, old, new, kind, expected):
    c = make_case(fv="solvers\n{\np\n{\nsolver PCG;\npreconditioner DIC;\nrelTol 0;\n}\nU { solver smoothSolver; }\n}\nSIMPLE { pRefCell 0; pRefValue 0; }")
    (c / "constant/transportProperties").write_text("transportModel Newtonian;\nnu 1e-05;\n")
    (c / "constant/turbulenceProperties").write_text("simulationType laminar;")
    (c / "system/controlDict").write_text(
        "application icoFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 10;\ndeltaT 1;\nwriteInterval 5;\nwriteControl timeStep;"
    )
    text = (c / file).read_text()
    assert old in text
    (c / file).write_text(text.replace(old, new))
    rep = validate.validate(c, "com")
    found = [x for k in ("errors", "warnings") for x in rep[k] if "semicolon" in x or "brace" in x]
    assert found == ([] if kind is None else [x for x in rep[kind] if x.startswith(f"{file}: ") and expected in x]) and len(found) == (kind is not None), rep


def test_surfaces_with_blanks_in_their_names(make_case):
    c = make_case()
    (c / "constant/geometry").mkdir()
    (c / "constant/geometry/win box.stl").write_text("solid x\nendsolid x\n")
    (c / "system/snappyHexMeshDict").write_text('geometry { box { type triSurface; file "win box.stl"; } other { type triSurface; file "x.stl"; } }')
    rep = validate.validate(c)
    assert ["'win box.stl' has a blank in it" in e for e in rep["errors"]] == [True] and any("surface 'x.stl' is not in" in w for w in rep["warnings"]), rep


@pytest.mark.parametrize("mark", ["// processor{}\n", "// Processor{}\n\n"])  # openfoam.com, openfoam.org
def test_boundary_of_collated_files(tmp_path, mark):
    """Several ranks in one file, of which only the first has a header."""
    blocks = []
    for i in range(2):
        rows = "".join(f"    {n}\n    {{\n        type {t};\n        nFaces {i + 3};\n    }}\n" for n, t in (("inlet", "patch"), (f"procBoundary{i}to{1 - i}", "processor")))
        blocks.append(("" if i else "FoamFile\n{\n    class polyBoundaryMesh;\n}\n") + f"2\n(\n{rows})\n")
    p = tmp_path / "processors2" / "constant" / "polyMesh" / "boundary"
    p.parent.mkdir(parents=True)
    p.write_text("FoamFile\n{\n    class decomposedBlockData;\n}\n" + "".join(f"\n{mark.format(i)}{len(b)}\n({b})\n" for i, b in enumerate(blocks)))
    patches, size = mesh.read_split(fields.processor_dirs(tmp_path))
    assert [(x["name"], x["nFaces"]) for x in patches] == [("inlet", 7)] and size is None


def test_start_from_a_time_that_is_not_there(make_case):
    c = make_case(control="startTime 5; endTime 20;")
    assert "no such time directory" in validate.validate(c)["warnings"][0]
    (c / "processor0" / "5").mkdir(parents=True)
    assert validate.validate(c)["warnings"] == []


@pytest.mark.parametrize("at", ["constant", "1"])
def test_a_mesh_that_was_made_in_parallel(make_case, at):
    """The case only has the background mesh. Without -overwrite, snappyHexMesh writes to a new time directory."""
    c = make_case(control="startFrom latestTime;")
    whole = c / "constant" / "polyMesh"
    note = 'FoamFile { note "nPoints: 9  nCells: %d  nFaces: 9  nInternalFaces: 4"; }'
    (whole / "faces").write_text("")
    (whole / "owner").write_text(note % 8)
    text = (whole / "boundary").read_text()
    procs = [c / "processor0", c / "processor1"]
    for i, p in enumerate(procs):
        (p / "0").mkdir(parents=True)
        for folder in {"constant", at}:
            made = p / folder / "polyMesh"
            made.mkdir(parents=True)
            (made / "faces").write_text("")
            (made / "owner").write_text(note % (100 + i))
            ball = "    ball { type wall; nFaces 7; startFace 40; }\n" if folder == at else ""
            cut = f"    procBoundary{i}to{1 - i} {{ type processor; nFaces 5; startFace 50; }}\n"
            (made / "boundary").write_text(text.replace("3\n(", f"{5 if ball else 4}\n(").replace(")\n", f"{ball}{cut})\n"))
            if folder != at:
                (made / "cellProcAddressing").write_text("")
    old = (whole / "faces").stat().st_mtime - 100
    for f in whole.iterdir():
        os.utime(f, (old, old))
    assert validate.split_mesh(c, procs) == at
    patches, size = mesh.read_split(procs, at=at)
    assert [p["name"] for p in patches] == ["inlet", "walls", "frontAndBack", "ball"] and patches[-1]["nFaces"] == 14 and size == {"nCells": 201}
    rep = validate.validate(c)
    assert [e.split(" has no")[0] for e in rep["errors"]] == ["0/U: patch 'ball'", "0/p: patch 'ball'"], rep
    assert any("on 4 patches of the mesh in processor*/" in x and ("*/1 (" in x) == (at == "1") for x in rep["checked"]), rep
    for f, kind in (("U", "noSlip"), ("p", "zeroGradient")):
        (c / "0" / f).write_text((c / "0" / f).read_text().replace("walls {", f"ball {{ type {kind}; }} walls {{"))
    rep = validate.validate(c)
    assert rep["errors"] == [] and (rep["warnings"] == [] if at == "constant" else "a mesh but no U" in rep["warnings"][0]), rep


def test_a_run_of_one_write_interval_writes(make_case):
    """0.6 - 0.5 is a little less than 20 steps of 0.005."""
    c = make_case(control="startTime 0.5; endTime 0.6; deltaT 0.005; writeInterval 20;")
    (c / "0.5").mkdir()
    assert validate.validate(c)["warnings"] == []


def test_every_region_is_checked(make_case):
    c = make_case(control="regionSolvers { fluid incompressibleFluid; wall solid; }")
    control = c / "system" / "controlDict"
    control.write_text(control.read_text().replace("solver incompressibleFluid; ", ""))
    for top in ("0", "system", "constant"):
        (c / top / "fluid").mkdir()
        for f in [x for x in (c / top).iterdir() if x.is_file() and x != control]:
            f.rename(c / top / "fluid" / f.name)
    rep = validate.validate(c, "org", ["fluid", "wall"])
    # The mesh that is there is the one to be split.
    assert rep["errors"] == [] and rep["warnings"] == [] and "no mesh of fluid, wall yet" in rep["skipped"][0], rep
    for region in ("fluid", "wall"):
        (c / "constant" / region / "polyMesh").mkdir(parents=True)
        (c / "constant" / region / "polyMesh" / "boundary").write_text((c / "constant" / "polyMesh" / "boundary").read_text())
    (c / "0" / "wall").mkdir()
    (c / "0" / "wall" / "T").write_text("internalField uniform 0;\nboundaryField { inlet { type zeroGradient; } }")
    (c / "0" / "fluid" / "U").unlink()
    rep = validate.validate(c, "org", ["fluid", "wall"])
    assert len(rep["errors"]) == 2 and "needs 0/fluid/U" in rep["errors"][0] and "0/wall/T: patch 'walls'" in rep["errors"][1], rep
    assert rep["skipped"] == ["turbulence fields, linear solvers and schemes of wall: not known what their solvers need"]


def test_a_header_without_its_closing_brace(make_case):
    c = make_case()
    for name in ("U", "yPlus"):  # solvers do not read the second one
        (c / "0" / name).write_text(f"FoamFile {{ format ascii; object {name};\n" + (c / "0/p").read_text())
    for line in ("org", "com"):
        rep = validate.validate(c, line)
        assert "0/U: the closing brace of FoamFile is missing." in rep["errors"] and "0/yPlus: the closing brace of FoamFile is missing." in rep["warnings"]


def test_missing_semicolons_in_the_files_of_phases(make_case):
    c = make_case()
    texts = {
        "g": "dimensions [0 1 -2 0 0 0 0]\nvalue (0 0 -9.81);",
        "physicalProperties.water": "nu 1e-06\nrho 1000;",
        "physicalProperties.air": "nu 1;\nrho 1",
        "physicalProperties.template": "nu",
    }
    for name, text in texts.items():
        (c / "constant" / name).write_text(text)
    rep = validate.validate(c, "org")
    found = [x.split(":")[0] for k in ("errors", "warnings") for x in rep[k] if "semicolon" in x]
    assert found == ["constant/physicalProperties.air", "constant/physicalProperties.water", "constant/g"], rep


def test_a_missing_semicolon_after_the_name_of_a_surface(make_case):
    """It was taken for a blank in the name."""
    c = make_case()
    (c / "constant/geometry").mkdir()
    (c / "constant/geometry/x.stl").write_text("solid x\nendsolid x\n")
    (c / "system/snappyHexMeshDict").write_text('geometry { box { type triSurface; file "x.stl"\nname part; } }')
    assert [x for x in validate.validate(c)["errors"] if "snappy" in x] == ["system/snappyHexMeshDict: a semicolon is missing after 'file \"x.stl\"' of surface 'box'."]


def test_what_is_read(tmp_path):
    for region, text in {"": "simulationType RAS; RAS { model kEpsilon; }", "a": "simulationType laminar;", "b": "simulationType RAS; RAS { model kOmegaSST; }"}.items():
        (tmp_path / "constant" / region).mkdir(parents=True, exist_ok=True)
        (tmp_path / "constant" / region / "momentumTransport").write_text(text)
    names = ["U", "T", "k", "omega", "alpha.water", "h", "a/k", "a/T", "b/omega", "b/epsilon"]
    one, two = {"solver": "incompressibleFluid"}, {"regionSolvers": {"a": "fluid", "b": "fluid"}}
    assert [n for n in names if validate.is_read(tmp_path, n, one, "org") and "/" not in n] == ["U", "k", "alpha.water"]
    assert [n for n in names if validate.is_read(tmp_path, n, two, "org") and "/" in n] == ["a/T", "b/omega"]
