"""Whole workflows on real cases, with either OpenFOAM flavour. Skipped when OpenFOAM is not installed.

`OPENFOAM_MCP_TEST_BASHRC=/path/to/etc/bashrc` selects an installation other than the one found by default.
"""

import os
import re
import shutil
import subprocess
import sys
import threading
import time

import pytest

from openfoam_mcp import dictparse, fields
from openfoam_mcp import server as S
from openfoam_mcp.config import Settings
from openfoam_mcp.errors import FoamError
from openfoam_mcp.foam import FoamEnv

BASHRC = os.environ.get("OPENFOAM_MCP_TEST_BASHRC")
try:
    FOAM = FoamEnv.detect(bashrc=BASHRC)
except FoamError:
    FOAM = None

pytestmark = [pytest.mark.integration, pytest.mark.skipif(FOAM is None, reason="needs OpenFOAM")]

ORG = FOAM is not None and FOAM.uses_foam_run
SOLVER = "foamRun" if ORG else "simpleFoam"
TUTORIAL = "incompressibleFluid/pitzDailySteady" if ORG else "incompressible/simpleFoam/pitzDaily"
CONTROL = "system/controlDict"


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    app = S.configure(Settings(workspace=tmp_path_factory.mktemp("ws"), wait_seconds=120, bashrc=BASHRC))
    S.create_case("base", TUTORIAL)
    r = S.run("base", "blockMesh", ["-dict", "$FOAM_TUTORIALS/resources/blockMesh/pitzDaily"] if ORG else [])
    assert r["state"] == "succeeded", r
    S.set_dict("base", CONTROL, {"endTime": "10", "writeInterval": "10"})
    return app.settings.workspace


@pytest.fixture
def case(ws, request):
    """A meshed copy of the tutorial, named after the test."""
    name = request.node.name.removeprefix("test_")
    S.create_case(name, "base")
    return name


def entry(case, file, path):
    return S.get_dict(case, file, entry=path)


def wait_for(condition, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        if result := condition():
            return result
        time.sleep(0.2)
    raise AssertionError("timed out")


def test_parallel_results_and_edits(ws, case):
    r = S.run(case, SOLVER, np=2)
    assert r["state"] == "succeeded" and "decomposed into 2" in r["notes"][0], r
    assert S.case_summary(case)["results"]["latest_time_decomposed"] == "10"
    split = S.field_stats(case, "U")
    assert split["time"] == "10" and split["internal"]["count"] == 12225

    # An edit of the initial fields reaches the processor directories, whose results stay ...
    time.sleep(0.3)
    S.set_dict(case, "system/controlDict", {"startFrom": "startTime"})
    S.set_dict(case, "0/U", {"boundaryField/inlet/value": "uniform (11 0 0)"})
    assert S.validate_case(case)["verdict"] == "ready"
    r = S.run(case, SOLVER, np=2)
    assert r["state"] == "succeeded" and any("0/U changed, so the fields of time 0 were decomposed again" in n for n in r["notes"]), r
    procs = fields.processor_dirs(ws / case)
    assert any("(11 0 0)" in (p / "0" / "U").read_text() for p in procs) and all((p / "10" / "U").is_file() for p in procs)
    assert "notes" not in S.run(case, SOLVER, np=2)  # nothing left to do
    with pytest.raises(FoamError, match="run reconstructPar"):
        S.run(case, SOLVER, np=3)
    with pytest.raises(FoamError, match="Nothing was deleted"):
        S.clean_case(case, processor_only=True)

    # ... and decompose anew once everything has been reconstructed, also for another number of ranks.
    assert S.run(case, "reconstructPar")["state"] == "succeeded"
    joined = S.field_stats(case, "U", "10")
    assert joined["internal"]["count"] == split["internal"]["count"] and "source" not in joined
    assert joined["internal"]["magnitude"][:2] == pytest.approx(split["internal"]["magnitude"][:2], rel=0.2)
    r = S.run(case, SOLVER, np=3)
    assert r["state"] == "succeeded" and "re-decomposed" in r["notes"][0], r
    procs = fields.processor_dirs(ws / case)
    assert len(procs) == 3 and any("(11 0 0)" in (p / "0" / "U").read_text() for p in procs)
    assert S.run(case, "reconstructPar")["state"] == "succeeded"
    assert set(S.clean_case(case, processor_only=True)["removed"]) == {"processor0", "processor1", "processor2"}
    assert (ws / case / "10" / "U").is_file()


def test_check_mesh_uses_the_newest_mesh(ws, case):
    assert S.run(case, SOLVER, np=2)["state"] == "succeeded"
    r = S.check_mesh(case)
    assert r["checked"].startswith("the mesh in processor*") and r["stats"]["cells"] == 12225
    later = time.time() + 5
    os.utime(ws / case / "constant" / "polyMesh" / "faces", (later, later))  # the same mesh, whatever its time says
    assert "checked" in S.check_mesh(case) and "np=2" not in str(S.validate_case(case)["warnings"])
    ok(S.run(case, "transformPoints", ["scale=(2 2 2)"] if ORG else ["-scale", "(2 2 2)"]))
    r = S.check_mesh(case)
    assert "checked" not in r and r["stats"]["cells"] == 12225
    assert "was made again after the case was decomposed" in " ".join(S.validate_case(case)["warnings"])


def test_script_failures_are_reported(ws, case):
    S.write_file(case, "Allrun", '#!/bin/sh\ncd "${0%/*}" || exit\n. $WM_PROJECT_DIR/bin/tools/RunFunctions\n'
                                 f"runApplication {SOLVER}\nrunApplication checkMesh\n")
    S.set_dict(case, "system/fvSolution", {"solvers/p/solver": "NoSuchSolver"})
    r = S.run(case, "Allrun")
    assert r["returncode"] == 0 and r["state"] == "completed_with_errors", r
    failed = r["steps"][0]
    assert failed["log"] == f"log.{SOLVER}" and failed["state"] == "failed" and "NoSuchSolver" in failed["error"]
    assert r["steps"][1] == {"log": "log.checkMesh", "state": "done"}
    assert S.solver_progress(case)["state"] == "failed"  # although it never came to a time step
    r = S.run(case, "Allrun")
    assert "skipped" in r["warning"] and SOLVER in r["warning"]


def test_a_solver_killed_in_a_script(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    S.write_file(case, "Allrun", '#!/bin/sh\ncd "${0%/*}" || exit\n. $WM_PROJECT_DIR/bin/tools/RunFunctions\n'
                                 f"runApplication {SOLVER}\nrunApplication checkMesh\n")
    job = S.run(case, "Allrun", wait_seconds=0)["job_id"]
    wait_for(lambda: S.job_status(job).get("progress", {}).get("steps", 0) > 3)
    assert S.job_status(job)["steps"] == [{"log": f"log.{SOLVER}", "state": "running"}]
    os.kill(int(re.search(r"^PID\s*:\s*(\d+)", (ws / case / f"log.{SOLVER}").read_text(), re.M).group(1)), 9)
    r = S.job_status(job, wait_seconds=60)
    assert r["returncode"] == 0 and r["state"] == "completed_with_errors" and "cut short" in r["warning"], r
    assert [s["state"] for s in r["steps"]] == ["stopped", "done"] and r["progress"]["state"] == S.solver_progress(case)["state"] == "stopped"


def test_script_can_be_followed_and_stopped(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    S.write_file(case, "Allrun", f'#!/bin/sh\ncd "${{0%/*}}" || exit\n. $WM_PROJECT_DIR/bin/tools/RunFunctions\nrunApplication {SOLVER}\n')
    job = S.run(case, "Allrun", wait_seconds=0)["job_id"]
    wait_for(lambda: S.job_status(job).get("progress", {}).get("steps", 0) > 3)
    prog = S.solver_progress(case)
    assert prog["running"] and prog["job_id"] == job and prog["state"] in ("in_progress", "diverging")
    with pytest.raises(FoamError, match="still running"):
        S.run(case, SOLVER)
    r = S.stop_job(job)
    assert r["job"]["state"] == "stopped" and r["job"]["stop_requested"] == "write", r
    assert "endTime" in entry(case, CONTROL, "stopAt")
    assert len(fields.time_dirs(ws / case)) == 2  # the state at the end was written


def test_each_job_reports_its_own_log(ws, case):
    first = S.run(case, SOLVER)["job_id"]
    S.set_dict(case, CONTROL, {"endTime": "15"})
    S.clean_case(case, keep_logs=True)
    second = S.run(case, SOLVER)["job_id"]
    assert S.job_status(first)["progress"]["steps"] == 10
    assert S.job_status(second)["progress"]["steps"] == 15
    assert S.job_status(first)["log"] == f"log.{SOLVER}.1"
    S.clean_case(case, keep_logs=True)
    S.run(case, SOLVER)
    assert S.job_status(first)["log"] is None  # only one previous log is kept


def test_concurrent_edits_and_polls(ws, case):
    errors = []

    def attempt(fn, *args, **kw):
        try:
            fn(*args, **kw)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    for i in range(3):
        value = str(20 + i)
        both = [threading.Thread(target=attempt, args=(S.set_dict, case, CONTROL, {k: value})) for k in ("endTime", "writeInterval")]
        for t in both:
            t.start()
        for t in both:
            t.join()
        assert value in entry(case, CONTROL, "endTime") and value in entry(case, CONTROL, "writeInterval")
    jobs = [S.run(case, "checkMesh", log=f"c{i}", wait_seconds=0)["job_id"] for i in range(3)]
    polls = [threading.Thread(target=lambda: [attempt(S.job_status, j, wait_seconds=20) for j in jobs]) for _ in range(4)]
    for t in polls:
        t.start()
    for t in polls:
        t.join()
    assert not errors
    assert all(S.job_status(j)["state"] == "succeeded" for j in jobs)


def test_sequence(ws, case):
    r = S.run_sequence(case, ["blockMesh -dict $FOAM_TUTORIALS/resources/blockMesh/pitzDaily" if ORG else "blockMesh",
                              {"app": SOLVER, "np": 2}, "reconstructPar -latestTime"])
    assert r["state"] == "succeeded", r
    assert [(s["app"], s["state"]) for s in r["steps"]] == [
        ("blockMesh", "succeeded"), ("decomposePar", "succeeded"), (SOLVER, "succeeded"), ("reconstructPar", "succeeded")]
    assert S.field_stats(case, "p")["time"] == "10"
    r = S.run_sequence(case, [f"{SOLVER} -noSuchOption", "checkMesh"])
    assert r["state"] == "failed" and len(r["steps"]) == 1 and "noSuchOption" in r["log_tail"], r


def test_stop_in_a_sequence_ends_it(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    job = S.run_sequence(case, [SOLVER, "checkMesh"], wait_seconds=0)["job_id"]
    wait_for(lambda: S.job_status(job).get("progress", {}).get("steps", 0) > 3)
    assert S.stop_job(job)["job"]["state"] == "stopped"
    steps = S.job_status(job)["steps"]
    assert [(s["app"], s["state"]) for s in steps] == [(SOLVER, "succeeded"), ("checkMesh", "not run")]
    assert "endTime" in entry(case, CONTROL, "stopAt")


def test_several_entries_on_a_running_case(ws, case):
    """The solver ignores what is written in the 10 s after it has read the file again."""
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    os.utime(ws / case / CONTROL, (time.time() - 3600,) * 2)
    job = S.run(case, SOLVER, wait_seconds=0)["job_id"]
    wait_for(lambda: S.job_status(job).get("progress", {}).get("steps", 0) > 3)
    S.set_dict(case, CONTROL, {"writeInterval": "500", "purgeWrite": "0", "endTime": "100"})
    assert S.job_status(job, wait_seconds=60)["state"] == "succeeded"
    assert (ws / case / f"log.{SOLVER}").read_text().count("\nTime = ") < 200  # it would converge after 280


def test_edits_from_two_servers(ws, case):
    """Each has the whole file rewritten, so that the last one could undo what the other has changed."""
    script = (
        "import pathlib, sys; from openfoam_mcp import server as S; from openfoam_mcp.config import Settings; "
        "S.configure(Settings(workspace=pathlib.Path(sys.argv[1]), bashrc=sys.argv[2] or None)); S._app().foam; print('ready', flush=True); sys.stdin.readline(); "
        "[S.set_dict(sys.argv[3], 'system/controlDict', {sys.argv[4]: str(100 + i)}) for i in range(5)]"
    )
    names = ("endTime", "writeInterval", "purgeWrite")
    servers = [
        subprocess.Popen([sys.executable, "-c", script, str(ws), BASHRC or "", case, name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        for name in names
    ]
    assert all("ready" in p.stdout.readline() for p in servers)
    for p in servers:
        p.stdin.write("\n")
        p.stdin.flush()
    assert [p.wait(60) for p in servers] == [0, 0, 0]
    assert all("104" in entry(case, CONTROL, name) for name in names)


def test_a_misspelt_method_is_not_kept(ws, case):
    S.run(case, "decomposePar", np=2)
    S.clean_case(case, processor_only=True)
    with pytest.raises(FoamError, match="scotchh"):
        S.run(case, SOLVER, np=2, decompose_method="scotchh")
    assert "scotchh" not in S.read_file(case, "system/decomposeParDict")


def test_directives_as_entries(ws, case):
    file, path = ("system/functions", "") if ORG else (CONTROL, "functions/")
    if ORG:
        S.write_file(case, file, "FoamFile { format ascii; class dictionary; object functions; }\n#includeFunc mag(U)\n")
    else:
        S.set_dict(case, file, {"functions": "{ #includeFunc mag(U) }"})
    other = "patchAverage(patch=outlet, fields=(p U))" if ORG else "components(U)"
    S.set_dict(case, file, {f"{path}#includeFunc yPlus": "", f"{path}#includeFunc {other}": ""})
    assert S.read_file(case, file).count("#includeFunc") == 3
    assert S.run(case, SOLVER)["state"] == "succeeded"
    assert {"mag(U)", "yPlus"} <= {p.name for p in (ws / case / "10").iterdir()}


def test_validate_and_compare(ws, case):
    assert S.validate_case(case)["verdict"].startswith("ready")
    assert set(S.compare_cases(case, TUTORIAL)["different"]) == {CONTROL}
    S.set_dict(case, "0/U", {"boundaryField/outlet/type": "noSuchCondition"}, remove=["boundaryField/upperWall"])
    problems = " ".join(S.validate_case(case)["errors"])
    assert "upperWall" in problems
    assert S.compare_cases(case, "base")["different"].keys() == {"0/U"}
    for slip in ("SIMPLE.pRefCell", "solvers.p.tolerance"):
        with pytest.raises(FoamError, match=f"slashes: '{slip.replace('.', '/')}'"):
            S.set_dict(case, "system/fvSolution", {slip: "0"})
    with pytest.raises(FoamError, match="slashes: 'SIMPLE/noSuchEntry'"):
        S.get_dict(case, "system/fvSolution", entry="SIMPLE.noSuchEntry")


def test_validation_names_what_stops_the_solver(ws, case):
    control = ws / case / CONTROL
    text = control.read_text()
    control.write_text(re.sub(r"(deltaT\s+\S+);", r"\1", text))
    assert "a semicolon is probably missing" in str(S.validate_case(case)["warnings"])
    control.write_text(text)
    assert "semicolon" not in str(S.validate_case(case))
    ok(S.run(case, SOLVER))
    S.set_dict(case, CONTROL, {"startFrom": "latestTime", "endTime": "12"})
    assert S.validate_case(case)["verdict"].startswith("ready")
    source = FOAM.tutorials / "resources/blockMesh/pitzDaily" if ORG else ws / case / "system/blockMeshDict"
    S.write_file(case, "system/finer", re.sub(r"\((\d+ \d+) 1\)", r"(\1 2)", source.read_text()))
    ok(S.run(case, "blockMesh", ["-dict", "system/finer"]))
    rep = S.validate_case(case)
    assert rep["verdict"] == "problems found" and "made again after them" in str(rep["errors"]), rep
    assert S.run(case, SOLVER)["state"] == "failed"


@pytest.mark.parametrize("there", ["", "simple { n (1 4 1); } hierarchical { n (1 4 1); order xyz; }", "n (1 4 1); order xyz;"], ids=["none", "places", "top"])
@pytest.mark.parametrize("method", ["simple", "hierarchical"])
def test_methods_with_a_number_of_parts(ws, case, method, there):
    path = ws / case / "system/decomposeParDict"
    if there:
        path.write_text("FoamFile { format ascii; class dictionary; object decomposeParDict; }\nnumberOfSubdomains 4;\nmethod scotch;\n" + there + "\n")
    with pytest.raises(FoamError, match=f"Nothing was started: '{method}' needs the number of parts") as e:
        S.run(case, SOLVER, np=2, decompose_method=method)
    if path.exists():
        S.set_dict(case, "system/decomposeParDict", dict([re.search(r"Set e.g. `(\w+) (\{.*?\})`", str(e.value)).groups()]))
    else:
        S.write_file(case, "system/decomposeParDict", re.search(r"`(.*?)`", str(e.value))[1])
    r = ok(S.run(case, SOLVER, np=2, decompose_method=method))
    assert f"with method '{method}'" in str(r["notes"])


def test_function_objects(ws, case):
    assert S.run(case, SOLVER, np=2)["state"] == "succeeded"
    r = S.post_process(case, "mag(U)")  # the results only exist in processor*/
    assert r["state"] == "succeeded" and r["times"] and any("mag(U)" in f for f in r["fields_written"]), r
    assert "warning" in S.post_process(case, "mag(noSuchField)")
    with pytest.raises(FoamError, match="No time '99'. Available: .*'10'"):
        S.post_process(case, "mag(U)", time="99")
    assert S.run(case, "reconstructPar")["state"] == "succeeded"
    r = S.post_process(case, "yPlus", with_solver=True)
    assert r["state"] == "succeeded", r
    path = next(f for f in r["postProcessing_files"] if f.endswith("yPlus.dat"))
    table = S.read_postprocessing(case, path)
    assert table["stats_by"] == "patch" and {"upperWall", "lowerWall"} <= set(table["stats"])
    one = S.read_postprocessing(case, path, where={"patch": "upperWall"})
    assert one["rows_total"] == 1 and "stats_by" not in one


def test_directives_survive_edits(ws, case):
    text = ('FoamFile { format ascii; class dictionary; object t; }\nspeed 5;\n#include "other"\n'
            "a { v $speed; w #calc \"2*$speed\"; }\nb { $a; x 1; }\n")
    S.write_file(case, "system/other", "FoamFile { format ascii; class dictionary; object other; }\ninner 1;\n")
    S.write_file(case, "system/test", text)
    S.set_dict(case, "system/test", {"b/x": "2", "new": "3"})
    after = S.read_file(case, "system/test")
    for kept in ("#include", "$speed", "#calc"):
        assert kept in after, after
    assert re.search(r"^\s*\$a\s*;", after, re.M), after
    assert re.search(r"x\s+2;", after) and re.search(r"new\s+3;", after)


def test_edits_keep_all_digits(ws, case):
    text = "FoamFile { format ascii; class dictionary; object t; }\nn 1;\npRef 101325.375;\nx (0.123456789012 0.1 2.00000001);\n"
    S.write_file(case, "system/test", text)
    S.set_dict(case, "system/test", {"n": "2", "omega": "104.71975512"})
    after = S.read_file(case, "system/test")
    for number in ("101325.375", "0.123456789012 0.1 2.00000001", "104.71975512"):
        assert number in after, after
    assert "101325.375" in entry(case, "system/test", "pRef")


def test_patterns_in_dictionaries(ws, case):
    text = ('FoamFile { format ascii; class dictionary; object t; }\nsolvers\n{\n    p { tolerance 1; }\n    "(U|k)" { tolerance 2; relTol 0; }\n'
            '    "(U|k)Final" { tolerance 3; }\n}\n"a.*" 5;\n')
    S.write_file(case, "system/test", text)
    read = lambda path: entry(case, "system/test", path)  # noqa: E731
    assert '"(U|k)"' in S.get_dict(case, "system/test", "solvers", keywords=True)
    assert "2" in read('solvers/"(U|k)"/tolerance') and "5" in read('"a.*"')
    S.set_dict(case, "system/test", {'solvers/"(U|k)"/tolerance': "7", '"a.*"': "6", "solvers/U": "{ tolerance 9; }", 'solvers/"(e|h)"': "{ tolerance 4; }"})
    assert "7" in read('solvers/"(U|k)"/tolerance') and "relTol" in read('solvers/"(U|k)"') and "6" in read('"a.*"')
    assert "9" in read("solvers/U/tolerance") and "4" in read('solvers/"(e|h)"/tolerance')
    with pytest.raises(FoamError, match="pattern"):
        S.set_dict(case, "system/test", {"solvers/k/tolerance": "1"})
    with pytest.raises(FoamError, match="pattern"):
        S.set_dict(case, "system/test", {}, remove=["solvers/k"])
    S.set_dict(case, "system/test", {}, remove=['solvers/"(U|k)Final"', '"a.*"'])
    after = S.read_file(case, "system/test")
    assert "Final" not in after and "a.*" not in after and '"(U|k)"' in after, after


def test_values_with_directives(ws, case):
    """They get into the file as they are, so that it means the same as one written by hand."""
    head = "FoamFile { format ascii; class dictionary; object t; }\nn 4;\n"
    S.write_file(case, "system/other", "inner 1;\n")
    calc = "#calc \"2*$n\"" if ORG else "#eval{ 2*$n }"
    values = {"a": "{ #include \"other\" }", "b": "{ x 1; c { #include \"other\"\n y $n; } #includeIfPresent \"none\"\n z 2; }", "m": calc, "l": f"{{ k {calc}; }}", "e": "$b"}
    S.write_file(case, "system/hand", head + "".join(f"{k} {v.replace(' }', chr(10) + '}')}{'' if v[0] == '{' else ';'}\n" for k, v in values.items()) + "last 2;\n")
    S.write_file(case, "system/test", head)
    S.set_dict(case, "system/test", values)
    S.set_dict(case, "system/test", {"last": "2"})  # nor does a later edit change them
    text = S.read_file(case, "system/test")
    assert text.count("#include ") == 2 and "#includeIfPresent" in text and "inner" not in text and "$b" in text, text
    full = [S.get_dict(case, f"system/{f}", expand=True).partition("\nn ")[2] for f in ("test", "hand")]  # the header names the file
    assert full[0] == full[1] and full[0].count("inner") == 3 and re.search(r"k +8;", full[0]), full[0]

    if ORG:
        (ws / case / "system" / "functions").unlink()  # goes before those in controlDict
    S.set_dict(case, CONTROL, {"functions": "{ #includeFunc yPlus }", "endTime": "2", "writeInterval": "2"})
    assert S.validate_case(case)["errors"] == []
    assert S.run(case, SOLVER)["state"] == "succeeded"
    assert list((ws / case / "postProcessing").rglob("yPlus.dat"))


def test_the_own_parser_reads_what_foamdictionary_writes(ws, case):
    text = ('FoamFile { format ascii; class dictionary; object t; }\nfunctions\n{\n    #includeFunc patchAverage(name=a, patch=inlet, fields=(p U))\n'
            '    #includeFunc yPlus\n    #remove (a "b.*")\n}\n#include "other"\nlast { $functions; x 1; }\n')
    S.write_file(case, "system/other", "inner 1;\n")
    S.write_file(case, "system/test", text)
    before = dictparse.read(ws / case / "system" / "test")
    S.set_dict(case, "system/test", {"last/x": "2"})
    before["last"]["x"] = "2"
    after = dictparse.read(ws / case / "system" / "test")
    del before["FoamFile"], after["FoamFile"]
    assert after == before


def test_entries_defined_twice(ws, case):
    """The two lines treat them differently: openfoam.com merges them, openfoam.org changes the first and uses the last."""
    head = "FoamFile { format ascii; class dictionary; object t; }\n"
    effective = lambda path: S.get_dict(case, "system/test", path, expand=True)  # noqa: E731
    S.write_file(case, "system/test", head + "n 5; a $n; n 10; b $n; z 1;\n")
    if ORG:
        assert "warning" not in S.set_dict(case, "system/test", {"z": "2", "a": "3"})
        assert "n = 10" in S.set_dict(case, "system/test", {"n": "7"})["warning"]
        assert "n = 10" in S.set_dict(case, "system/test", {}, remove=["n"])["warning"]
        S.write_file(case, "system/test", head + "s { a 1; b 1; } s { a 2; }\n")
        assert "s/a = 2" in S.set_dict(case, "system/test", {"s/a": "9", "s/b": "9"})["warning"]
        assert "9" in effective("s/b")
        return
    with pytest.raises(FoamError, match="defines 'n' more than once.*read_file and write_file"):
        S.set_dict(case, "system/test", {"z": "2"})
    assert "5" in effective("a") and "10" in effective("b")
    S.write_file(case, "system/test", head + "n 5; n 10; z 1;\n")
    S.set_dict(case, "system/test", {"z": "2"})
    assert "10" in effective("n") and "2" in effective("z")


@pytest.mark.skipif(ORG, reason="openfoam.org's foamDictionary does not take dots for separators")
def test_names_with_dots(ws, case):
    S.write_file(case, "system/test", 'FoamFile { format ascii; class dictionary; object t; }\nrho.air 1;\n".*" { type a; x 1; }\n')
    S.set_dict(case, "system/test", {"rho.air": "2", "rho.water": "3", '".*"/type': "b"}, remove=['".*"/x'])
    after = S.read_file(case, "system/test")
    assert re.search(r"^rho\.air +2;", after, re.M) and re.search(r"^rho\.water +3;", after, re.M) and re.search(r'^"\.\*"\s*\{\s*type +b;\s*\}', after, re.M), after


@pytest.mark.skipif(ORG, reason="openfoam.com notations")
def test_files_that_foamdictionary_reads_only_expanded(ws, case):
    head = "FoamFile { format ascii; class dictionary; object t; }\n"
    S.write_file(case, "system/test", head + 'n 2;\nd { q 1; }\nx #eval{ ($n + 1) * 2 };\ns { ${d}; #includeIfPresent "none" r 1; }\nlast 1;\n')
    full = S.get_dict(case, "system/test", expand=True)
    S.set_dict(case, "system/test", {"last": "2"})
    after = S.read_file(case, "system/test")
    assert "#eval" in after and "$d;" in after and "#includeIfPresent" in after, after
    assert S.get_dict(case, "system/test", expand=True) == re.sub(r"last( +)1;", r"last\g<1>2;", full)


@pytest.mark.skipif(not ORG, reason="openfoam.org reads X.orig where X is absent")
def test_control_dict_only_as_orig(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    control = ws / case / CONTROL
    control.rename(control.with_name("controlDict.orig"))
    job = S.run(case, SOLVER, wait_seconds=0)["job_id"]
    log = ws / case / f"log.{SOLVER}"
    wait_for(lambda: log.is_file() and log.read_text().count("\nTime = ") > 3)
    r = S.stop_job(job)
    assert r["job"]["state"] == "stopped" and r["job"]["stop_requested"] == "write", r
    assert "endTime" in entry(case, CONTROL, "stopAt")
    control.unlink()
    assert "100000" in entry(case, CONTROL, "endTime")
    assert "copy" in S.set_dict(case, CONTROL, {"endTime": "5"})["note"] and "5" in entry(case, CONTROL, "endTime")


@pytest.mark.skipif(not ORG, reason="openfoam.com's foamDictionary cannot edit such files")
def test_edits_of_the_other_branch(ws, case):
    text = "FoamFile { format ascii; class dictionary; object t; }\nmode on;\n#ifeq ($mode off)\nn 1;\n#else\nn 2;\n#endif\nm 1;\n"
    S.write_file(case, "system/test", text)
    assert "n = 2" in S.set_dict(case, "system/test", {"n": "5"})["warning"]
    assert "warning" not in S.set_dict(case, "system/test", {"m": "5"})


def test_links_out_of_the_case(ws, case, tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("original")
    for name in ("log.decomposePar", f"log.{SOLVER}"):
        (ws / case / name).symlink_to(outside)
    (ws / case / "log.checkMesh").symlink_to(tmp_path / "missing")
    assert S.run(case, "checkMesh")["state"] == "succeeded"
    assert S.run(case, SOLVER, np=2)["state"] == "succeeded"
    assert outside.read_text() == "original" and not (tmp_path / "missing").exists()


@pytest.mark.skipif(not ORG, reason="tutorial of openfoam.org")
def test_multi_region_in_parallel(ws):
    S.create_case("cht", "multiRegion/CHT/coolingCylinder2D")
    summary = S.case_summary("cht")
    assert summary["solver"].startswith("foamMultiRun (") and set(summary["regions"]) == {"fluid", "solid"}
    assert "U" in summary["regions"]["fluid"]["initial_conditions"]
    S.set_dict("cht", CONTROL, {"endTime": "0.05", "writeInterval": "0.05"})
    for app, *args in (["blockMesh"], ["splitMeshRegions", "-cellZones", "all"]):
        r = S.run("cht", app, args)
        assert r["state"] == "succeeded", r
    r = S.run("cht", "foamMultiRun", np=2)
    assert r["state"] == "succeeded", r
    prog = S.solver_progress("cht")
    assert prog["steps"] > 3 and {"fluid/Ux", "solid/e"} <= set(prog["residuals"])


# ---------------------------------------------------------------- nothing gets lost between a case and processor*/


def ok(result):
    assert result["state"] == "succeeded", result
    return result


def inlet(case, time):
    stats = S.field_stats(case, "U", time)["patches"]["inlet"]
    return stats.get("value") or [stats[c][0] for c in "xyz" if c in stats]


def highest(case, time="latest"):
    return S.field_stats(case, "p", time)["internal"]["min_max_mean"][1]


def test_a_second_parallel_run_replaces_the_results_of_the_first(ws, case):
    viscosity = ("constant/physicalProperties" if ORG else "constant/transportProperties", {"nu": "1e-2"})
    ok(S.run(case, SOLVER, np=2))
    ok(S.run(case, "reconstructPar"))
    first = S.field_stats(case, "p")
    assert "source" not in first
    S.set_dict(case, *viscosity)
    ok(S.run(case, SOLVER, np=2))
    second = S.field_stats(case, "p")
    assert second["time"] == "10" and "processor" in second["source"]
    assert second["internal"]["min_max_mean"][1] > 2 * first["internal"]["min_max_mean"][1]
    assert "latest_time_decomposed" in S.case_summary(case)["results"]
    with pytest.raises(FoamError):
        S.clean_case(case, processor_only=True)
    with pytest.raises(FoamError, match="run reconstructPar first"):
        S.run(case, SOLVER, np=3)
    ok(S.run(case, "reconstructPar", ["-fields", "(U)"]))  # p is still that of the first run
    with pytest.raises(FoamError):
        S.clean_case(case, processor_only=True)
    ok(S.run(case, "reconstructPar"))
    assert highest(case) == pytest.approx(second["internal"]["min_max_mean"][1], rel=0.01)

    # A shorter run in serial afterwards is the latest one, whatever the times in processor*/ are.
    S.set_dict(case, CONTROL, {"endTime": "5", "writeInterval": "5", "startFrom": "startTime"})
    S.clean_case(case, keep_processor=True)
    ok(S.run(case, SOLVER))
    latest = S.field_stats(case, "p")
    assert latest["time"] == "5" and "source" not in latest and "earlier run" in latest["note"]


def test_a_running_solver_keeps_its_subdomains(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100000", "writeInterval": "100000"})
    job = S.run(case, SOLVER, np=2, wait_seconds=0)["job_id"]
    try:
        wait_for(lambda: S.job_status(job).get("progress", {}).get("steps", 0) > 3)
        before = {p: p.stat().st_mtime for p in (ws / case).glob("processor*/constant/polyMesh/points*")}
        for call in (
            lambda: S.run_sequence(case, ["checkMesh", {"app": "checkMesh", "np": 3}]),
            lambda: S.run_sequence(case, ["blockMesh"]),
            lambda: S.run(case, "checkMesh", np=3),
            lambda: S.run(case, "blockMesh"),
        ):
            with pytest.raises(FoamError, match=f"Job '{job}' is still running"):
                call()
        time.sleep(0.3)
        S.set_dict(case, "0/U", {"boundaryField/inlet/value": "uniform (11 0 0)"})
        ok(S.run(case, "checkMesh", np=2))  # looks at the mesh only: no reason to refuse
        assert before == {p: p.stat().st_mtime for p in (ws / case).glob("processor*/constant/polyMesh/points*")} and len(before) == 2
    finally:
        S.stop_job(job, "kill")


def test_simultaneous_parallel_runs_decompose_once(ws, case):
    out = []

    def check(n):
        out.append(S.run(case, "checkMesh", np=2, log=f"log.check{n}"))

    threads = [threading.Thread(target=check, args=(n,)) for n in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert [r["state"] for r in out] == ["succeeded"] * 3, out
    assert sum("decomposed into 2" in str(r.get("notes")) for r in out) == 1


def boxes(value):
    """A setFieldsDict that sets p in the front part of the step."""
    if ORG:
        body = f"defaultValues {{ p 0; }}\nzones\n{{\n    front {{ type box; box (-1 -1 -1) (0.1 1 1); values {{ p {value}; }} }}\n}}\n"
    else:
        body = (f"defaultFieldValues ( volScalarFieldValue p 0 );\nregions ( boxToCell {{ box (-1 -1 -1) (0.1 1 1); "
                f"fieldValues ( volScalarFieldValue p {value} ); }} );\n")
    return "FoamFile { format ascii; class dictionary; object setFieldsDict; }\n" + body


def test_initial_fields_set_in_parallel_or_between_runs(ws, case):
    S.write_file(case, "system/setFieldsDict", boxes(7))
    ok(S.run(case, "setFields", np=2))
    assert highest(case, "0") == 7
    with pytest.raises(FoamError, match="-withZero -time 0 .*first"):
        S.run(case, SOLVER, np=3)
    with pytest.raises(FoamError):
        S.clean_case(case, processor_only=True)
    r = ok(S.run_sequence(case, [{"app": SOLVER, "np": 2}]))
    assert [s["app"] for s in r["steps"]] == [SOLVER]
    assert highest(case, "0") == 7
    ok(S.run(case, "reconstructPar", ["-withZero"]))

    # Setting them in serial, in a sequence that is repeated with the results of the first one still there.
    steps = ["setFields", {"app": SOLVER, "np": 2}]
    S.set_dict(case, CONTROL, {"startFrom": "startTime"})
    for value in (3, 4):
        time.sleep(0.3)
        S.write_file(case, "system/setFieldsDict", boxes(value))
        r = ok(S.run_sequence(case, steps))
        assert [s["app"] for s in r["steps"]] == ["setFields", "decomposePar", SOLVER], r
        for proc in fields.processor_dirs(ws / case):
            assert str(value) in re.findall(r"\b\d+\b", (proc / "0" / "p").read_text().split("internalField")[1].split("boundaryField")[0])
        assert "10" in fields.time_dirs(fields.processor_dirs(ws / case)[0])


def test_fields_made_in_parallel_survive_edits_of_others(ws, case):
    """decomposePar -fields writes all of them, and never the files they include."""
    S.write_file(case, "0/include/speed", "speed 11;\n")
    text = S.read_file(case, "0/U").replace("(10 0 0)", "($speed 0 0)")
    S.write_file(case, "0/U", re.sub(r"^dimensions", '#include "include/speed"\ndimensions', text, count=1, flags=re.M))
    S.write_file(case, "system/setFieldsDict", boxes(7))
    ok(S.run(case, "setFields", np=2))
    S.set_dict(case, CONTROL, {"startFrom": "startTime"})
    assert "notes" not in ok(S.run(case, SOLVER, np=2)) and highest(case, "0") == 7 and inlet(case, "10")[0] == 11
    S.write_file(case, "0/include/speed", "speed 12;\n")
    r = ok(S.run_sequence(case, [{"app": SOLVER, "np": 2}]))
    assert "0/include/speed changed" in r["steps"][-1]["note"] and highest(case, "0") == 7 and inlet(case, "10")[0] == 12
    assert "notes" not in ok(S.run(case, SOLVER, np=2))
    with pytest.raises(FoamError, match="initial fields that were changed in parallel"):
        S.clean_case(case, processor_only=True)
    ok(S.run_sequence(case, ["reconstructPar -withZero", {"app": SOLVER, "np": 3}]))
    assert highest(case, "0") == 7
    later = {"numberOfSubdomains": "7"}  # meant for a later run, but neither line starts a solver on fewer ranks than that
    S.set_dict(case, "system/decomposeParDict", later)
    assert "from 7 to 3" in str(ok(S.run(case, SOLVER, np=3))["notes"])
    S.set_dict(case, "system/decomposeParDict", later)
    assert "from 7 to 3" in S.check_mesh(case)["note"]
    S.set_dict(case, "system/decomposeParDict", later)
    assert "from 7 to 3" in ok(S.post_process(case, "mag(U)", time="10"))["note"]
    S.set_dict(case, "system/decomposeParDict", later)
    ok(S.run_sequence(case, ["reconstructPar", "checkMesh"]))
    S.set_dict(case, "system/decomposeParDict", later)
    ok(S.run(case, "reconstructPar"))


def test_changes_in_parallel_survive_whatever_they_are(ws, case):
    """A small change of a large value, in one subdomain only, and a copy of the case that has lost the times of its files."""
    S.set_dict(case, "0/p", {"internalField": "uniform 100000", "boundaryField/outlet/value": "uniform 100000"})
    box = "(-1 -1 -1) (0.02 1 1)"
    com = f"defaultFieldValues ( volScalarFieldValue p 100000 ); regions ( boxToCell {{ box {box}; fieldValues ( volScalarFieldValue p 100005 ); }} );"
    org = f"defaultValues {{ p 100000; }} zones {{ cells {{ type box; box {box}; values {{ p 100005; }} }} }}"
    S.write_file(case, "system/setFieldsDict", "FoamFile { format ascii; class dictionary; object setFieldsDict; }\n" + (org if ORG else com) + "\n")
    ok(S.run_sequence(case, [{"app": "decomposePar", "np": 2}, {"app": "setFields", "np": 2}]))
    assert len(fields.processor_dirs(ws / case)) == 2
    shutil.copytree(ws / case, ws / "copied", copy_function=shutil.copyfile)
    for name in (case, "copied"):
        with pytest.raises(FoamError, match=r"changed in parallel \(p at time 0\)"):
            S.clean_case(name, processor_only=True)
        S.set_dict(name, "0/U", {"boundaryField/inlet/value": "uniform (12 0 0)"})
        assert "0/U changed" in str(ok(S.run(name, SOLVER, np=2))["notes"])
        assert S.field_stats(name, "p", "0")["internal"]["min_max_mean"][1] == 100005
        ok(S.run(name, "reconstructPar", ["-withZero"]))
        S.clean_case(name, processor_only=True)
    ok(S.run(case, SOLVER, np=2))
    ok(S.run(case, "renumberMesh", ["-overwrite"]))
    with pytest.raises(FoamError, match="got another mesh since"):
        S.run(case, "reconstructPar")


def test_a_shorter_rerun_is_the_latest(ws, case):
    S.set_dict(case, CONTROL, {"startFrom": "startTime", "writeInterval": "5"})
    ok(S.run(case, SOLVER, np=2))
    S.set_dict(case, CONTROL, {"endTime": "5"})
    S.set_dict(case, "0/U", {"boundaryField/inlet/value": "uniform (20 0 0)"})
    ok(S.run_sequence(case, [{"app": SOLVER, "np": 2}]))
    r = S.run_sequence(case, [{"app": SOLVER, "np": 2}])
    assert "earlier run, up to time 10, stay beside" in str(r["notes"])
    latest = S.field_stats(case, "U")
    assert latest["time"] == "5" and "10 are from an earlier run" in latest["note"] and inlet(case, "5")[0] == 20 and inlet(case, "10")[0] == 10
    r = S.post_process(case, "mag(U)")
    assert r["times"] == ["5s" if ORG else "5"] and S.field_stats(case, "mag(U)")["time"] == "5"
    assert S.case_summary(case)["results"]["latest_time_decomposed"] == "5" and S._saved_times(ws / case)[0] == ["0", "5"]


def test_what_only_the_case_has(ws, case):
    ok(S.run(case, SOLVER, np=2))
    ok(S.run(case, "reconstructPar"))
    S.set_dict(case, CONTROL, {"startFrom": "latestTime", "endTime": "20"})
    ok(S.run(case, SOLVER))
    S.set_dict(case, "20/U", {"boundaryField/inlet/value": "uniform (12 0 0)"})
    S.set_dict(case, CONTROL, {"endTime": "30"})
    r = ok(S.run(case, SOLVER, np=2))
    assert "starts from time 20, which only the case has" in str(r["notes"]) and inlet(case, "30")[0] == 12

    # Directories that are imported count as new, however old their files are.
    S.create_case("donor", "base")
    S.set_dict("donor", "0/U", {"boundaryField/inlet/value": "uniform (13 0 0)"})
    for f in (ws / "donor/0").iterdir():
        os.utime(f, (1e9, 1e9))
    S.set_dict(case, CONTROL, {"startFrom": "startTime"})
    S.clean_case(case, discard_processor_data=True)
    ok(S.run(case, "checkMesh", np=2))
    S.import_file(case, "donor/0", "./")
    ok(S.run(case, SOLVER, np=2))
    assert inlet(case, "30")[0] == 13


def test_restart_in_parallel_uses_edited_fields(ws, case):
    ok(S.run(case, SOLVER, np=2))
    ok(S.run(case, "reconstructPar"))
    time.sleep(0.3)
    S.set_dict(case, "10/U", {"boundaryField/inlet/value": "uniform (20 0 0)"})
    S.set_dict(case, CONTROL, {"startFrom": "latestTime", "endTime": "20"})
    r = ok(S.run(case, SOLVER, np=2))
    assert "10/U changed" in str(r["notes"])
    assert inlet(case, "20")[0] == 20


BOX = """FoamFile { format ascii; class dictionary; object blockMeshDict; }
scale 1;
vertices ((0 0 0)(4 0 0)(4 2 0)(0 2 0)(0 0 2)(4 0 2)(4 2 2)(0 2 2));
blocks ( hex (0 1 2 3 4 5 6 7) (16 8 8) simpleGrading (1 1 1) );
boundary
(
    inlet { type patch; faces ((0 4 7 3)); }
    outlet { type patch; faces ((1 2 6 5)); }
    sides { type wall; faces ((0 1 5 4)(3 7 6 2)(0 3 2 1)(4 5 6 7)); }
);
"""
SNAPPY = """FoamFile { format ascii; class dictionary; object snappyHexMeshDict; }
castellatedMesh true; snap false; addLayers false;
geometry { ball { type %s; centre (1 1 1); radius 0.4; } }
castellatedMeshControls
{
    maxLocalCells 100000; maxGlobalCells 200000; minRefinementCells 0; nCellsBetweenLevels 2; features ();
    refinementSurfaces { ball { level (1 1); patchInfo { type wall; } } }
    resolveFeatureAngle 30; refinementRegions {} %s (3.01 1.01 1.01); allowFreeStandingZoneFaces true;
}
snapControls { nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; }
addLayersControls
{
    relativeSizes true; layers {} expansionRatio 1; finalLayerThickness 0.3; minThickness 0.1; nGrow 0; featureAngle 60;
    nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3; minMedianAxisAngle 90; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50;
}
meshQualityControls
{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-30; minArea -1;
    minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}
mergeTolerance 1e-6;
""" % (("sphere", "insidePoint") if ORG else ("searchableSphere", "locationInMesh"))
FIELD = """FoamFile {{ format ascii; class {cls}; object {name}; }}
dimensions {dims};
internalField uniform {value};
boundaryField
{{
    inlet {{ {inlet} }}
    outlet {{ {outlet} }}
    sides {{ type slip; }}
    ball {{ {ball} }}
}}
"""


@pytest.fixture
def ball(ws, case):
    """A box to be meshed around a sphere, without a decomposeParDict."""
    d = ws / case
    for f in [*(d / "0").iterdir(), *(d / "constant" / "polyMesh").iterdir()]:
        f.unlink()
    (d / "system/blockMeshDict").write_text(BOX)
    (d / "system/snappyHexMeshDict").write_text(SNAPPY)
    fixed = "type fixedValue; value uniform {};".format
    (d / "0/U").write_text(FIELD.format(cls="volVectorField", name="U", dims="[0 1 -1 0 0 0 0]", value="(1 0 0)",
                                        inlet=fixed("(1 0 0)"), outlet="type zeroGradient;", ball="type noSlip;"))
    (d / "0/p").write_text(FIELD.format(cls="volScalarField", name="p", dims="[0 2 -2 0 0 0 0]", value="0",
                                        inlet="type zeroGradient;", outlet=fixed("0"), ball="type zeroGradient;"))
    S.set_dict(case, "constant/momentumTransport" if ORG else "constant/turbulenceProperties", {"simulationType": "laminar"})
    (d / "system/functions").unlink(missing_ok=True)
    if not ORG:
        S.set_dict(case, CONTROL, remove=["functions"])  # stream lines of k
    return case


def test_mesh_and_solve_in_parallel(ws, ball):
    ok(S.run(ball, "blockMesh"))
    ok(S.run(ball, "snappyHexMesh", ["-overwrite"], np=2))
    if ORG:
        assert "ptscotch" in S.read_file(ball, "system/decomposeParDict")
    r = ok(S.run(ball, "checkMesh", np=2))
    assert r["check"]["stats"]["cells"] > 1024
    made, rep = S.case_summary(ball)["mesh"], S.validate_case(ball)
    assert made["size"]["nCells"] == r["check"]["stats"]["cells"] and "ball" in [p["name"] for p in made["patches"]] and "processor*/" in made["source"]
    assert rep["verdict"] == "ready" and any("mesh in processor*/" in x for x in rep["checked"]), rep
    # The mesh is only in processor*/ now. An edit of the boundary conditions has to get there, and must not cost the mesh.
    time.sleep(0.3)
    S.set_dict(ball, "0/U", {"boundaryField/inlet/value": "uniform (2 0 0)"})
    notes = str(ok(S.run(ball, SOLVER, np=2))["notes"])
    assert "0/U changed: copied" in notes and "processor boundaries" in notes
    assert S.field_stats(ball, "U")["internal"]["magnitude"][1] > 1.9
    S.set_dict(ball, CONTROL, {"startFrom": "startTime"})
    S.set_dict(ball, "0/U", {"boundaryField/inlet/value": "uniform (3 0 0)"})  # and again
    assert "0/U changed: copied" in str(ok(S.run(ball, SOLVER, np=2))["notes"]) and inlet(ball, "10")[0] == 3
    assert "is only in its processor*/ and was NOT copied" in S.create_case(f"{ball}_copy", ball)["warning"]
    with pytest.raises(FoamError, match="reconstructPar -constant" if ORG else "reconstructParMesh -constant"):
        S.run(ball, SOLVER, np=3)
    with pytest.raises(FoamError):
        S.clean_case(ball, processor_only=True)
    for app, *args in ([["reconstructPar", "-constant"]] if ORG else [["reconstructParMesh", "-constant"], ["reconstructPar"]]):
        ok(S.run(ball, app, args))
    assert S.run(ball, "checkMesh")["check"]["stats"]["cells"] == r["check"]["stats"]["cells"]
    ok(S.run(ball, SOLVER, np=3))


def test_a_mesh_without_overwrite(ws, ball):
    """openfoam.com puts it into new time directories."""
    ok(S.run(ball, "blockMesh"))
    ok(S.run(ball, "snappyHexMesh", np=2))
    with pytest.raises(FoamError, match="a mesh that was made in parallel" if ORG else "a mesh at time 1"):
        S.run(ball, "checkMesh", np=3)
    with pytest.raises(FoamError, match="reconstructPar -constant first" if ORG else "reconstructParMesh first"):
        S.clean_case(ball, processor_only=True)
    ok(S.run(ball, *(["reconstructPar", ["-constant"]] if ORG else ["reconstructParMesh"])))
    S.clean_case(ball, processor_only=True)
    assert S.run(ball, "checkMesh", ["-latestTime"])["check"]["stats"]["cells"] > 1024


def test_a_reconstructed_mesh_is_not_a_new_one(ws, ball):
    ok(S.run(ball, "blockMesh"))
    ok(S.run(ball, "snappyHexMesh", ["-overwrite"], np=2))
    S.set_dict(ball, CONTROL, {"writeInterval": "5"})
    ok(S.run(ball, SOLVER, np=2))
    for app, *args in ([["reconstructPar", "-constant", "-latestTime"]] if ORG else [["reconstructParMesh", "-constant"], ["reconstructPar", "-latestTime"]]):
        ok(S.run(ball, app, args))
    for _ in range(2):  # which pushes the log of the first call out
        ok(S.run(ball, "reconstructPar", ["-latestTime"]))
    S.set_dict(ball, CONTROL, {"endTime": "15", "startFrom": "latestTime"})
    assert "notes" not in ok(S.run(ball, SOLVER, np=2))  # time 5 is still only in processor*/
    ok(S.run(ball, "blockMesh"))
    with pytest.raises(FoamError, match="was made again after the case was decomposed"):
        S.run(ball, SOLVER, np=2)


@pytest.mark.skipif(ORG, reason="openfoam.org's refineMesh writes to constant/")
def test_a_finer_mesh_without_overwrite(ws, ball):
    """refineMesh puts it into a time directory. openfoam.com's decomposePar does not look there, and its reconstructPar filled up with zeros."""
    S.set_dict(ball, CONTROL, {"startFrom": "startTime"})
    ok(S.run(ball, "blockMesh"))
    ok(S.run(ball, SOLVER, np=2))
    S.write_file(ball, "system/refineMeshDict", "FoamFile { format ascii; class dictionary; object refineMeshDict; }\n")
    ok(S.run(ball, "refineMesh", ["-all"]))
    with pytest.raises(FoamError, match="at time 1 the case has another mesh"):
        S.run(ball, "reconstructPar")
    assert not (ws / ball / "10").exists()


def test_a_field_from_before_the_mesh_was_put_together(ws, case):
    """openfoam.com numbers the cells rank by rank then: 0/p of the case, set in serial, belongs to other cells after that."""
    S.write_file(case, "system/setFieldsDict", boxes(7))
    ok(S.run(case, "setFields"))
    if ORG:
        actions = "actions ( { name c0; type cellSet; action new; source boxToCell; box (-1 -1 -1) (0 1 1); } );"
    else:
        actions = "actions ( { name c0; type cellSet; action new; source boxToCell; box (-1 -1 -1) (0 1 1); } { name z0; type cellZoneSet; action new; source setToCellZone; set c0; } );"
    S.write_file(case, "system/topoSetDict", "FoamFile { format ascii; class dictionary; object topoSetDict; }\n" + actions)
    ok(S.run(case, "topoSet", np=2))
    p = ws / case / "0/p"
    before = p.read_bytes()
    if not ORG:
        ok(S.run(case, "reconstructParMesh", ["-constant"]))
        S.set_dict(case, "0/p", {"boundaryField/inlet": "{ type fixedValue; value uniform 5; }"})
        assert "0/p: written before reconstructParMesh" in str(S.validate_case(case)["warnings"])
        with pytest.raises(FoamError, match="0/p changed in the case, but 0/p in processor.* is newer"):
            S.run(case, SOLVER, np=2)
        ok(S.run(case, "reconstructPar", ["-withZero", "-time", "0", "-fields", "'(p)'"]))  # as advised, with the quotes for a shell
        assert p.read_bytes() != before and "written before" not in str(S.validate_case(case)["warnings"])
    S.set_dict(case, "0/p", {"boundaryField/inlet": "{ type fixedValue; value uniform 5; }"})
    r = ok(S.run(case, SOLVER, np=2))
    assert "0/p changed" in r["notes"][0]
    assert highest(case, "0") == 7


def test_the_order_of_the_cells_is_remembered(ws, case):
    """Also after the logs of later runs, and by the programs that write the field anew."""
    S.write_file(case, "system/setFieldsDict", boxes(7))
    S.set_dict(case, CONTROL, {"startFrom": "startTime", "endTime": "2", "writeInterval": "2"})
    ok(S.run(case, "setFields"))
    ok(S.run(case, "renumberMesh", ["-overwrite"], np=2))
    join = {"app": "reconstructPar", "args": ["-constant"]} if ORG else {"app": "reconstructParMesh", "args": ["-constant"]}
    ok(S.run(case, **join))
    told = "0/p: written before reconstructPar"
    for _ in range(3):
        assert told in str(S.validate_case(case)["warnings"])
        ok(S.run(case, SOLVER, np=2))
        ok(S.run(case, "reconstructPar"))
    S.clean_case(case, processor_only=True, discard_processor_data=True)
    S.set_dict(case, "0/p", {"boundaryField/inlet": "{ type fixedValue; value uniform 5; }"})
    r = ok(S.run_sequence(case, [{"app": "renumberMesh", "args": ["-overwrite"]}, SOLVER]))
    assert told in r["steps"][0]["note"], r
    ok(S.run(case, "setFields"))
    assert "written before" not in str(S.validate_case(case)["warnings"])


def test_a_mesh_that_was_only_read_is_not_a_new_one(ws, case):
    """reconstructPar -constant finds nothing to do for it after a solver has run."""
    S.write_file(case, "system/setFieldsDict", boxes(7))
    ok(S.run(case, "setFields"))
    S.create_case("meshed_later", case)  # so that the field is older than the mesh
    shutil.rmtree(ws / "meshed_later/constant/polyMesh")
    ok(S.run("meshed_later", "blockMesh", ["-dict", "$FOAM_TUTORIALS/resources/blockMesh/pitzDaily"] if ORG else []))
    ok(S.run("meshed_later", SOLVER, np=2))
    ok(S.run("meshed_later", "reconstructPar", ["-constant"] if ORG else []))
    S.clean_case("meshed_later", processor_only=True)
    assert "written before" not in str(S.validate_case("meshed_later")["warnings"])


def test_mesh_solve_reconstruct_as_a_sequence(ws, ball):
    r = ok(S.run_sequence(ball, ["blockMesh", {"app": "snappyHexMesh", "args": ["-overwrite"], "np": 2}, {"app": SOLVER, "np": 2}]))
    assert [s["app"] for s in r["steps"]] == ["blockMesh", "decomposePar", "snappyHexMesh", SOLVER]
    assert "processor boundaries" in r["steps"][-1]["note"]
    with pytest.raises(FoamError, match="Nothing was started"):  # would drop the mesh and the results
        S.run_sequence(ball, ["blockMesh", {"app": SOLVER, "np": 2}])


def test_regions_in_a_sequence(ws):
    if not ORG:
        pytest.skip("the tutorial is one of openfoam.org")
    S.create_case("cht2", "multiRegion/CHT/coolingCylinder2D")
    S.set_dict("cht2", CONTROL, {"endTime": "0.05", "writeInterval": "0.05"})
    steps = ["blockMesh", "splitMeshRegions -cellZones all", {"app": "foamMultiRun", "np": 2}, "reconstructPar -latestTime"]
    r = ok(S.run_sequence("cht2", steps))
    assert r["steps"][-1]["app"] == "reconstructPar"
    assert S.field_stats("cht2", "T", region="solid")["time"] == "0.05"
    S.clean_case("cht2", processor_only=True)
    S.set_dict("cht2", CONTROL, {"endTime": "0.1"})  # with the old one the results would be those that the case has
    ok(S.run("cht2", "foamMultiRun", np=2))
    ok(S.run("cht2", "reconstructPar", ["-region", "fluid"]))
    with pytest.raises(FoamError):  # the solid is only in processor*/
        S.clean_case("cht2", processor_only=True)


def test_meshing_a_multi_region_case_twice(ws):
    """The mesher starts from the main mesh, which `decomposePar -allRegions` leaves out."""
    if not ORG:
        pytest.skip("the tutorial is one of openfoam.org")
    S.create_case("cht3", "multiRegion/CHT/coolingCylinder2D")
    S.set_dict("cht3", CONTROL, {"endTime": "0.05", "writeInterval": "0.05"})
    steps = [
        "blockMesh", {"app": "splitMeshRegions", "args": ["-cellZones", "all"], "np": 2}, "reconstructPar -constant", {"app": "foamMultiRun", "np": 2},
        "reconstructPar -latestTime",
    ]
    ok(S.run_sequence("cht3", steps))
    cells = ok(S.run("cht3", "checkMesh", np=2))["check"]["stats"]["cells"]
    S.clean_case("cht3")
    ok(S.run_sequence("cht3", steps))
    assert S.run("cht3", "checkMesh", np=2)["check"]["stats"]["cells"] == cells
    assert S.field_stats("cht3", "T", region="solid")["time"] == "0.05"


def test_a_film_made_in_parallel(ws):
    """Its mesh is put together before the solver runs, while nobody has divided its fields yet."""
    if not ORG:
        pytest.skip("the tutorial is one of openfoam.org")
    S.create_case("film", "multiRegion/film/cylinder")
    S.set_dict("film", CONTROL, {"deltaT": "1e-4", "endTime": "1e-4", "writeInterval": "1e-4", "adjustTimeStep": "no"})
    ok(S.run("film", "blockMesh", ["-region", "fluid"]))
    ok(S.run("film", "extrudeToRegionMesh", ["-region", "fluid"], np=2))
    ok(S.run("film", "reconstructPar", ["-constant"]))
    r = ok(S.run("film", "foamMultiRun", np=2))
    assert "0/film/T" in str(r["notes"]), r
    ok(S.run("film", "reconstructPar"))
    assert S.field_stats("film", "T", region="film")["time"] == "0.0001" and "processor0" in S.clean_case("film")["removed"]


def test_an_adaptive_mesh_in_serial_and_in_parallel_by_turns(ws):
    """The mesh of each time is that of the solver, and no reason to refuse the next run."""
    S.create_case("amr", "incompressibleVoF/damBreak3D" if ORG else "multiphase/interFoam/laminar/damBreakWithObstacle")
    mesh = ws / "amr/system/blockMeshDict"
    mesh.write_text(re.sub(r"\((32 32 32|\d+ \d+ \d+)\)(\s*simpleGrading)", r"(8 8 8)\2", mesh.read_text()))
    if not (ws / "amr/0").is_dir():
        ok(S.run("amr", "restore0Dir"))
    solver, step = ("foamRun", 0.01) if ORG else ("interFoam", 0.02)
    S.set_dict("amr", CONTROL, {
        "startFrom": "latestTime", "deltaT": "0.002", "adjustTimeStep": "no", "writeControl": "runTime", "writeInterval": str(step), "writeCompression": "off",
    })
    for app in ("blockMesh",) if ORG else ("blockMesh", "setFields"):
        ok(S.run("amr", app))
    join = [] if ORG else ["reconstructParMesh"]
    for k, np in enumerate((2, 1, 2, 1), 1):
        S.set_dict("amr", CONTROL, {"endTime": f"{k * step:g}"})
        assert not [w for w in S.validate_case("amr")["warnings"] if "refused" in w]
        ok(S.run("amr", solver, np=np))
        for app in [*join, "reconstructPar"] if np > 1 else []:
            ok(S.run("amr", app))
    assert fields.time_dirs(ws / "amr") == ["0", *(f"{k * step:g}" for k in range(1, 5))]
    assert S.run("amr", "checkMesh", ["-latestTime"])["check"]["stats"]["cells"] > 512


def test_paths_that_openfoam_org_cannot_use(ws):
    if not ORG:
        assert S.create_case("coprocessor", "base")
        return
    with pytest.raises(FoamError, match="contains 'processor'"):
        S.create_case("coprocessor", "base")


def test_post_processing_is_terminated(ws, case):
    S.set_dict(case, CONTROL, {"endTime": "100", "writeInterval": "1", "purgeWrite": "0"})
    ok(S.run(case, SOLVER))
    job = S.post_process(case, "vorticity", time="all", wait_seconds=0)["job_id"]
    log = wait_for(lambda: next((p for p in (ws / case).glob("log.*ostProcess*") if "Time = " in p.read_text()), None))
    r = S.stop_job(job)
    assert "terminated" in r["note"] and "Time = 100" not in log.read_text(), r
    assert "writeNow" not in entry(case, CONTROL, "stopAt")
