"""Path sandboxing and application allow-listing."""

import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

from openfoam_mcp.config import Settings
from openfoam_mcp.errors import FoamError
from openfoam_mcp.foam import FoamEnv
from openfoam_mcp.paths import case_file, from_windows, resolve_case


@pytest.fixture
def settings(tmp_path):
    ws = tmp_path / "ws"
    (ws / "c1" / "system").mkdir(parents=True)
    return Settings(workspace=ws)


def test_resolve_case_inside_workspace(settings):
    assert resolve_case(settings, "c1") == (settings.workspace / "c1").resolve()


@pytest.mark.parametrize("bad", ["../outside", "/etc", "c1/../../x", ""])
def test_resolve_case_rejects_escapes(settings, bad):
    with pytest.raises(FoamError):
        resolve_case(settings, bad, must_exist=False)


def test_extra_roots(settings, tmp_path):
    other = tmp_path / "other" / "case"
    (other / "system").mkdir(parents=True)
    with pytest.raises(FoamError):
        resolve_case(settings, str(other))
    settings.extra_roots = [tmp_path / "other"]
    assert resolve_case(settings, str(other)) == other.resolve()


def test_case_file_rejects_escape(settings):
    case = settings.workspace / "c1"
    assert case_file(case, "system/controlDict") == (case / "system" / "controlDict").resolve()
    for bad in ("../c2/x", "/etc/passwd", "system/../../x"):
        with pytest.raises(FoamError):
            case_file(case, bad)


def test_windows_paths():
    assert from_windows(r"C:\Users\me\case") == "/mnt/c/Users/me/case"
    assert from_windows("D:/data") == "/mnt/d/data"
    assert from_windows("/home/me") == "/home/me"


def _fake_foam(tmp_path: Path) -> FoamEnv:
    appbin = tmp_path / "platforms" / "bin"
    appbin.mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    for name in ("blockMesh", "foamRun"):
        exe = appbin / name
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
    return FoamEnv({"WM_PROJECT_DIR": str(tmp_path), "FOAM_APPBIN": str(appbin), "WM_PROJECT_VERSION": "14"})


def test_app_allow_list(tmp_path):
    foam = _fake_foam(tmp_path)
    case = tmp_path / "case"
    case.mkdir()
    (case / "Allrun").write_text("#!/bin/sh\n")
    assert foam.resolve_app("blockMesh")[0].endswith("blockMesh")
    assert foam.resolve_app("./Allrun", case) == ["bash", str(case / "Allrun")]
    for bad in ("rm", "/bin/sh", "../platforms/bin/blockMesh", "bash"):
        with pytest.raises(FoamError):
            foam.resolve_app(bad, case)
    with pytest.raises(FoamError):
        foam.resolve_app("Allrun", case, allow_scripts=False)


def test_a_link_to_a_case_is_not_the_case(tmp_path):
    from openfoam_mcp import server as S

    S.configure(Settings(workspace=tmp_path))
    (tmp_path / "real" / "system").mkdir(parents=True)
    (tmp_path / "real2" / "system").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    with pytest.raises(FoamError, match="link to real"):
        S.delete_case("alias", confirm=True)
    with pytest.raises(FoamError, match="link to real"):
        S.create_case("alias", "real2", overwrite=True)
    assert (tmp_path / "real" / "system").is_dir()
    assert S.delete_case("real", confirm=True)["deleted"]


def test_shared_files_are_copied_before_they_are_changed(tmp_path):
    from openfoam_mcp import server as S

    S.configure(Settings(workspace=tmp_path / "ws"))
    case = tmp_path / "ws" / "c"
    (case / "system").mkdir(parents=True)
    (tmp_path / "ws" / "common").write_text("numberOfSubdomains 2;")
    target = case / "system" / "decomposeParDict"
    target.symlink_to("../../common")
    assert S._own_file(case, target) == target and not target.is_symlink() and "2" in target.read_text()
    for outside in (tmp_path / "secret", tmp_path / "missing"):
        (tmp_path / "secret").write_text("x")
        target.unlink()
        target.symlink_to(outside)
        with pytest.raises(FoamError, match="is a link to"):
            S._own_file(case, target)
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize(
    ("file", "seen"),
    [("system/controlDict", True), ("system/fvSolution", True), ("constant/physicalProperties", True), ("system/blockMeshDict", False),
     ("0/U", False), ("0.orig/U", False), ("12.5/p", False), ("system/decomposeParDict", False), ("constant/polyMesh/boundary", False)],
)
def test_which_edits_a_running_solver_sees(file, seen):
    from openfoam_mcp import server as S

    assert ("will re-read" in S._live_note(file)) is seen


def test_clean_case_protects_unreconstructed_processor_data(tmp_path):
    """A mesh made by parallel snappyHexMesh lives only in processor*/ until reconstructed."""
    import os

    from openfoam_mcp import server as S

    ws = tmp_path / "ws"
    case = ws / "c"
    (case / "system").mkdir(parents=True)
    (case / "constant" / "polyMesh").mkdir(parents=True)
    (case / "constant" / "polyMesh" / "faces").write_text("background mesh")
    pm = case / "processor0" / "constant" / "polyMesh"
    pm.mkdir(parents=True)
    (pm / "faces").write_text("snapped mesh")
    os.utime(case / "constant" / "polyMesh" / "faces", (1_000_000, 1_000_000))
    S.configure(Settings(workspace=ws))
    with pytest.raises(FoamError, match="mesh that was made in parallel"):
        S.clean_case("c")
    assert (case / "processor0").is_dir()
    assert S.clean_case("c", keep_processor=True)["case"] == "c"
    assert "processor0" in S.clean_case("c", discard_processor_data=True)["removed"]


def test_the_first_time_may_be_a_result(tmp_path):
    """With the initial fields in 0.orig/ and restored in processor*/ only, reconstructPar makes the first time of the case."""
    from openfoam_mcp import server as S

    case = tmp_path / "ws/c"
    for name in ("system/controlDict", "constant/g", "0.orig/U", "0.02/U", "0.02/uniform/time", "0.04/U", "0.04/uniform/time"):
        (case / name).parent.mkdir(parents=True, exist_ok=True)
        (case / name).write_text("startFrom latestTime;\n" if "control" in name else "x")
    S.configure(Settings(workspace=tmp_path / "ws"))
    S.create_case("copy", "c")
    assert not (tmp_path / "ws/copy/0.02").exists() and (tmp_path / "ws/copy/0.orig/U").is_file()
    (case / "system/controlDict").write_text("startFrom startTime; startTime 0.02;\n")
    assert S.clean_case("c")["removed"] == ["0.04"] and (case / "0.02/U").is_file()  # a run is meant to begin there
    (case / "system/controlDict").write_text("startFrom latestTime;\n")
    out = S.clean_case("c")
    assert out["removed"] == ["0.02"] and "0.orig" in out["note"]
    (case / "0.02").mkdir()
    (case / "0.02/U").write_text("made by mapFields")
    assert S.clean_case("c")["removed"] == []


def test_flavor_detection(tmp_path):
    foam = _fake_foam(tmp_path)
    assert foam.flavor == "org" and foam.uses_foam_run and foam.post_process_app == "foamPostProcess"
    esi = FoamEnv({"WM_PROJECT_DIR": str(tmp_path), "WM_PROJECT_VERSION": "v2406"})
    assert esi.flavor == "com" and not esi.uses_foam_run and esi.post_process_app == "postProcess"


# ---------------------------------------------------------------- server tools without OpenFOAM


@pytest.fixture
def server(tmp_path):
    from openfoam_mcp import server as S

    ws = tmp_path / "ws"
    (ws / "c" / "system").mkdir(parents=True)
    (ws / "c" / "system" / "controlDict").write_text("application icoFoam;\n")
    app = S.configure(Settings(workspace=ws))
    app._foam = _fake_foam(tmp_path / "foam")
    return S


def test_without_openfoam(server, monkeypatch):
    """Looking at, copying and cleaning cases needs no installation, and a missing one is named as the reason elsewhere."""

    def missing(**kw):
        raise FoamError("OpenFOAM not found.")

    a = server._app()
    a._foam = None
    monkeypatch.setattr(FoamEnv, "detect", missing)
    c = a.settings.workspace / "c"
    assert server.write_file("c", "system/fvSchemes", "ddtSchemes { default Euler; }")["written"] == "system/fvSchemes"
    assert server.create_case("c2", "c")["summary"]["solver"] and server.compare_cases("c2", "c")["different"] == {}
    assert server.validate_case("c")["errors"] and server.list_cases()
    with pytest.raises(FoamError, match="no OpenFOAM was found"):
        server.create_case("c3", "incompressibleFluid/pitzDaily")
    (c / "processor0" / "constant" / "polyMesh").mkdir(parents=True)
    (c / "processor0" / "constant" / "polyMesh" / "faces").write_text("")
    with pytest.raises(FoamError, match="run reconstructPar -constant first"):
        server.clean_case("c")
    assert server.clean_case("c", discard_processor_data=True)["removed"] == ["processor0"]
    assert server.foam_info()["openfoam"] == {"error": "OpenFOAM not found."}
    assert a.paraview is a.paraview  # found once, not again for each picture


@pytest.mark.parametrize("log", ["/tmp/x", "../x", "system/controlDict", "a/b", ""])
def test_log_names_are_not_paths(server, log):
    with pytest.raises(FoamError, match="plain file name"):
        server.run("c", "blockMesh", log=log)


@pytest.mark.parametrize("args", [["-case", "/tmp"], ["-dict", "/etc/passwd"], ["-dict", "../../x"], ["~/x"]])
def test_arguments_stay_inside(server, args):
    with pytest.raises(FoamError):
        server.run("c", "blockMesh", args=args)


def test_a_misspelt_method_is_not_kept(server, monkeypatch):
    """The next run, without one, would fail because of it."""
    c = server._app().settings.workspace / "c"
    (c / "constant/polyMesh").mkdir(parents=True)
    (c / "constant/polyMesh/faces").write_text("")
    result = type("Result", (), {"returncode": 1, "output": "--> FOAM FATAL ERROR: Unknown decomposer scotsh\n"})
    monkeypatch.setattr(FoamEnv, "run_app", lambda *a, **kw: result)
    with pytest.raises(FoamError, match="decomposePar failed"):
        server._ensure_decomposed(c, 2, "scotsh", "foamRun", [])
    assert not (c / "system/decomposeParDict").exists()


def test_quotes_and_methods_that_do_not_fit(server):
    assert server._unquoted(["-fields", "'(U p)'", "'", "it's", "-x"]) == ["-fields", "(U p)", "'", "it's", "-x"] and server._unquoted(None) == []
    d = {"decomposer": "scotch", "distributor": "hierarchical", "hierarchicalCoeffs": {"n": "(2 2 2)"}}
    assert server._split_mismatch(d, 2) is None and "= 8 domains" in server._split_mismatch(d, 2, "distributor")
    assert server._split_mismatch(d, 8, "distributor") is None


def test_shell_wrappers_are_blocked(tmp_path):
    foam = _fake_foam(tmp_path)
    for name in ("foamExec", "foamJob", "foamCleanPath", "foamCreateVideo"):
        (tmp_path / "platforms" / "bin" / name).write_text("#!/bin/sh\n")
        (tmp_path / "platforms" / "bin" / name).chmod(0o755)
        with pytest.raises(FoamError, match="not available through this server"):
            foam.resolve_app(name)
        assert name not in foam.apps


def test_arguments_of_helper_scripts_are_not_run(server):
    """foamNewBC pastes its argument into a sed script, others into `eval`. Programs get theirs without a shell."""
    foam = server._app().foam
    appbin = Path(foam.env["FOAM_APPBIN"])
    for name, head in (("foamNewBC", b"#!/bin/sh\n"), ("foamInfo", b"#!/bin/sh\n"), ("foamPostProcess", b"\x7fELF")):
        (appbin / name).write_bytes(head)
        (appbin / name).chmod(0o755)
    foam._apps = None
    for bad in ("a#;1e uname #", "x;id", "a|b", "`id`", "$(id)", "x>y", "a&", "a\nb", "touch x #e"):
        with pytest.raises(FoamError, match="foamNewBC is a shell script"):
            server.run("c", "foamNewBC", ["-f", "-s", bad])
    with pytest.raises(FoamError, match="arbitrary commands"):
        server.run("c", "foamInfo", ["-browser", "touch x", "kEpsilon"])
    for app, args in (
        ("foamNewBC", ["-f", "-s", "myBC"]), ("foamNewBC", ["-func", "patchAverage(patch=inlet, fields=(p U))", "$HOME/x", "a.*"]),
        ("foamPostProcess", ["-func", "mag(U)"]), ("foamPostProcess", ["-entry", "a", "-set", "{ b 1; c \"x|y\"; }"]),
    ):
        foam.check_args(foam.apps[app], args)
    # Replacements for the applications of earlier versions are scripts, too: a list of patterns such as "p|k" is no attack.
    for name, line in (("simpleFoam", 'exec env foamRun -solver incompressibleFluid "$@"'), ("postProcess", 'foamPostProcess "$@"')):
        (appbin / name).write_text(f"#!/bin/sh\n\n{line}\n")
        (appbin / name).chmod(0o755)
    foam._apps = None
    with pytest.raises(FoamError, match="use the program that it starts: foamRun -solver incompressibleFluid"):
        server.run("c", "simpleFoam", ["-x", "a|b"])
    c = server._app().settings.workspace / "c"
    assert server._command(c, "postProcess", ["-fields", '(U "p|k")'])[0] == foam.apps["foamPostProcess"]


def test_disks_that_ignore_case(server, monkeypatch):
    """On those of macOS and Windows 'C' is the case 'c': it must not be deleted as an old 'C', nor under a running job."""
    lstat = os.lstat

    def ignoring_case(path, **kw):
        try:
            return lstat(path, **kw)
        except FileNotFoundError:
            folder, name = os.path.split(path)
            same = [n for n in os.listdir(folder) if n.lower() == name.lower()]
            if not same:
                raise
            return lstat(os.path.join(folder, same[0]), **kw)

    monkeypatch.setattr(os, "lstat", ignoring_case)
    a = server._app()
    ws = a.settings.workspace.resolve()
    (ws / "Motor" / "Bike" / "system").mkdir(parents=True)
    assert resolve_case(a.settings, "motor/BIKE") == ws / "Motor" / "Bike"
    assert resolve_case(a.settings, str(ws / "motor" / "New"), must_exist=False) == ws / "Motor" / "New"
    with pytest.raises(FoamError, match="same directory"):
        server.create_case("C", "c", overwrite=True)
    (ws / "c" / "Allrun").write_text("sleep 30\n")
    job = server.run("C", "Allrun", wait_seconds=0)
    try:
        assert job["case"] == "c"
        with pytest.raises(FoamError, match="running jobs"):
            server.delete_case("C", confirm=True)
        with pytest.raises(FoamError, match="running jobs"):
            server.clean_case("C")
    finally:
        server.stop_job(job["job_id"], mode="kill")
    assert (ws / "c" / "Allrun").is_file()


def test_state_directory_is_off_limits(server):
    for path in (".openfoam-mcp/jobs/x.json",):
        with pytest.raises(FoamError):
            server.write_file(".openfoam-mcp", "jobs/x.json", "{}")
        with pytest.raises(FoamError):
            server.write_file("c", f"../{path}", "{}")


@pytest.mark.parametrize("name", ["a b", "a;b", "$x", 'q"', "ü{}"])
def test_case_names_openfoam_cannot_handle(server, name):
    with pytest.raises(FoamError):
        server.create_case(name, "c")


def test_overwriting_never_deletes_other_cases(server):
    ws = server._app().settings.workspace
    (ws / "group" / "inner" / "system").mkdir(parents=True)
    (ws / "group" / "inner" / "system" / "controlDict").write_text("")
    with pytest.raises(FoamError):
        server.create_case("group", "c", overwrite=True)
    with pytest.raises(FoamError, match="same directory or inside"):
        server.create_case("c", "c", overwrite=True)
    assert (ws / "group" / "inner" / "system").is_dir() and (ws / "c" / "system").is_dir()


def test_links_are_not_followed_when_deleting(server, tmp_path):
    ws = server._app().settings.workspace
    outside = tmp_path / "data"
    outside.mkdir()
    (outside / "keep").write_text("x")
    (ws / "c" / "postProcessing").symlink_to(outside)
    server.clean_case("c")
    assert (outside / "keep").is_file() and not (ws / "c" / "postProcessing").is_symlink()
    (outside / "polyMesh").mkdir()
    (ws / "c" / "constant").symlink_to(outside)
    (ws / "c" / "system" / "blockMeshDict").write_text("")
    (ws / "c" / "1").mkdir()
    (ws / "c" / "2").mkdir()
    with pytest.raises(FoamError, match="'constant' is outside the case directory .a link leads there"):
        server.clean_case("c", keep_mesh=False)
    assert (outside / "polyMesh").is_dir() and (ws / "c" / "2").is_dir()  # nothing was deleted
    assert server.clean_case("c")["removed"] == ["2"]


def test_links_to_outside_files_are_not_read(server, tmp_path):
    """A case from someone else may hold links to any file of this machine."""
    ws = server._app().settings.workspace
    secret = tmp_path / "secret"
    secret.write_text("password hunter2;\n")
    (ws / "shared").write_text("speed 5;\n")
    for d in ("constant", "0"):
        (ws / "c" / d).mkdir()
    for name in ("log.x", "constant/creds", "0/U", "system/functions", "system/fvSolution"):
        (ws / "c" / name).symlink_to(secret)
    (ws / "c" / "constant" / "inlet").symlink_to(ws / "shared")
    (ws / "common" / "deep").mkdir(parents=True)
    (ws / "common" / "speed").symlink_to(ws / "shared")
    (ws / "common" / "deep" / "creds").symlink_to(secret)
    (ws / "c" / "constant" / "common").symlink_to(ws / "common")
    with pytest.raises(FoamError, match="outside the allowed roots"):
        server.read_log("c")
    summary = server.case_summary("c")
    assert "hunter2" not in str(summary) and "outside the allowed roots" in summary["constant"]["creds"]
    assert summary["constant"]["inlet"] == {"speed": "5"}
    server.create_case("other", "c")  # with copies of what is shared between cases, but not of the rest
    copy = ws / "other" / "constant" / "common"
    assert not copy.is_symlink() and (copy / "speed").read_text() == "speed 5;\n" and (copy / "deep" / "creds").is_symlink()
    (ws / "other" / "constant" / "creds").unlink()
    (ws / "other" / "constant" / "creds").write_text("password x;\n")
    assert "hunter2" not in str(server.compare_cases("c", "other"))
    (ws / "c" / "log.y").write_text("fine\n")
    assert "fine" in server.read_log("c")


@pytest.mark.parametrize("link", ["system/fvSolution", "constant/transportProperties", "constant/pipe/g", "0/U", "0/pipe/T"])
def test_validate_case_does_not_quote_outside_files(server, tmp_path, link):
    c = server._app().settings.workspace / "c"
    secret = tmp_path / "netrc"
    secret.write_text("machine example.org login me password hunter2")
    (c / "constant").mkdir()
    (c / "constant" / "regionProperties").write_text("regions ( fluid (pipe) );\n")
    (c / link).parent.mkdir(parents=True, exist_ok=True)
    (c / link).symlink_to(secret)
    rep = server.validate_case("c")
    assert rep["verdict"] == "not checked" and "--root" in rep["note"] and "hunter2" not in str(rep)
    assert rep["skipped"] == [f"{link}: link that leads outside the allowed roots, not read"]
    (c / link).unlink()
    (c / "constant" / "wing.stl").symlink_to(secret)  # of no interest here
    assert "deltaT is missing" in str(server.validate_case("c")["errors"])


def test_solver_progress_does_not_read_outside_logs(server, tmp_path):
    c = server._app().settings.workspace / "c"
    log = "Exec   : icoFoam\nTime = 1\nsmoothSolver:  Solving for Ux, Initial residual = 0.5, Final residual = 0.1, No Iterations 2\n"
    (tmp_path / "log").write_text(log)
    (c / "log.icoFoam").symlink_to(tmp_path / "log")
    with pytest.raises(FoamError, match="No solver log found.*log.icoFoam .link that leads outside"):
        server.solver_progress("c")
    (c / "log.old").write_text(log)
    assert server.solver_progress("c")["log"] == "log.old"


def test_other_tools_do_not_show_outside_files_either(server, tmp_path):
    ws, out = server._app().settings.workspace, tmp_path / "out"
    out.mkdir()
    (out / "secret").write_text("PASSWORD hunter2\n")
    (out / "table.dat").write_text("# Time hunter2\n1 77\n2 78\n")
    (out / "U").write_text("internalField uniform 77;\nboundaryField { }\n")
    (ws / "c" / "Allrun").symlink_to(out / "secret")
    (ws / "c" / "linked").symlink_to(out)
    (ws / "c" / "0").mkdir()
    (ws / "c" / "0" / "U").symlink_to(out / "U")
    for t in ("0", "1"):
        (ws / "c" / "postProcessing" / "fo" / t).mkdir(parents=True)
    (ws / "c" / "postProcessing" / "fo" / "0" / "table.dat").write_text("# Time a\n1 5\n")
    (ws / "c" / "postProcessing" / "fo" / "1" / "table.dat").symlink_to(out / "table.dat")
    assert "allrun" not in server.create_case("copy", "c")
    files = server.list_files("c", depth=3)
    assert any(x.startswith("linked  (link") for x in files) and not any("secret" in x for x in files)
    assert "hunter2" not in str(server.list_postprocessing("c"))
    with pytest.raises(FoamError, match="a link leads there"):
        server.read_postprocessing("c", "postProcessing/fo/<time>/table.dat")
    assert server.field_stats("c", "U", "0")["internal"]  # numbers only: results may be linked to another disk
    (ws / "c" / "0" / "p").symlink_to(out / "secret")
    assert "hunter2" not in str(server.field_stats("c", "p", "0"))


def test_every_error_says_what_is_wrong(server, monkeypatch):
    import anyio

    ws = server._app().settings.workspace
    (ws / "c" / "0").mkdir()
    (ws / "c" / "0" / "U").write_text("x")

    async def check():
        with pytest.raises(Exception, match="(Not a directory|File exists).*0/U"):
            await server.mcp.call_tool("write_file", {"case": "c", "path": "0/U/inlet", "content": "x"})
        with pytest.raises(Exception, match="null (byte|character)"):
            await server.mcp.call_tool("read_file", {"case": "c", "path": "a\0b"})
        monkeypatch.setattr(server.fields, "time_dirs", lambda d: 1 / 0)
        with pytest.raises(Exception, match="list_files failed unexpectedly .ZeroDivisionError"):
            await server.mcp.call_tool("list_files", {"case": "c"})

    anyio.run(check)


def test_a_misspelt_tutorial(server):
    with pytest.raises(FoamError, match="no tutorial and no case 'cavityy'"):
        server.create_case("d", "cavityy")


@pytest.mark.parametrize("entry", ["a b", "", " ", "/", "solvers/p x/tolerance", "a\tb"])
def test_names_of_entries_have_no_blanks(server, entry):
    with pytest.raises(FoamError, match="not the name of an entry"):
        server._checked_entry(entry)
    assert [server._checked_entry(x) for x in (" endTime ", '"(U | k)"/a', "functions/#includeFunc yPlus", "divSchemes/div(phi,U)")] == [
        "endTime", '"(U | k)"/a', "functions/#includeFunc yPlus", "divSchemes/div(phi,U)"]


def test_import_does_not_follow_links_out(server, tmp_path):
    ws = server._app().settings.workspace
    outside = tmp_path / "outside"
    outside.write_text("original")
    (ws / "geo" / "sub").mkdir(parents=True)
    (ws / "geo" / "sub" / "car.stl").write_text("solid car\n")
    server.import_file("c", str(ws / "geo"), "constant/a/")
    assert (ws / "c" / "constant" / "a" / "geo" / "sub" / "car.stl").is_file()
    # the source holds a link to an outside file
    (ws / "geo" / "link.stl").symlink_to(outside)
    with pytest.raises(FoamError, match="Nothing was copied"):
        server.import_file("c", str(ws / "geo"), "constant/b/")
    assert not (ws / "c" / "constant" / "b" / "geo").exists()
    (ws / "geo" / "link.stl").unlink()
    # the destination is one, for a file and somewhere in a directory
    (ws / "c" / "constant" / "car.stl").symlink_to(outside)
    (ws / "c" / "constant" / "a" / "geo" / "sub" / "car.stl").unlink()
    (ws / "c" / "constant" / "a" / "geo" / "sub" / "car.stl").symlink_to(outside)
    for source, dest in (("geo/sub/car.stl", "constant/"), ("geo", "constant/a/")):
        with pytest.raises(FoamError, match="a link leads there"):
            server.import_file("c", str(ws / source), dest)
    assert outside.read_text() == "original"


def test_fields_must_be_there_before_a_solver_starts(server):
    ws = server._app().settings.workspace
    (ws / "c" / "0.orig").mkdir()
    with pytest.raises(FoamError, match="restore0Dir"):
        server.run("c", "foamRun")


def test_restore_initial_fields(server):
    ws = server._app().settings.workspace
    (ws / "c" / "0.orig").mkdir()
    (ws / "c" / "0.orig" / "U").write_text("new")
    (ws / "c" / "0").mkdir()
    (ws / "c" / "0" / "old").write_text("")
    (ws / "c" / "processor0" / "0").mkdir(parents=True)
    assert server.run("c", "restore0Dir")["state"] == "succeeded"
    assert [p.name for p in (ws / "c" / "0").iterdir()] == ["U"] and not list((ws / "c" / "processor0" / "0").iterdir())
    assert server.run("c", "restore0Dir", ["-processor"])["state"] == "succeeded"
    assert (ws / "c" / "processor0" / "0" / "U").read_text() == "new"
    assert server.run("c", "restore0Dir", ["-help"])["state"] == "failed"
    (ws / "far" / "0").mkdir(parents=True)
    (ws / "c" / "processor1").symlink_to(ws / "far")
    (ws / "c" / "processor0" / "0" / "U").write_text("mine")
    for option in ("-processor", "-all"):  # all or nothing
        assert server.run("c", "restore0Dir", [option])["state"] == "failed" and "processor1 is a link" in server.read_log("c")
        assert (ws / "c" / "processor0" / "0" / "U").read_text() == "mine" and not list((ws / "far" / "0").iterdir())


def test_unknown_arguments_are_refused():
    """The SDK would drop them: `set_dict(entries=...)` then reports success having changed nothing."""
    import anyio

    from openfoam_mcp import server as S

    async def check():
        tools = await S.mcp.list_tools()
        schemas = [s for t in tools for s in (t.input_schema, *t.input_schema.get("$defs", {}).values())]
        assert len(tools) == 32 < len(schemas) and all(s.get("additionalProperties") is False for s in schemas)
        with pytest.raises(Exception, match="entries"):
            await S.mcp.call_tool("set_dict", {"case": "c", "file": "system/controlDict", "entries": {"endTime": "9"}})
        with pytest.raises(Exception, match="nproc"):
            await S.mcp.call_tool("run_sequence", {"case": "c", "steps": [{"app": "foamRun", "nproc": 2}]})

    anyio.run(check)


def test_inherited_api_number_does_not_change_the_flavour(tmp_path):
    for version, flavour in (("14", "org"), ("dev", "org"), ("v2512", "com"), ("com", "com")):
        assert FoamEnv({"WM_PROJECT_DIR": str(tmp_path), "WM_PROJECT_VERSION": version, "FOAM_API": "2512"}).flavor == flavour


def test_processor_boundaries_of_copied_fields(tmp_path):
    from openfoam_mcp import parallel

    (tmp_path / "system").mkdir()
    proc = tmp_path / "processor0"
    (proc / "constant" / "polyMesh").mkdir(parents=True)
    (proc / "constant" / "polyMesh" / "boundary").write_text(
        "2\n(\n    walls { type wall; nFaces 1; startFace 0; }\n    procBoundary0to1 { type processor; nFaces 1; startFace 1; }\n)\n"
    )
    (proc / "0").mkdir()
    (proc / "0" / "p").write_text("internalField uniform 0;\nboundaryField\n{\n    walls { type zeroGradient; }\n}\n")
    (proc / "0" / "T").write_text('internalField uniform 0;\nboundaryField\n{\n    "proc.*" { type processor; }\n}\n')
    assert "to p in" in parallel.couple(tmp_path, [proc], False)
    assert '#includeEtc "caseDicts/setConstraintTypes"' in (proc / "0" / "p").read_text()
    assert parallel.couple(tmp_path, [proc], False) is None
    (proc / "0" / "k").write_text("internalField nonuniform List<scalar> 2(1 2);\nboundaryField\n{\n    walls { type zeroGradient; }\n}\n")
    with pytest.raises(FoamError, match="undivided case"):
        parallel.couple(tmp_path, [proc], False)


def test_control_dict_orig_is_read_like_openfoam_does(server):
    foam = server._app().foam
    c = server._app().settings.workspace / "c"
    control = c / "system" / "controlDict"
    control.write_text("solver fluid; endTime 50;\n")
    control.rename(control.with_name("controlDict.orig"))
    shutil.copytree(c, foam.tutorials / "fluid" / "cylinders")
    assert server.list_tutorials()["results"][0]["solver"] == "fluid"
    assert [(x["case"], x["solver"]) for x in server.list_cases()] == [("c", "fluid")]
    assert server.case_summary("c")["controlDict"]["endTime"] == "50" and server._end_time(c) == 50
    assert "system/controlDict is missing." not in server.validate_case("c")["errors"]
    control.write_text("solver solid;\n")  # the real one counts
    assert server.list_cases()[0]["solver"] == "solid"
    control.unlink()
    shutil.copytree(c, c / "study" / "one")
    with pytest.raises(FoamError, match="contains other cases .study/one"):
        server.delete_case("c", confirm=True)
    foam.flavor = "com"  # openfoam.com does not read it
    assert server.list_cases() == [] and "system/controlDict is missing." in server.validate_case("c")["errors"]


def test_functions_that_openfoam_ignores(server):
    """openfoam.org 14 reads system/functions, and then nothing from the `functions` in controlDict."""
    _, c = _fake(server, foamDictionary='echo "functions { a 1; }"')
    (c / "system" / "controlDict").write_text("functions { a 1; }\n")

    def ignored():
        edit = server.set_dict("c", "system/controlDict", {"functions/a": "1"}).get("warning", "")
        return [("system/functions" in text) for text in (edit, str(server.validate_case("c")["warnings"]))]

    assert ignored() == [False, False]
    (c / "system" / "functions").write_text("b 1;\n")
    assert ignored() == [True, True]
    assert "warning" not in server.set_dict("c", "system/controlDict", {"endTime": "1"})
    server._app().foam.flavor = "com"
    assert ignored() == [False, False]


@pytest.mark.parametrize("entry,end", [("endTime 10;", 10), ("", None), ("endTime nan;", None), ("endTime $last;", None), ("endTime 10; stopAt nextWrite;", None)])
def test_a_run_without_an_end_time_has_no_time_left(server, entry, end):
    c = server._app().settings.workspace / "c"
    (c / "system" / "controlDict").write_text(f"solver fluid; {entry}\n")
    assert server._end_time(c) == end


def test_validation_warns_of_a_parallel_run_only_if_it_would_be_refused(server):
    c = server._app().settings.workspace / "c"
    (c / "system" / "controlDict").write_text("solver incompressibleFluid; startFrom startTime; startTime 0; endTime 10; deltaT 1; writeInterval 5; writeControl timeStep;")
    now = time.time() - 1000

    def put(path, at, text="x"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (now + at, now + at))

    for root, at in ((c, 0), *((c / f"processor{i}", 10) for i in range(2))):
        for name in ("points", "faces", "owner"):
            put(root / "constant" / "polyMesh" / name, at)
        put(root / "constant" / "polyMesh" / "boundary", at, "0\n(\n)\n")
        put(root / "0" / "U", at + (0.2 if at else 0), "internalField uniform (1 0 0);\nboundaryField { }\n")
        if at:
            put(root / "constant" / "polyMesh" / "cellProcAddressing", at + 0.1)
            put(root / "10" / "U", 100)

    def refused():
        return [w for w in server.validate_case("c")["warnings"] if "np=2" in w or "decomposed" in w]

    assert refused() == []
    put(c / "0" / "U", 200, "internalField uniform (2 0 0);\nboundaryField { }\n")
    assert refused() == []  # the next run sees to it
    put(c / "constant" / "polyMesh" / "faces", 300)
    (why,) = refused()
    assert why.startswith("run(np=2) would be refused. The mesh of the case, or its patches, zones or sets, was made again") and "reconstructPar" in why


def test_a_script_that_goes_on_after_its_solver_was_killed(server):
    c = server._app().settings.workspace / "c"
    (c / "system" / "controlDict").write_text("solver incompressibleFluid; endTime 1000;\n")
    step = "Time = ${t}s\\n\\nPCG:  Solving for p, Initial residual = 0.1, Final residual = 1e-07, No Iterations 5\\nExecutionTime = $t s  ClockTime = $t s\\n"
    exe = Path(server._app().foam.apps["foamRun"])
    exe.write_text(f'#!/bin/sh\nprintf "Exec   : foamRun\\nPID    : $$\\n"\nfor t in $(seq 1 5); do printf "{step}"; done\n[ "$1" = die ] && kill -9 $$\necho End\n')
    script = '#!/bin/sh\n"{}" {} > log.foamRun 2>&1\nprintf "Exec   : checkMesh\\nMesh OK.\\nEnd\\n" > log.checkMesh\n'
    (c / "Allrun").write_text(script.format(exe, "die"))
    rep = server.run("c", "Allrun")
    assert rep["returncode"] == 0 and rep["state"] == "completed_with_errors" and "cut short" in rep["warning"], rep
    assert [(s["log"], s["state"]) for s in rep["steps"]] == [("log.foamRun", "stopped"), ("log.checkMesh", "done")] and "Killed" in rep["steps"][0]["error"]
    assert rep["progress"]["state"] == "stopped" and server.solver_progress("c")["state"] == "stopped"
    (c / "Allrun").write_text(script.format(exe, "die").replace("2>&1", "2>&1 || exit 7"))
    rep = server.run("c", "Allrun")
    assert rep["returncode"] == 7 and rep["state"] == "failed" and rep["warning"] == "A step was cut short; see `steps`.", rep  # it did not go on
    (c / "Allrun").write_text(script.format(exe, "live"))
    rep = server.run("c", "Allrun")
    assert rep["state"] == "succeeded" and {s["state"] for s in rep["steps"]} == {"done"} and "warning" not in rep, rep


def test_a_solver_that_vanished_without_a_word_from_the_shell(server):
    """While the script goes on, only the PID in the log tells, and only if it is one of this machine."""
    ws = server._app().settings.workspace
    step = "Time = ${t}s\\n\\nPCG:  Solving for p, Initial residual = 0.1, Final residual = 1e-07, No Iterations 5\\nExecutionTime = $t s  ClockTime = $t s\\n"
    exe = Path(server._app().foam.apps["foamRun"])
    head = 'printf "Exec   : foamRun\\nHost   : %s\\nPID    : $$\\n" "$1"'
    exe.write_text(f'#!/bin/sh\n{head}\nfor t in $(seq 1 20); do printf "{step}"; done\n$2\nkill -9 $$\n')
    here, jobs = server.socket.gethostname(), {}
    for name, script in (("gone", f"{exe} {here} | tee log.foamRun"), ("alive", f"{exe} {here} 'sleep 60' > log.foamRun"), ("away", f"{exe} elsewhere | tee log.foamRun")):
        (ws / name / "system").mkdir(parents=True)
        (ws / name / "system" / "controlDict").write_text("solver incompressibleFluid; endTime 1000;\n")
        (ws / name / "Allrun").write_text(f"#!/bin/sh\n{script}\nsleep 60\n")
        jobs[name] = server.run(name, "Allrun", wait_seconds=0)["job_id"]
    want = {"gone": "stopped", "alive": "in_progress", "away": "in_progress"}
    end = time.monotonic() + 30  # it takes 2 s without a word in the log, and more if the clock is set back or the machine is busy
    while {n: server.job_status(j).get("progress", {}).get("state") for n, j in jobs.items()} != want and time.monotonic() < end:
        time.sleep(0.2)
    for name, job in jobs.items():
        rep, alone, runs = server.job_status(job), server.solver_progress(name), name != "gone"
        assert rep["state"] == "running" and rep["progress"]["state"] == alone["state"] == ("in_progress" if runs else "stopped"), rep
        assert alone["running"] == runs and ("eta_s" in alone) == runs and [s["state"] for s in rep["steps"]] == ["running" if runs else "stopped"]
        rep = server.stop_job(job, "kill" if runs else "write")  # nothing is left to be stopped in good order
        assert rep["job"]["stop_requested"] == "kill" and runs != ("No solver is running" in rep.get("note", ""))


@pytest.mark.parametrize("how", ["job", "script", "sequence"])
def test_reports_on_a_killed_solver_agree(server, how):
    """It stops without a word in its log, which looks like that of a run that goes on."""
    c = server._app().settings.workspace / "c"
    (c / "system" / "controlDict").write_text("solver incompressibleFluid; endTime 1000; adjustTimeStep yes; maxCo 40;\n")
    step = "Courant Number mean: 1 max: $co\\nTime = ${t}s\\n\\nPCG:  Solving for p, Initial residual = 0.1, Final residual = 1e-07, No Iterations 5\\nExecutionTime = $t s  ClockTime = $t s\\n"
    exe = Path(server._app().foam.apps["foamRun"])
    exe.write_text(f'#!/bin/sh\nco=1\nfor t in $(seq 1 25); do printf "{step}"; [ $co -lt 40 ] && co=$((co * 2)); done\nkill -9 $$\n')
    if how == "script":
        (c / "Allrun").write_text(f'#!/bin/sh\necho "Running foamRun"\n"{exe}" > log.foamRun 2>&1\nexit 1\n')
    rep = server.run_sequence("c", [{"app": "foamRun"}]) if how == "sequence" else server.run("c", "Allrun" if how == "script" else "foamRun")
    alone = server.solver_progress("c")
    assert rep["state"] == "failed" and rep["progress"]["steps"] == 25, rep
    for progress in (rep["progress"], alone):
        assert progress["state"] == "stopped" and "eta_s" not in progress and "seconds_per_step" in progress


# ---------------------------------------------------------------- foamDictionary


def _fake(server, version="14", **programs):
    """Give the fake installation more programs and another version."""
    a = server._app()
    foam = a._foam = FoamEnv({**a.foam.env, "WM_PROJECT_VERSION": version})
    for name, text in programs.items():
        exe = Path(foam.env["FOAM_APPBIN"]) / name
        exe.write_text(f"#!/bin/sh\n{text}\n")
        exe.chmod(0o755)
    return foam, a.settings.workspace / "c"


def test_a_damaged_mesh_keeps_that_in_the_processor_directories(server):
    """As after a reconstructParMesh that was stopped. Everything seemed to be in the case, and the only good mesh was deleted."""
    c = server._app().settings.workspace / "c"
    owner = c / "constant/polyMesh/owner"
    owner.parent.mkdir(parents=True, exist_ok=True)
    owner.write_text("FoamFile { object owner; }\n4\n(\n0\n1\n")
    (c / "processor0/constant/polyMesh").mkdir(parents=True)
    with pytest.raises(FoamError, match="Nothing was deleted: constant/polyMesh/owner is incomplete.*processor\\*/ may hold the only good mesh"):
        server.clean_case("c", processor_only=True)
    assert (c / "processor0").is_dir()
    assert server.clean_case("c", processor_only=True, discard_processor_data=True)["removed"] == ["processor0"]


def test_fields_in_the_order_of_an_earlier_mesh_are_announced(server):
    """Everywhere where somebody may start from them, and before the log goes that tells it."""
    _, c = _fake(server, "v2512", icoFoam="echo End")
    now = time.time()
    files = {
        "0/T": (100, "FoamFile { class volScalarField; }\ninternalField nonuniform List<scalar> 2(1 2);\nboundaryField { walls { type zeroGradient; } }\n"),
        "constant/polyMesh/faces": (50, "x"), "constant/polyMesh/points": (50, "x"),
        "constant/polyMesh/boundary": (50, "FoamFile { class polyBoundaryMesh; }\n1\n(\nwalls { type wall; nFaces 1; startFace 0; }\n)\n"),
        "log.reconstructParMesh": (49, "OPENFOAM=2512\nExec   : reconstructParMesh -constant\nEnd\n"),
    }

    def make():
        for name, (ago, text) in files.items():
            (c / name).parent.mkdir(parents=True, exist_ok=True)
            (c / name).write_text(text)
            os.utime(c / name, (now - ago, now - ago))

    make()
    (c / "system/blockMeshDict").touch()
    assert "note" not in server.clean_case("c", keep_mesh=False)  # blockMesh will put the cells in the order from before
    make()
    told = "0/T: written before reconstructParMesh"
    r = server.validate_case("c")
    assert any(w.startswith(told) for w in r["warnings"]) and r["verdict"] != "ready"
    assert told in str(server.run("c", "icoFoam", wait_seconds=20)["notes"])
    assert told in server.create_case("c2", "c")["warning"] and "warning" not in server.create_case("c3", "c", include_results=True)
    assert any(w.startswith(told) for w in server.validate_case("c3")["warnings"])
    assert told in server.clean_case("c")["note"] and not (c / "log.reconstructParMesh").exists()
    assert "written before" not in str(server.validate_case("c")["warnings"])


def test_dots_instead_of_slashes(server):
    """Such an entry was added at the end of the file under its whole name, where nobody reads it, and reported as set."""
    _, c = _fake(server, "14", foamDictionary='echo "x 1;" >> $1; echo "$*"')
    text = "SIMPLE { consistent yes; }\nsolvers { alpha.water { tolerance 1; } }\nrho.air 1;\nboundaryField { inlet { type a; } }\n"
    (c / "system/t").write_text(text)
    for entry, path in (
        ("SIMPLE.consistent", "SIMPLE/consistent"), ("SIMPLE.new", "SIMPLE/new"), ("solvers.alpha.water.tolerance", "solvers/alpha.water/tolerance"),
        ("solvers/alpha.water.tolerance", "solvers/alpha.water/tolerance"), ("boundaryField.inlet/type", "boundaryField/inlet/type"),
    ):
        with pytest.raises(FoamError, match=f"Nothing was changed: there is no entry '{entry}'. Entry paths have slashes: '{path}'"):
            server.set_dict("c", "system/t", {entry: "1"})
        with pytest.raises(FoamError, match=f"slashes: '{path}'"):
            server.set_dict("c", "system/t", remove=[entry])
        assert (c / "system/t").read_text() == text
    for entry in ("rho.air", "rho.water", "solvers/alpha.water", "solvers/alpha.air", '"SIMPLE.*"', "boundaryField/inlet.*", "div(phi,alpha.water)"):
        assert server._dots_hint(c / "system/t", entry) == ""


def test_what_is_not_there_is_called_by_its_name(server, monkeypatch):
    foam, c = _fake(server, blockMesh="", snappyHexMesh="", foamToC="echo")
    for t in ("0", "0.5"):
        (c / t).mkdir()
        (c / t / "U").write_text("FoamFile { class volVectorField; }\ninternalField uniform (0 0 0);\nboundaryField { }\n")
    with pytest.raises(FoamError, match="system is a directory: list_files shows"):
        server.read_file("c", "system")
    with pytest.raises(FoamError, match="There is no region 'solid'. This case has none"):
        server.field_stats("c", "U", region="solid")
    (c / "constant/air/polyMesh").mkdir(parents=True)
    (c / "constant/air/polyMesh/boundary").write_text("0()")
    (c / "constant/air/polyMesh/faces").write_text("")
    with pytest.raises(FoamError, match="There is no region 'solid'. Regions: air"):
        server.field_stats("c", "U", region="solid")
    with pytest.raises(FoamError, match="Field 'U' not found at time 0.5"):
        server.field_stats("c", "U", region="air")
    with pytest.raises(FoamError, match=r"No time '7'. Available: \['0', '0.5'\]"):
        server.post_process("c", "yPlus", time="7")
    with pytest.raises(FoamError, match="Similar: blockMesh"):
        server.run("c", "blokMesh")
    with pytest.raises(FoamError, match=r"foam_reference\('apps'\) lists"):
        server.run("c", "xyzzy")
    with pytest.raises(FoamError, match="Unknown topic 'turbulence'. Topics: apps, .*turbulenceModels"):
        server.foam_reference("turbulence")
    assert "Allrun" not in server.case_summary("c")["mesh"].get("note", "")


def test_methods_that_need_the_number_of_parts(server):
    """decomposePar said that `n` is undefined, in a file without a name, and that file was gone again."""
    _, c = _fake(server, foamDictionary="")
    write = c / "system/decomposeParDict"
    with pytest.raises(FoamError, match=r"Write e.g. `FoamFile .*numberOfSubdomains 4; decomposer simple; simpleCoeffs \{ n \(4 1 1\); \}` to system/decomposeParDict"):
        server._set_subdomains(c, 4, "simple")
    assert not write.exists()
    write.write_text("numberOfSubdomains 4; decomposer hierarchical; hierarchicalCoeffs { n (2 2 1); }")
    assert server._set_subdomains(c, 4, "hierarchical").startswith("hierarchical")
    for np, method, more in ((2, "hierarchical", "order xyz; "), (4, "simple", "")):
        with pytest.raises(FoamError, match=rf"Set e.g. `{method}Coeffs \{{ n \({np} 1 1\); {more}\}}` in system/decomposeParDict"):
            server._set_subdomains(c, np, method)
    write.write_text("numberOfSubdomains 4; method scotch; simple { n (1 4 1); } hierarchical { n (1 4 1); order xyz; } simpleCoeffs { n (2 1 1); }")
    for method, more in (("simple", ""), ("hierarchical", "order xyz; ")):  # openfoam.org reads these, whatever there is in simpleCoeffs
        with pytest.raises(FoamError, match=rf"Set e.g. `{method} \{{ n \(2 1 1\); {more}\}}` in system/decomposeParDict"):
            server._set_subdomains(c, 2, method)
    write.write_text('#include "parts"\nnumberOfSubdomains 4; decomposer simple;')
    assert server._set_subdomains(c, 4, "simple").startswith("simple")  # they may be there
    write.write_text("nx 4; numberOfSubdomains 4; decomposer simple; simpleCoeffs { n ($nx 1 1); }")
    assert server._set_subdomains(c, 4, "simple").startswith("simple")


def test_where_the_number_of_parts_is_read(server, monkeypatch):
    d = {"decomposer": "simple", "n": "(4 1 1)", "simple": {"n": "(3 1 1)"}, "coeffs": {"n": "(5 1 1)"}, "simpleCoeffs": {"n": "(2 1 1)"}}

    def read(*without):
        return server._parts({k: v for k, v in d.items() if k not in without})

    assert (read(), read("simple"), read("simple", "simpleCoeffs")) == (3, 2, 4)
    monkeypatch.setattr(server, "_is_com", lambda: True)
    assert (read(), read("simpleCoeffs"), read("simpleCoeffs", "coeffs"), read("simpleCoeffs", "coeffs", "n")) == (2, 5, 4, None)


def test_videos_are_results(server):
    c = server._app().settings.workspace / "c"
    (c / "U.mp4").write_text("")
    (c / "constant/geometry").mkdir(parents=True)
    (c / "constant/geometry/logo.gif").write_text("")
    server.create_case("c2", "c")
    server.create_case("c3", "c", include_results=True)
    assert not (c.parent / "c2/U.mp4").exists() and (c.parent / "c3/U.mp4").exists() and (c.parent / "c2/constant/geometry/logo.gif").exists()


def test_long_lists_of_output(server):
    """Pictures of a hundred times hid the tables that come after them in the alphabet."""
    root = server._app().settings.workspace / "c/postProcessing"
    for k in range(120):
        (root / "surfaces").mkdir(parents=True, exist_ok=True)
        (root / "surfaces" / f"cut_{k}.vtk").write_text("")
    (root / "yPlus/0").mkdir(parents=True)
    (root / "yPlus/0/yPlus.dat").write_text("# Time\tmin\tmax\n1\t2\t3\n")
    out = server.list_postprocessing("c")
    assert len(out) == 101 and out[0]["columns"] and out[-1] == {"note": "21 more are not listed: 21 in postProcessing/surfaces/"}
    (root / "forces.dat").write_text("# Time\t" + "\t".join("abcdefgh") + "\n" + "\n".join("\t".join(str(k + j) for j in range(9)) for k in range(3)) + "\n")
    rep, _ = server.read_postprocessing("c", "postProcessing/forces.dat", plot=True)
    assert rep["plotted"] == "only a, b, c, d, e, f; choose others with `columns`"
    assert "plotted" not in server.read_postprocessing("c", "postProcessing/forces.dat", plot=True, columns=["a", "h"])[0]


def test_a_mesh_made_again_after_the_fields(server):
    c = server._app().settings.workspace / "c"
    (c / "system/controlDict").write_text("application icoFoam; startFrom latestTime; endTime 9; deltaT 1; writeInterval 1; writeControl timeStep;")
    files = {
        "0/U": "FoamFile { class volVectorField; }\ninternalField uniform (0 0 0);\nboundaryField { }\n",
        "3/U": "FoamFile { class volVectorField; }\ninternalField nonuniform List<vector> 2((0 0 0) (1 0 0));\nboundaryField { }\n",
        "constant/polyMesh/owner": 'FoamFile { class labelList; note "nPoints: 9  nCells: 2  nFaces: 9  nInternalFaces: 4"; }\n',
        "constant/polyMesh/boundary": "0\n(\n)\n", "constant/polyMesh/faces": "", "constant/polyMesh/points": "",
    }
    for name, text in files.items():
        (c / name).parent.mkdir(parents=True, exist_ok=True)
        (c / name).write_text(text)

    def told():
        return [x for x in server.validate_case("c")["errors"] if "made again after them" in x]

    assert not told()
    (c / "constant/polyMesh/owner").write_text(files["constant/polyMesh/owner"].replace("nCells: 2", "nCells: 16"))
    assert told() and server.validate_case("c")["verdict"] == "problems found" and told()[0].startswith("3/: U has values for 2 cells, but the mesh has 16")
    with pytest.raises(FoamError, match="U at time 3 of c cannot be shown: it has values for 2 cells, but the mesh has 16"):
        server._picture_source(c, "latest", name="U")
    assert server._picture_source(c, "0", name="U") and server._picture_source(c, "latest")
    (c / "3/U").rename(c / "3/vorticity")
    assert not told() and "3/: vorticity has values" in str(server.validate_case("c")["warnings"])


def test_messages_that_are_no_trouble(server):
    """openfoam.com says at the start which models a case does not use."""
    _, c = _fake(server, "14", foamPostProcess='echo "Radiation model not active: radiationProperties not found"; echo "Time = 1s"; mkdir -p postProcessing/f/1; echo "# Time a" > postProcessing/f/1/f.dat; echo End')
    (c / "1").mkdir()
    (c / "1/U").write_text("")
    r = server.post_process("c", "wallHeatFlux", wait_seconds=20)
    assert r["state"] == "succeeded" and "warning" not in r, r
    _fake(server, "14", foamPostProcess='echo "Field nope not found"; echo End')
    assert "Field nope not found" in server.post_process("c", "mag(nope)", wait_seconds=20)["warning"]


def test_entry_paths(server):
    """openfoam.com's foamDictionary takes the dot of `rho.air` for a separator unless there is a slash; that of openfoam.org wants none."""
    foam, _ = _fake(server)
    names = ("rho.air", '"a.*"', 'x/"(U|k)"/y')
    assert [foam._entry_path(e, writes=False) for e in names] == ["rho.air", "a.*", "x/(U|k)/y"]
    foam, _ = _fake(server, "v2512")
    assert [foam._entry_path(e, writes=False) for e in names] == ["/rho.air", "/a.*", "/x/(U|k)/y"]
    assert [foam._entry_path(e, writes=True) for e in names[:2]] == ["/rho.air", '/"a.*"']


@pytest.mark.parametrize(
    "text,values,problem",
    [
        ("n 5; a $n; n 10; b $n; z 1;", {"z": "2"}, "defines 'n' more than once"),
        ("#if 1\nz 1;\n#endif\n", {"z": "2"}, "has #if blocks"),
        ("z 1;\n#codeDict { a 1; }\n", {"z": "2"}, "#codeDict"),
        ("z 1;", {"z": "{ #if 1\n a 1;\n #endif\n }"}, "value with #if"),
    ],
)
def test_edits_that_would_do_damage_are_refused(server, text, values, problem):
    _, c = _fake(server, "v2512", foamDictionary="echo x >> $1")
    (c / "system" / "t").write_text(text)
    with pytest.raises(FoamError, match=f"{problem}.*read_file and write_file"):
        server.set_dict("c", "system/t", values)
    assert (c / "system" / "t").read_text() == text


def test_reading_does_not_run_code(server):
    """openfoam.com's foamDictionary can only read a file with #if blocks expanded, and then compiles #calc."""
    _, c = _fake(server, "v2512", foamDictionary='echo "a 1;"')
    t = c / "system" / "t"
    for text, runs in (('#if 1\na #calc "1";\n#endif\n', True), ('#if 1\n#include "x"\n#endif\n', True), ("#if 1\na #eval{1};\n#endif\n", False), ('// #if 1\na #calc "1";\n', False)):
        t.write_text(text)
        if runs:
            with pytest.raises(FoamError, match="that would run the code.*expand=true"):
                server.get_dict("c", "system/t")
        else:
            assert server.get_dict("c", "system/t") == "a 1;"
    _fake(server, "14")
    t.write_text('#if 1\na #calc "1";\n#endif\n')
    assert server.get_dict("c", "system/t") == "a 1;"


# foamDictionary <file> -entry <name> [-value | -set <value> | -add <value> | -remove], or -keywords, for files with lines such as `a 1;`.
# Like the real ones it writes the file piece by piece.
EDIT = """f=$1; do=print
while [ $# -gt 0 ]; do case $1 in -entry) e=${2#/};; -set|-add) do=write; v=$2;; -remove|-keywords|-value) do=$1;; esac; shift; done
old=$(cat $f); rest=$(grep -v "^$e " $f)
case $do in
print) grep "^$e " $f;;
-value) sed -n "s/^$e \\(.*\\);/\\1/p" $f;;
-keywords) sed 's/ .*//' $f;;
*) [ "$v" = bad ] && exit 1; : > $f; sleep 0.05; echo "$rest" > $f; sleep 0.05; [ $do = -remove ] || echo "$e $v;" >> $f;;
esac"""


@pytest.mark.parametrize("version", ["14", "v2512"])
def test_a_running_solver_sees_an_edit_as_a_whole(server, version):
    """It reads a changed file at once, stops at one that is half written, and ignores all changes in the 10 s after that."""
    _, c = _fake(server, version, foamDictionary=EDIT, foamRun=FAKE_SOLVER)
    control, seen, done = c / "system" / "controlDict", {}, threading.Event()
    control.write_text("a 1;\nb 1;\nc 1;\n")
    os.utime(control, (time.time() - 3600,) * 2)
    server.run("c", "foamRun", wait_seconds=0)

    def watch():
        while not done.is_set():
            with open(control) as f:
                seen[f.read()] = os.fstat(f.fileno()).st_mtime

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        assert "live" in server.set_dict("c", "system/controlDict", {"a": "2", "b": "2"}, remove=["c"])
        with pytest.raises(FoamError, match="'a' failed, so nothing was changed"):
            server.set_dict("c", "system/controlDict", {"b": "3", "a": "bad"})
        time.sleep(0.1)
        server.set_dict("c", "system/controlDict", {"b": "4"})
        time.sleep(0.1)
    finally:
        done.set()
        watcher.join()
        (c / "end").touch()
    assert [*seen] == ["a 1;\nb 1;\nc 1;\n", "a 2;\nb 2;\n", "a 2;\nb 4;\n"]
    times = [*seen.values()]
    assert times[1] > times[0] + 10 and times[2] > times[1] + 10
    assert os.listdir(c / "system") == ["controlDict"]


@pytest.mark.parametrize("version", ["14", "v2512"])
def test_a_stop_reaches_a_solver_that_ignores_later_changes(server, version):
    """This file has to be spelled differently before openfoam.com's foamDictionary can read it: that must not be all the solver sees."""
    solver = """import os, time
print("Time = 1s\\n\\nExecutionTime = 1 s  ClockTime = 1 s\\n", flush=True)
f, known = "system/controlDict", os.stat("system/controlDict").st_mtime
while not os.path.exists("end"):
    if (new := os.stat(f).st_mtime) > known + 10:
        known = new
        if "writeNow" in open(f).read():
            break
    time.sleep(0.002)
print("End")"""
    _, c = _fake(server, version, foamDictionary=EDIT, foamRun=f"exec {sys.executable} -c '{solver}'")
    control, log = c / "system" / "controlDict", c / "log.foamRun"
    control.write_text("functions { #includeFunc x }\nstopAt endTime;\n")
    os.utime(control, (time.time() - 3600,) * 2)
    job = server.run("c", "foamRun", wait_seconds=0)["job_id"]
    while not log.is_file() or b"Clock" not in log.read_bytes():
        time.sleep(0.05)
    try:
        assert server.stop_job(job)["note"] == "Stopped cleanly."
    finally:
        (c / "end").touch()
    assert control.read_text().endswith("stopAt endTime;\n")


def test_directives_as_entries(server):
    """foamDictionary takes `#includeFunc` for the keyword; that of openfoam.org would replace the first line that has it."""
    _, c = _fake(server, foamDictionary=EDIT)
    functions = c / "system" / "functions"
    functions.write_text("#includeFunc a\n#includeFunc b\nc 1;\n")
    r = server.set_dict("c", "system/functions", {"#includeFunc d(p, q=(1 2))": "", "#include": '"x/y"'})
    assert r["set"].keys() == {"#includeFunc d(p, q=(1 2))", "#include"} and "new line" in r["set"]["#include"]
    after = '#includeFunc a\n#includeFunc b\nc 1;\n#includeFunc d(p, q=(1 2))\n#include "x/y"\n'
    assert functions.read_text() == after
    for entry in ("#includeFunc", "#includeFunc a"):
        with pytest.raises(FoamError, match="cannot tell which line.*read_file and write_file"):
            server.set_dict("c", "system/functions", {"c": "2"}, remove=[entry])
    assert functions.read_text() == after
    server.set_dict("c", "system/functions", remove=["#include"])  # there is only one
    assert functions.read_text() == after.replace('#include "x/y"\n', "")


# foamDictionary <file> -entry stopAt [-value | -set <value>]: that of openfoam.org reads X.orig where X is absent.
STOP_AT = """f=$1; [ -f $f ] || f=$f.orig
while [ $# -gt 1 ]; do [ "$1" = -set ] && new=$2; shift; done
if [ "$new" ]; then sed "s/^stopAt .*/stopAt $new;/" $f > tmp; mv tmp ${f%.orig}; else sed -n 's/^stopAt *\\(.*\\);/\\1/p' $f; fi"""
# Runs until it reads writeNow, or until there is a file `end`.
FAKE_SOLVER = """printf 'Time = 1s\\n\\nExecutionTime = 1 s  ClockTime = 1 s\\n'
until [ -f end ] || grep -q writeNow system/controlDict 2>/dev/null; do sleep 0.05; done; echo End"""


@pytest.mark.parametrize("sequence", [False, True], ids=["job", "sequence"])
@pytest.mark.parametrize(
    "version,control,program,problem",
    [
        ("v2512", "#if 1\nstopAt endTime;\n#endif\n", STOP_AT, "has #if blocks"),
        ("14", "stopAt endTime;\nstopAt endTime;\n", STOP_AT, "stopAt more than once"),
        ("14", "stopAt endTime;\n", f'case "$*" in *-set*) exit 1; esac\n{STOP_AT}', "Could not edit controlDict"),
    ],
    ids=["conditions", "repeated", "edit fails"],
)
def test_a_refused_stop_changes_nothing(server, sequence, version, control, program, problem):
    _, c = _fake(server, version, foamDictionary=program, foamRun=FAKE_SOLVER)
    (c / "system" / "controlDict").write_text(control)
    r = server.run_sequence("c", ["foamRun", "blockMesh"], wait_seconds=0) if sequence else server.run("c", "foamRun", wait_seconds=0)
    try:
        end = time.monotonic() + 20
        while not (log := c / "log.foamRun").is_file() or b"Clock" not in log.read_bytes():
            assert time.monotonic() < end
            time.sleep(0.05)
        with pytest.raises(FoamError, match=f"{problem}(.|\n)*The job goes on.*stopAt writeNow"):
            server.stop_job(r["job_id"])
        assert "stop_requested" not in server.job_status(r["job_id"])
    finally:
        (c / "end").touch()
    r = server.job_status(r["job_id"], wait_seconds=20)
    assert r["state"] == "succeeded" and [s["state"] for s in r.get("steps", [])] == ["succeeded"] * 2 * sequence, r
    assert (c / "system" / "controlDict").read_text() == control


def test_dictionaries_that_only_exist_as_orig(server):
    """openfoam.org reads them; some of its tutorials come without a system/controlDict."""
    _, c = _fake(server, foamDictionary=STOP_AT, foamRun=FAKE_SOLVER)
    control, orig = c / "system" / "controlDict", c / "system" / "controlDict.orig"
    control.rename(orig)
    orig.write_text("stopAt endTime;\n")
    later = time.time() + 100
    os.utime(orig, (later, later))
    assert server._dict_file(c, "system/controlDict") == (control.resolve(), orig.resolve())
    assert "endTime" in server.get_dict("c", "system/controlDict", "stopAt")
    job = server.run("c", "foamRun", wait_seconds=0)["job_id"]
    while not (c / "log.foamRun").is_file() or b"Clock" not in (c / "log.foamRun").read_bytes():
        time.sleep(0.05)
    r = server.stop_job(job)
    assert r["job"]["state"] == "stopped" and r["job"]["returncode"] == 0 and "copy of controlDict.orig" in r["note"], r
    assert control.read_text() == orig.read_text() == "stopAt endTime;\n"
    control.unlink()
    r = server.set_dict("c", "system/controlDict", {"stopAt": "nextWrite"})
    assert "copy of system/controlDict.orig" in r["note"] and "nextWrite" in control.read_text() and "endTime" in orig.read_text()
    (c / "0").mkdir()
    (c / "0" / "p.orig").write_text("internalField uniform 0;")
    with pytest.raises(FoamError, match="0/p.orig instead"):
        server.set_dict("c", "0/p", {"internalField": "uniform 1"})
    _fake(server, "v2512")
    control.unlink()
    with pytest.raises(FoamError, match="No such file"):
        server.get_dict("c", "system/controlDict", "stopAt")
