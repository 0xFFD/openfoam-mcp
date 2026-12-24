"""What has to happen before a parallel run, and where its results are. Needs no OpenFOAM: the files are made up."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from openfoam_mcp import _sequence, fields, parallel
from openfoam_mcp.errors import FoamError
from openfoam_mcp.jobs import JobManager
from openfoam_mcp.logs import find_solver_log

NOW = 1_700_000_000.0
FIELD = "internalField uniform {};\nboundaryField\n{{\n    walls {{ type zeroGradient; }}\n}}\n"


def put(path: Path, at: float, text: str = "x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (NOW + at, NOW + at))


def make_mesh(root: Path, at: float, split: bool = False, cells: int = 8):
    for name in ("points", "faces", "neighbour", "boundary"):
        put(root / "constant/polyMesh" / name, at, f"for {cells} cells")
    put(root / "constant/polyMesh/owner", at, f'FoamFile\n{{\n    note "nPoints: 9  nCells: {cells}  nFaces: 9  nInternalFaces: 4";\n}}\n')
    if split:
        put(root / "constant/polyMesh/cellProcAddressing", at + 0.05)


def make_region(root: Path, region: str, at: float, split: bool = False, cells: int = 8, patches: str = ""):
    make_mesh(root / "constant" / region, at, split, cells)
    shutil.move(root / "constant" / region / "constant/polyMesh", root / "constant" / region / "polyMesh")
    if patches:
        put(root / "constant" / region / "polyMesh/boundary", at, f"1\n(\n{patches}\n)")


@pytest.fixture
def case(tmp_path):
    """Meshed at 0 s, decomposed at 10 s for two ranks."""
    make_mesh(tmp_path, 0)
    put(tmp_path / "system/controlDict", 0, "startFrom startTime; startTime 0; endTime 10;")
    for f in ("U", "p"):
        put(tmp_path / "0" / f, 1, FIELD.format(0))
        for i in (0, 1):
            put(tmp_path / f"processor{i}/0" / f, 10.5, FIELD.format(0))
    for i in (0, 1):
        make_mesh(tmp_path / f"processor{i}", 10, True, 4)
    put(tmp_path / "log.decomposePar", 11, "End\n")
    return tmp_path


def solve(case, at, *times, np=2, log=True):
    roots = [case] if np == 1 else fields.processor_dirs(case)
    for k, t in enumerate(times):
        for root in roots:
            for f in ("U", "p"):
                put(root / str(t) / f, at + k)
    if log:
        put(case / "log.foamRun", at + len(times), f"Exec   : foamRun\nnProcs : {np}\nTime = {times[-1]}s\nExecutionTime = 1 s\nEnd\n")


def joined(*times, options="", names=("U", "p"), pad="", region=""):
    """What reconstructPar prints."""
    found = "".join(f"{pad}Time = {t}s\n\n{region}    Reconstructing volScalarFields\n\n" + "".join(f"{region}        {n}\n" for n in names) for t in times)
    return f"Exec   : /usr/bin/reconstructPar {options}\n{found}\n{pad}End\n"


def reconstruct(case, at, *times):
    for t in times:
        for f in ("U", "p"):
            put(case / str(t) / f, at)
    put(case / "log.reconstructPar", at + 1, joined(*times))


def divide(case, at, ranks=2, cells=4, fail=False, text="", start="0"):
    """What decomposePar does."""

    def decompose(options):
        for i in range(ranks):
            if "-fields" not in options:
                make_mesh(case / f"processor{i}", at - 0.5, True, cells)
            for p in (case / start).iterdir():
                if p.is_file() and ".kept" not in p.name:
                    put(case / f"processor{i}" / start / p.name, at, p.read_text() + text)
        if fail:
            raise FoamError("no")
        put(case / "log.decomposePar", at + 1, "End\n")

    return decompose


def decide(case, np=2, app="foamRun", **kw):
    return parallel.decide(case, np, app, False, **kw)


def test_nothing_to_do(case):
    assert not decide(case).rewrites
    solve(case, 20, 5, 10)
    assert not decide(case).rewrites
    put(case / "0/U", 0.5)
    assert not decide(case).rewrites


def test_first_decomposition(tmp_path):
    make_mesh(tmp_path, 0)
    assert decide(tmp_path, app="snappyHexMesh").options == ["-force", "-copyZero"]
    make_mesh(tmp_path, 0)
    put(tmp_path / "constant/air/polyMesh/faces", 0)
    assert decide(tmp_path).options == ["-force", "-allRegions"]


def test_edits_of_initial_fields_are_passed_on(case):
    put(case / "0/U", 20)
    assert decide(case).options == ["-force"]  # nothing to lose
    solve(case, 30, 5, 10)
    action = decide(case)
    assert action.options == ["-fields"] and "0/U changed" in action.note
    assert not decide(case, app="postProcess").rewrites and not decide(case, app="checkMesh").rewrites


def test_edits_of_a_restart_time_are_passed_on(case):
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 5, 10)
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    assert not decide(case).rewrites  # reconstructed files are newer, but not edited
    put(case / "10/U", 50)
    assert decide(case).options == ["-force"]
    put(case / "processor0/10/vorticity", 30)  # is only there, and stays
    action = decide(case)
    assert action.options == ["-fields"] and action.keep == ["vorticity"]
    put(case / "processor0/10/p", 60)  # of another run than the edited U
    with pytest.raises(FoamError, match=r"10/U changed in the case, but 10/p in processor\*/ is newer.*run reconstructPar -fields '\(p vorticity\)' first"):
        decide(case)


def test_fields_added_to_a_restart_time_are_mentioned(case):
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 5, 10)
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    kind = "FoamFile { class volScalarField; }\nboundaryField { walls { type %s; } }"
    put(case / "10/vorticity", 40, kind % "calculated")  # computed from the results
    assert decide(case).note is None
    put(case / "10/T", 40, kind % "fixedValue")
    action = decide(case)
    assert not action.rewrites and "10/T exists only in the case" in action.note


def test_a_later_start_that_only_the_case_has(case):
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    solve(case, 40, 10, np=1)
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    action = decide(case)
    assert action.options == ["-force"] and "starts from time 10, which only the case has" in action.note
    put(case / "processor0/5/vorticity", 25)
    with pytest.raises(FoamError, match="starts from time 10, which only the case has"):
        decide(case)
    assert not decide(case, app="checkMesh").rewrites
    for f in ("U", "p"):
        put(case / "10" / f, 15)  # left over from before the parallel run
    assert not decide(case).rewrites
    put(case / "system/controlDict", 0, "startFrom startTime; startTime 10;")
    with pytest.raises(FoamError, match="starts from time 10"):
        decide(case)


def test_data_is_never_dropped(case):
    solve(case, 20, 5, 10)
    with pytest.raises(FoamError, match=r"not 3, and .*results for times \['5', '10'\].*reconstructPar first"):
        decide(case, np=3)
    with pytest.raises(FoamError, match="Nothing was started: these steps make the mesh again"):
        decide(case, new_mesh=True)
    put(case / "constant/polyMesh/faces", 40)
    with pytest.raises(FoamError, match="Nothing was started: the mesh of the case, or its patches"):
        decide(case)
    assert "WARNING" in decide(case, app="postProcess").note
    reconstruct(case, 50, 5, 10)
    assert decide(case).options == ["-force"] and decide(case, np=3).options == ["-force"]


def test_fields_changed_on_both_sides(case):
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 20, "set in parallel")
    assert parallel.unreconstructed(case).fields == {"0": ["U"]}
    assert "initial fields that were changed in parallel" in str(parallel.unreconstructed(case))
    with pytest.raises(FoamError, match=r"run reconstructPar -withZero -time 0 -fields '\(U\)' first"):
        decide(case, np=3)
    put(case / "0/U", 30)
    with pytest.raises(FoamError, match=r"0/U changed in the case, but 0/U in processor\*/"):
        decide(case)
    put(case / "log.reconstructPar", 31, joined(5))  # leaves out time 0
    assert parallel.unreconstructed(case)
    put(case / "log.reconstructPar", 31, joined(0, 5, options="-withZero"))
    assert not parallel.unreconstructed(case) and decide(case).options is None
    put(case / "0/U", 35)
    assert not parallel.unreconstructed(case) and "0/U changed" in decide(case).note


def test_a_mesh_made_in_parallel(case):
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 30, cells=9)
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
        put(case / f"processor{i}/0/cellLevel", 30)
    unique = parallel.unreconstructed(case)
    assert unique.mesh and not unique.fields
    assert unique.advice(False) == "reconstructPar -constant" and unique.advice(True) == "reconstructParMesh -constant"
    assert not decide(case).rewrites
    put(case / "0/U", 40, FIELD.format("(1 0 0)"))
    action = decide(case)
    assert action.copy == ["U"] and action.options is None
    assert "copied to processor*/" in parallel.apply(case, action, False, pytest.fail)
    assert "(1 0 0)" in (case / "processor1/0/U").read_text() and not decide(case).rewrites
    put(case / "0/U", 45, FIELD.format("(2 0 0)"))
    put(case / "elsewhere", 0, "mine")
    (case / "processor0/0/U").unlink()
    (case / "processor0/0/U").symlink_to(case / "elsewhere")
    parallel.apply(case, action, False, pytest.fail)
    assert (case / "elsewhere").read_text() == "mine" and "(2 0 0)" in (case / "processor0/0/U").read_text()
    put(case / "0/p", 50, "internalField nonuniform List<scalar> 8(1 2 3 4 5 6 7 8);")
    with pytest.raises(FoamError, match="0/p changed, but cannot be divided"):
        decide(case)


def test_edits_after_apply_are_told_apart(case):
    put(case / "0/U", 20)
    calls = []

    def decompose(options):
        calls.append(options)
        divide(case, 100)(options)

    parallel.apply(case, decide(case), False, decompose)
    assert calls == [["-force"]] and not decide(case).rewrites and not parallel.unreconstructed(case)
    put(case / "0/U", 22)  # saved again, or copied
    assert not decide(case).rewrites
    put(case / "0/U", 23, "y")  # before the end of decomposePar, but after what it had read
    assert decide(case).rewrites


def test_fields_made_in_parallel_survive_an_edit_of_others(case):
    put(case / "0/alpha", 1, FIELD.format(0))
    for i in (0, 1):
        put(case / f"processor{i}/0/alpha", 20, "set in parallel")
        put(case / f"processor{i}/0/nut", 20, FIELD.format(3))
        put(case / f"processor{i}/0/mag(U)", 20, "boundaryField { walls { type movingWallVelocity; } }")  # tells nothing new
        put(case / f"processor{i}/0/Q", 20, "boundaryField { walls { type calculated; } }")
    put(case / "0/U", 30, FIELD.format("(1 0 0)"))
    action = decide(case)
    assert action.options == ["-fields"] and action.keep == ["alpha", "nut"]
    with pytest.raises(FoamError):
        parallel.apply(case, action, False, divide(case, 35, fail=True, text="divided"))
    assert (case / "processor1/0/alpha").read_text() == "set in parallel"
    assert decide(case).options == ["-fields"] and parallel.unreconstructed(case).fields == {"0": ["alpha", "nut"]}
    parallel.apply(case, decide(case), False, divide(case, 40, text="divided"))
    assert (case / "processor1/0/alpha").read_text() == "set in parallel" and "(1 0 0)" in (case / "processor1/0/U").read_text()
    # They are older than the log now, but still exist only there.
    assert not decide(case).rewrites and parallel.unreconstructed(case).fields == {"0": ["alpha", "nut"]}
    put(case / "0/alpha", 50)
    with pytest.raises(FoamError, match="0/alpha changed in the case, but 0/alpha in processor"):
        decide(case)
    for f in ("alpha", "nut", "U", "p"):
        put(case / "0" / f, 60)
    put(case / "log.reconstructPar", 61, joined(0, names=("alpha", "nut", "U", "p")))
    assert not parallel.unreconstructed(case) and not decide(case).rewrites


def test_an_interrupted_decomposition_hides_nothing(case):
    put(case / "0/alpha", 1)
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/cellProcAddressing", 10.05, "\n2\n(\n0 1\n)\n")
        put(case / f"processor{i}/0/.kept.alpha", 20, "set in parallel")
    put(case / "processor0/0/alpha", 12, "divided")  # stopped here
    assert parallel.unreconstructed(case).fields == {"0": ["alpha"]}
    same = "FoamFile {{ class volScalarField; }}\ninternalField uniform {};\n"
    put(case / "0/alpha", 1, same.format(0))
    put(case / "processor0/0/alpha", 12, same.format(0))
    for i in (0, 1):
        put(case / f"processor{i}/0/.kept.alpha", 20, same.format(i))
    assert parallel.unreconstructed(case).fields == {"0": ["alpha"]}
    for i in (0, 1):
        put(case / f"processor{i}/0/.kept.alpha", 20, "set in parallel")
    parallel.apply(case, parallel.Action(), False, pytest.fail)
    assert (case / "processor1/0/alpha").read_text() == "set in parallel" and not list(case.glob("processor*/0/.kept*"))


def test_fewer_ranks_than_before(case):
    shutil.copytree(case / "processor1", case / "processor2")
    make_mesh(case / "processor2", 10, True, 0)
    note = parallel.apply(case, decide(case), False, divide(case, 30))
    assert "was split into 3" in note and not decide(case).rewrites


def test_files_that_are_never_divided(case):
    """decomposePar resolves #include lines, and leaves out what is not a field."""
    put(case / "0/include/initialConditions", 1, "speed 1;")
    put(case / "0/notes.txt", 1)
    os.utime(case / "log.decomposePar")  # the time of a change of the inode counts, too, and cannot be made up
    assert not decide(case).rewrites
    put(case / "0/U.bak", 1)
    time.sleep(0.3)
    put(case / "0/U.old", 1)
    assert not decide(case).rewrites
    put(case / "0/T", 1)  # moved here
    assert "0/T changed" in decide(case).note
    (case / "0/T").unlink()
    (case / "log.decomposePar").unlink()  # then only fields are certain to be missing in processor*/
    assert not decide(case).rewrites or "include" in decide(case).note
    put(case / "log.decomposePar", 11, "End\n")
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 30, text="divided"))
    assert not decide(case).rewrites
    put(case / "0/include/initialConditions", 5, "speed 2;")
    assert "0/include/initialConditions changed" in decide(case).note


def test_a_mesh_of_a_later_time(case):
    """openfoam.com's meshers write there without -overwrite, and adaptive refinement does on both lines."""
    for i in (0, 1):
        put(case / f"processor{i}/2/polyMesh/points", 20)
    assert not parallel.unreconstructed(case)  # a mesh that moves
    for i in (0, 1):
        put(case / f"processor{i}/2/polyMesh/faces", 20)
    unique = parallel.unreconstructed(case)
    assert unique and str(unique) == "a mesh at time 2" and unique.advice(True) == "reconstructParMesh" and unique.advice(False) == "reconstructPar"
    with pytest.raises(FoamError, match="a mesh at time 2"):
        decide(case, np=3)
    solve(case, 30, 2)
    assert parallel.unreconstructed(case).advice(True) == "reconstructParMesh, then reconstructPar,"
    put(case / "2/polyMesh/faces", 40)
    reconstruct(case, 40, 2)
    assert not parallel.unreconstructed(case)


def test_results_of_an_earlier_run_are_not_to_be_reconstructed(case):
    solve(case, 20, 5, 10)
    solve(case, 40, 5, np=1)
    with pytest.raises(FoamError, match="from an earlier run; .*discard_processor_data=true.*Do not run reconstructPar here"):
        decide(case, np=3)


def test_decompositions_that_were_not_completed(case):
    (case / "processor1/constant/polyMesh/boundary").unlink()
    assert "not completed" in decide(case).note and decide(case, app="snappyHexMesh").options == ["-force", "-copyZero"]
    put(case / "processor1/constant/polyMesh/boundary", 10)
    assert not decide(case).rewrites
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}/0")
    assert "it had no fields yet" in decide(case).note and not decide(case, app="snappyHexMesh").rewrites
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 30, cells=9)
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
    action = decide(case)
    assert action.copy == ["U", "p"] and action.time == "0"
    parallel.apply(case, action, False, pytest.fail)
    assert (case / "processor1/0/p").is_file() and not decide(case).rewrites


def test_a_mesh_that_was_put_together(case):
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 30, cells=9)
    solve(case, 40, 5, 10)
    make_mesh(case, 50, cells=18)
    reconstruct(case, 51, 10)
    with pytest.raises(FoamError, match="was made again after the case was decomposed"):
        decide(case)
    put(case / "log.reconstructParMesh", 50.5, "Exec   : /usr/bin/reconstructParMesh -constant\nEnd\n")
    assert not decide(case).rewrites  # time 5 is still only in processor*/
    make_mesh(case, 60)
    with pytest.raises(FoamError, match="was made again after the case was decomposed"):
        decide(case)


def test_clocks_that_are_set_back(case):
    """What was divided here is known to be the same, whatever the times say."""

    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, -5, text="divided"))
    assert not decide(case).rewrites and not parallel.unreconstructed(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/U", -4.5, "potentialFoam -parallel")
    assert parallel.unreconstructed(case).fields == {"0": ["U"]}
    for i in (0, 1):
        make_mesh(case / f"processor{i}", -4.9, cells=9)
    assert parallel.newer_mesh(case, fields.processor_dirs(case))
    put(case / "log.decomposePar", -3, "Time : 12:00:01\nEnd\n")  # `decomposePar -fields`, in a terminal
    assert not parallel.unreconstructed(case).fields
    shutil.copytree(case, case / "copy", ignore=lambda *_: ["copy"], copy_function=shutil.copyfile)  # all times are new
    assert parallel.decide(case / "copy", 2, "checkMesh", False) is not None


def test_logs_of_any_name(case):
    (case / "log.decomposePar").rename(case / "log.split")
    put(case / "log.split", 11, "Exec   : /opt/openfoam/bin/decomposePar\nEnd\n")
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 20, "set in parallel")  # soon after
    assert parallel.unreconstructed(case).fields == {"0": ["U"]}
    put(case / "log.reconstructParMesh", 30, "Exec   : reconstructParMesh -withZero\nEnd\n")  # not reconstructPar
    put(case / "0/U", 29)
    assert parallel.unreconstructed(case)
    put(case / "log.joined", 30, joined(0, options="-withZero"))
    assert not parallel.unreconstructed(case)


@pytest.mark.parametrize("before", ["uniform 0", "nonuniform List<scalar> 4(1 2 3 4)"])
def test_without_a_log_the_values_tell(case, before):
    (case / "log.decomposePar").unlink()
    put(case / "0/alpha", 1, f"FoamFile {{ class volScalarField; }}\ninternalField {before};\n")
    for i, (cells, own) in enumerate((("0 2", "1 3"), ("1 3", "2 4"))):
        put(case / f"processor{i}/constant/polyMesh/cellProcAddressing", 10.05, f"\n2\n(\n{cells}\n)\n")
        put(case / f"processor{i}/0/alpha", 10.5, "internalField uniform 0;\n" if before == "uniform 0" else f"internalField nonuniform List<scalar> 2({own});\n")
    assert not parallel.unreconstructed(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/alpha", 12, "internalField nonuniform List<scalar> 2(1 0);\n")  # setFields
    assert parallel.unreconstructed(case).fields == {"0": ["alpha"]}


def test_collated_files(case):
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
    root = case / "processors2"
    make_mesh(root, 10, True, 4)  # the header is that of the first part
    put(root / "constant/polyMesh/boundary", 10, "1\n(\n patch { nFaces 4; }\n)")
    put(root / "0/U", 10.5)
    put(root / "0/p", 10.5)
    action = decide(case)
    assert not action.rewrites and not parallel.unreconstructed(case)
    assert parallel.apply(case, action, True, pytest.fail) is None


def test_edit_after_edit_with_a_mesh_from_processor_directories(case):
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 30, cells=9)
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
        put(case / f"processor{i}/constant/polyMesh/boundary", 30, "1\n(\n procBoundary0to1 { type processor; nFaces 4; }\n)")
        for f in ("U", "p"):
            put(case / f"processor{i}/0" / f, 10.5, FIELD.format(0))
    for k, speed in enumerate("123"):
        put(case / "0/U", 40 + 10 * k, FIELD.format(speed))
        action = decide(case)
        assert action.copy == ["U"]
        parallel.apply(case, action, False, pytest.fail)
        text = (case / "processor1/0/U").read_text()
        assert f"uniform {speed};" in text and "setConstraintTypes" in text
        assert not decide(case).rewrites and not parallel.unreconstructed(case).fields
    put(case / "0/include/speed", 80, "speed 4;")  # no longer included by what is in processor*/
    put(case / "0/U", 70, '#include "include/speed"\n' + FIELD.format("$speed"))
    parallel.apply(case, parallel.Action(copy=["U"], time="0"), False, pytest.fail)
    shutil.rmtree(case / "processor0/0/include", ignore_errors=True)
    put(case / "0/include/speed", 90, "speed 5;")
    assert decide(case).copy == ["include/speed", "U"]
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 100, "potentialFoam -parallel")
    put(case / "0/U", 110)
    with pytest.raises(FoamError, match="0/U in processor"):
        decide(case)


def test_results_on_a_mesh_without_addressing(case):
    """openfoam.com's snappyHexMesh leaves out the addressing even if it has changed nothing."""
    parallel.apply(case, parallel.Action(["-force"]), True, divide(case, 20))
    solve(case, 30, 5)
    assert parallel.unreconstructed(case).advice(True) == "reconstructPar"
    for i in (0, 1):
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
    unique = parallel.unreconstructed(case)
    assert not unique.mesh and unique.advice(True) == "reconstructParMesh -constant, then reconstructPar," and unique.advice(False) == "reconstructPar"


def test_restored_copies_are_not_unique(case):
    put(case / "0.orig/U", 0, FIELD.format(0))
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 30, FIELD.format(0))  # restore0Dir -processor
    assert not parallel.unreconstructed(case)
    put(case / "0/U", 40, FIELD.format(7))
    assert decide(case).options == ["-force"]


def test_the_clock_is_set_back_after_a_restore(case):
    """WSL's clock goes back a second or two now and then: what setFields made then seems older than the field that was restored before."""
    put(case / "0.orig/U", 0, FIELD.format(0))
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 20))
    put(case / "0/U", 40, FIELD.format(0))  # restore0Dir
    assert parallel.apply(case, decide(case), False, pytest.fail) is None
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 39, FIELD.format(5))  # setFields -parallel
    assert parallel.unreconstructed(case).fields == {"0": ["U"]} and not decide(case).rewrites
    put(case / "0/p", 45, FIELD.format(3))
    action = decide(case)
    assert action.keep == ["U"] and "0/p changed" in action.note
    put(case / "0/U", 60, FIELD.format(0))  # restore0Dir once more: now it is to be as it was
    assert decide(case).options == ["-force"]


def test_a_copy_is_no_restore(case):
    """`cp -r` gives all files new times, the initial fields later ones than processor*/ if it comes to them last."""
    put(case / "0.orig/U", 0, FIELD.format(0))
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 20))
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 30, FIELD.format(5))
    copy = case.parent / "copy"
    shutil.copytree(case, copy)
    for n, folder in enumerate(["processor0", "processor1", "constant", "0"]):
        for p in (copy / folder).rglob("*"):
            os.utime(p, (NOW + 100 + n, NOW + 100 + n))
    assert parallel.unreconstructed(copy).fields == {"0": ["U"]} and not decide(copy).rewrites
    parallel.apply(copy, decide(copy), False, pytest.fail)
    assert parallel.unreconstructed(copy).fields == {"0": ["U"]}
    put(copy / "0/U", 130, FIELD.format(0))
    assert decide(copy).options == ["-force"]
    shutil.rmtree(copy)


def test_a_shorter_rerun(case):
    procs = fields.processor_dirs(case)
    solve(case, 20, 2, 4, 6, 8)
    end = "Exec   : foamRun\nnProcs : {}\nTime = 1s\nTime = {}s\nExecutionTime = 1 s\nEnd\n"
    put(case / "log.foamRun", 24, end.format(2, 8))
    assert parallel.pick(case, procs, "latest") == ("8", True, None)
    solve(case, 40, 2, 4)
    put(case / "log.foamRun", 42, end.format(2, 4))
    t, split, note = parallel.pick(case, procs, "latest")
    assert (t, split) == ("4", True) and "6 to 8 are from an earlier run" in note
    assert parallel.pick(case, procs, "8") == ("8", True, "time 8 is from an earlier run") and parallel.pick(case, procs, "2")[2] is None
    assert parallel.saved(case, procs).split == ["0", "2", "4"]
    put(case / "log.foamRun", 42, end.format(2, 1))  # stopped before it saved anything
    assert parallel.pick(case, procs, "latest") == ("8", True, None)
    put(case / "log.foamRun", 42, end.format(2, 4))
    for f in ("U", "p"):
        put(case / "processor0/10" / f, 60)  # continued without a log
    assert parallel.pick(case, procs, "latest")[0] == "10"


def test_a_shorter_rerun_in_serial(case):
    for p in fields.processor_dirs(case):
        shutil.rmtree(p)
    solve(case, 20, 5, 10, np=1)
    solve(case, 40, 5, np=1)
    put(case / "log.foamRun", 41, "Exec   : foamRun\nnProcs : 1\nTime = 5s\nExecutionTime = 1 s\nEnd\n")
    put(case / "10/vorticity", 50)  # computed later, from the old results
    for t in ("5", "10"):
        put(case / t / "uniform/time", 40 if t == "5" else 21)
    t, split, note = parallel.pick(case, [], "latest")
    assert (t, split) == ("5", False) and "time 10 are from an earlier run" in note


def test_clouds_and_regions_count_as_data(case):
    put(case / "processor1/5/lagrangian/cloud/positions", 20)
    put(case / "processor0/5/U", 20)
    put(case / "5/U", 30)
    assert parallel.unreconstructed(case).fields == {"5": ["lagrangian/cloud/positions"]}
    put(case / "5/lagrangian/cloud/positions", 30)
    assert not parallel.unreconstructed(case)
    put(case / "processor0/5/air/T", 20)
    assert parallel.unreconstructed(case).fields == {"5": ["air/T"]}
    put(case / "5/air/T", 30)
    put(case / "processor0/5/lagrangian/cloud/cloud:theta", 20, "FoamFile { class volScalarField; }")  # which reconstructPar leaves out
    assert not parallel.unreconstructed(case)


def test_where_the_latest_results_are(case):
    procs = fields.processor_dirs(case)
    assert not parallel.holds_latest(case, procs)
    solve(case, 20, 5, 10)
    assert parallel.holds_latest(case, procs) and parallel.pick(case, procs, "latest") == ("10", True, None)
    assert parallel.pick(case, procs, "5") == ("5", True, None) and parallel.pick(case, procs, "7") == (None, False, None)
    reconstruct(case, 30, 10)
    assert parallel.pick(case, procs, "latest") == ("10", False, None) and parallel.holds_most(case, procs)
    reconstruct(case, 30, 5)
    assert not parallel.holds_most(case, procs)
    for p in procs:
        shutil.rmtree(p / "10")  # decomposed anew, and run again for a shorter time
    solve(case, 40, 5)
    t, split, note = parallel.pick(case, procs, "latest")
    assert (t, split) == ("5", True) and "time 10 are from an earlier run" in note


def test_a_later_serial_run_makes_processor_results_old(case):
    procs = fields.processor_dirs(case)
    solve(case, 20, 5, 10)
    solve(case, 40, 5, np=1)
    assert parallel.outdated(case, procs) and not parallel.holds_most(case, procs)
    t, split, note = parallel.pick(case, procs, "latest")
    assert (t, split) == ("5", False) and "processor*/ also holds times up to 10" in note


def test_a_field_computed_on_one_side(case):
    solve(case, 20, 10)
    reconstruct(case, 30, 10)
    procs = fields.processor_dirs(case)
    put(case / "processor0/10/vorticity", 25)
    put(case / "10/vorticity", 40)
    assert parallel.pick(case, procs, "10", "vorticity")[1] is False
    (case / "10/vorticity").unlink()
    assert parallel.pick(case, procs, "10", "vorticity")[1] is True
    assert parallel.pick(case, procs, "10", "nonsense")[1] is parallel.pick(case, procs, "10")[1]


def test_fields_are_put_back_at_any_time(case):
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    for i in (0, 1):
        put(case / f"processor{i}/5/vorticity.gz", 35, "computed in parallel")
    put(case / "5/U", 40, FIELD.format(2))
    action = decide(case)
    assert action.keep == ["vorticity"]
    names = lambda i: sorted(p.name for p in (case / f"processor{i}/5").iterdir())  # noqa: E731
    seen = []

    def decompose(options):
        seen.append(names(1))
        divide(case, 50, start="5")(options)
        for i in (0, 1):
            put(case / f"processor{i}/5/vorticity", 50, "from the case")  # not compressed any more

    parallel.apply(case, action, False, decompose)
    assert ".kept.vorticity.gz" in seen[0] and names(1) == ["U", "p", "vorticity.gz"]


def test_the_time_that_is_divided(case):
    """decomposePar would take the last time of the case, which an earlier and longer run has left."""
    solve(case, 5, 5, 10, 15, np=1)
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 10)
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    assert not decide(case).rewrites
    put(case / "10/U", 40, FIELD.format(2))
    assert decide(case).options == ["-fields", "-time", "10"]
    reconstruct(case, 30, 0, 5, 10)
    put(case / "10/U", 40, FIELD.format(2))
    assert decide(case).options == ["-force", "-time", "10"] and decide(case, app="snappyHexMesh").rewrites is False


def test_continuing_from_the_run_that_counts(case):
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    solve(case, 20, 5, np=1)
    assert "starts from time 5" in decide(case).note  # divided for a check only
    put(case / "constant/polyMesh/faces", 25, "another mesh")
    assert "the mesh is new" in decide(case).note
    make_mesh(case, 0)
    solve(case, 30, 5, 10, 15)
    solve(case, 40, 5, np=1)
    with pytest.raises(FoamError, match=r"starts from time 5, whose newest version only the case has.*\['10', '15'\].*from an earlier run"):
        decide(case)
    put(case / "log.foamRun", 41, "Exec   : foamRun\nnProcs : 1\nCourant\nFOAM FATAL ERROR\n")
    assert not parallel.outdated(case, fields.processor_dirs(case))


def test_a_serial_run_that_computes_nothing_makes_nothing_old(case):
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 5)
    for text in ("Create mesh\nEnd\n", "Time = 5s\nExecutionTime = 1 s\nFOAM FATAL ERROR\n"):
        put(case / "log.foamRun", 40, "Exec   : foamRun\nnProcs : 1\n" + text)
        unique = parallel.unreconstructed(case)
        assert unique.absent == ["10"] and not unique.old and "run reconstructPar first" in unique.ways(False)


def test_what_an_interrupted_decomposition_lacks(case):
    end = "// " + "*" * 73 + " //\n"
    for root in (case, case / "processor0", case / "processor1"):
        put(root / "0/U", 1 if root == case else 10.5, "FoamFile\n{\n}\n" + FIELD.format(0) + end)
    assert not decide(case).rewrites
    put(case / "processor1/0/U", 10.5, "FoamFile\n{\n}\ninternalField nonuni")
    assert "not completed" in decide(case).note
    (case / "processor1/0/U").unlink()
    assert "not completed" in decide(case).note
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 20, FIELD.format(5))  # changed in parallel
    with pytest.raises(FoamError, match=r"not completed, but processor\*/ holds initial fields.*\(p at time 0\)"):
        decide(case)


def test_fields_written_by_hand_are_complete(case):
    """They lack the last line that OpenFOAM writes. A mesher's decomposition copies them as they are, and set_dict adds the line."""
    head, end = "FoamFile { format ascii; class volScalarField; object p; }\n", "// " + "*" * 73 + " //\n"
    for i in (0, 1):
        for f in ("points", "faces", "owner", "boundary"):
            put(case / f"processor{i}/constant/polyMesh" / f, 20, f"refined {i} {f}")
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
        for f in ("U", "p"):
            put(case / f"processor{i}/0" / f, 10.5, head + FIELD.format(0))
    for f in ("U", "p"):
        put(case / "0" / f, 1, head + FIELD.format(0))
    put(case / "log.snappyHexMesh", 21, "Exec   : snappyHexMesh -overwrite -parallel\nnProcs : 2\nEnd\n")
    put(case / "0/U", 30, head + FIELD.format(2) + end)
    action = decide(case)
    assert action.copy == ["U"] and "0/U changed: copied" in action.note
    put(case / "processor1/0/p", 10.5, head + "internalField uniform 0;\nboundaryField\n{\n    wal")  # this one is not, but the mesh is
    put(case / "0/p", 1, head + FIELD.format(0) + end)
    with pytest.raises(FoamError, match="not completed, and processor.*To keep that, run reconstructPar -constant first"):
        decide(case)


def test_a_mesh_of_its_own_at_the_start(case):
    """As after refineMesh without -overwrite: decomposePar writes that of the ranks to the same time."""
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
        make_mesh(case / f"processor{i}", 10, True, 4)
        (case / f"processor{i}/constant").rename(case / f"processor{i}/2")
        put(case / f"processor{i}/2/U", 10.5, FIELD.format(0))
        put(case / f"processor{i}/constant/dynamicMeshDict", 0)
    make_mesh(case / "2x", 5)
    (case / "2x/constant").rename(case / "2")
    put(case / "2/U", 6, FIELD.format(0))
    assert not decide(case).rewrites and not parallel.unreconstructed(case)
    put(case / "processor0/2/polyMesh/faces", 20)  # refined there
    assert parallel.unreconstructed(case).meshes == ["2"]


def test_edits_reach_what_rewrites_the_fields(case):
    solve(case, 20, 5, 10)
    put(case / "0/U", 30, FIELD.format(2))
    assert decide(case, app="renumberMesh").options == ["-fields"]


def test_only_what_the_log_lists_was_reconstructed(case):
    put(case / "system/controlDict", 0, "startFrom startTime; startTime 5;")
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 5, 10)
    (case / "log.reconstructPar").rename(case / "log.reconstructPar.1")
    put(case / "5/U", 40, FIELD.format(2))
    put(case / "log.reconstructPar", 50, joined(10, options="-latestTime"))
    assert "5/U changed" in decide(case).note
    put(case / "log.reconstructPar", 50, joined(5, names=["p"], options="-fields (p)"))
    assert "5/U changed" in decide(case).note
    put(case / "log.reconstructPar", 50, joined(5, options="-region air"))
    assert "5/U changed" in decide(case).note
    put(case / "log.reconstructPar", 50, joined(5, pad="      ", region="air     "))
    assert "5/U changed" in decide(case).note
    put(case / "log.reconstructPar", 51, joined(5, pad="      ", region="region0 "))
    assert not decide(case).rewrites


def test_reconstructed_initial_fields_are_remembered(case):
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10))
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 20, FIELD.format(3))
    put(case / "0/U", 30, FIELD.format(3) + "\n")
    put(case / "log.reconstructPar", 31, joined(0, options="-withZero"))
    parallel.remember(case)
    (case / "log.reconstructPar").unlink()
    assert not parallel.unreconstructed(case) and not decide(case).rewrites
    put(case / "0/U", 40, FIELD.format(4))
    assert "0/U changed" in decide(case).note and decide(case, np=3).rewrites


def test_edit_after_edit_of_a_restart_time(case):
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 10)
    for k in (1, 2):
        put(case / "10/U", 30 + 10 * k, FIELD.format(k))
        assert decide(case).options == ["-fields"]
        parallel.apply(case, decide(case), False, divide(case, 35 + 10 * k, start="10"))
        assert not decide(case).rewrites


ZONES = "FoamFile { object cellZones; }\n1\n(\nporous\n{\n    type cellZone;\n}\n)\n"


def test_zones_and_sets(case):
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10))
    put(case / "system/topoSetDict", 0, "actions ( { name porousCells; type cellSet; } );")
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/sets/skewFaces", 20)  # checkMesh does this
    assert not parallel.unreconstructed(case)
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/sets/porousCells", 20)
        put(case / f"processor{i}/constant/polyMesh/cellZones", 20, ZONES)
    assert parallel.unreconstructed(case).zones == ["cellZones", "sets/porousCells"]
    with pytest.raises(FoamError, match="once more without np"):
        decide(case, np=3)
    put(case / "constant/polyMesh/cellZones", 30, ZONES + " ")
    put(case / "constant/polyMesh/sets/porousCells", 30, "y")
    assert not parallel.unreconstructed(case) and "the mesh is new" in decide(case).note
    put(case / "constant/polyMesh/sets/skewFaces", 40)
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 50))
    put(case / "constant/polyMesh/sets/skewFaces", 60, "more")
    assert not decide(case).rewrites
    put(case / "constant/polyMesh/sets/porousCells", 60, "z")
    assert "the mesh is new" in decide(case).note


def test_a_new_background_mesh(case):
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10))
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 20, cells=9)
    assert not decide(case).rewrites
    make_mesh(case, 30)  # blockMesh again: the same mesh as before
    assert decide(case, app="snappyHexMesh").options == ["-force", "-copyZero"]
    with pytest.raises(FoamError, match="got another mesh since"):
        decide(case)
    with pytest.raises(FoamError, match="cannot be reconstructed"):
        parallel.refuse_reconstruction(case)
    solve(case, 40, 5)
    with pytest.raises(FoamError, match="got another mesh since"):
        decide(case, app="snappyHexMesh")


def test_directories_of_the_old_split_are_removed(case):
    """openfoam.com's `decomposePar -force -allRegions` leaves them."""
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    (case / "processor1").rename(case / "elsewhere")
    (case / "processor1").symlink_to(case / "elsewhere")
    parallel.apply(case, decide(case, np=3), True, divide(case, 40, ranks=3))
    assert [fields.time_dirs(p) for p in fields.processor_dirs(case)] == [["0"]] * 3 and (case / "elsewhere/5/U").is_file()


def test_directories_that_were_copied(case):
    """From a cluster: the content is the same, the times are new."""
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10, text="divided"))
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    for p in case.glob("processor*/**/*"):
        if p.is_file():
            os.utime(p, (NOW + 50, NOW + 50))
    assert not parallel.newer_mesh(case, fields.processor_dirs(case)) and "0" not in parallel.unreconstructed(case).fields


VALUES = "FoamFile {{ class {}; }}\ninternalField nonuniform List<scalar> {}({});\nboundaryField\n{{\n    walls {{ type {}; }}\n}}\n"


def test_values_are_compared_before_something_is_called_unique(case):
    for i, (cells, faces, points) in enumerate((("0 2", "1 3 -2", "0 1"), ("1 3", "2 4 2", "1 2"))):
        for name, ids in (("cell", cells), ("face", faces), ("point", points)):
            put(case / f"processor{i}/constant/polyMesh/{name}ProcAddressing", 10.05, f"\n{len(ids.split())}\n(\n{ids}\n)\n")
    whole = {"T": ("volScalarField", "10 20 30 40", ("10 30", "20 40")), "phi": ("surfaceScalarField", "1 2 3 4", ("1 3", "2 4"))}
    for f, (kind, own, parts) in whole.items():
        put(case / "5" / f, 20, VALUES.format(kind, 4, own, "zeroGradient"))
        for i in (0, 1):
            put(case / f"processor{i}/5" / f, 30, VALUES.format(kind, 2, parts[i], "zeroGradient"))
    assert not parallel.unreconstructed(case)
    put(case / "processor1/5/phi", 31, VALUES.format("surfaceScalarField", 2, "2 5", "zeroGradient"))  # only one rank differs
    assert parallel.unreconstructed(case).fields == {"5": ["phi"]}
    put(case / "processor1/5/phi", 32, VALUES.format("surfaceScalarField", 2, "2 4", "zeroGradient"))
    put(case / "processor1/5/T", 32, VALUES.format("volScalarField", 2, "20 40", "fixedGradient"))
    assert "T" in parallel.unreconstructed(case).fields["5"]  # then the others are not compared any more


def test_a_shorter_rerun_that_was_reconstructed(case):
    solve(case, 20, 2, 4, 6)
    reconstruct(case, 25, 2, 4, 6)
    solve(case, 30, 2, 4)
    reconstruct(case, 40, 2, 4, 6)
    assert parallel.pick(case, fields.processor_dirs(case), "latest")[:2] == ("4", False)
    for name in ("processor0", "processor1"):
        shutil.rmtree(case / name)
    assert parallel.pick(case, [], "latest")[:2] == ("4", False) and parallel.saved(case, []).old == ["6"]


def test_logs_of_regions(case):
    """openfoam.org's foamMultiRun and reconstructPar -allRegions indent their output."""
    solve(case, 20, 5)
    put(case / "log.foamMultiRun", 25, "Exec   : foamMultiRun\nnProcs : 2\n      Time = 5s\n      ExecutionTime = 1 s\n      End\n")
    (case / "log.foamRun").unlink()
    assert parallel._last_run(case).end == 5
    put(case / "log.reconstructPar", 30, "Exec   : reconstructPar\n      End\n      \n")
    assert parallel._finished(case, "reconstructPar") > 0


def test_restoring_the_initial_fields_undoes_what_was_set_in_parallel(case):
    put(case / "0.orig/U", 0, FIELD.format(0))
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10))
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 20, FIELD.format(3))
    assert parallel.unreconstructed(case)
    put(case / "0/U", 30, FIELD.format(0))
    assert not parallel.unreconstructed(case) and "0/U changed" in decide(case).note


def divided(case):
    """The case, divided by this module, so that there is a record."""
    for p in fields.processor_dirs(case):
        shutil.rmtree(p)
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 10))
    return case


def test_a_change_in_any_rank_counts(case):
    """setFields and refineMesh may leave the first subdomain as it is, and write the same again there."""
    divided(case)
    put(case / "processor0/0/U", 20, FIELD.format(0))
    assert not parallel.unreconstructed(case)
    put(case / "processor1/0/U", 20, FIELD.format(7))
    assert parallel.unreconstructed(case).fields == {"0": ["U"]}
    put(case / "0/p", 30, FIELD.format(1))
    action = decide(case)
    assert action.options == ["-fields"] and action.keep == ["U"]
    parallel.apply(case, action, False, divide(case, 40))
    assert "uniform 7" in (case / "processor1/0/U").read_text() and parallel.unreconstructed(case).fields == {"0": ["U"]}
    put(case / "constant/polyMesh/cellZones", 0, ZONES)
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/cellZones", 10, ZONES)
    parallel.apply(case, parallel.Action(["-force"]), False, divide(case, 50))
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/cellZones", 50, ZONES)
    known = parallel._Known(case, fields.processor_dirs(case))
    known.files["constant/polyMesh/cellZones"] = [parallel._stamp([case / "constant/polyMesh/cellZones"]), parallel._stamp(known.pieces("constant/polyMesh/cellZones"))]
    known.save()
    put(case / "processor1/constant/polyMesh/cellZones", 60, ZONES + " ")
    assert parallel.unreconstructed(case).zones == ["cellZones"]
    put(case / "processor1/constant/polyMesh/faces", 60, "refined")
    assert parallel.unreconstructed(case).mesh


@pytest.mark.parametrize("whole, parts", [
    ("internalField uniform 100000;\n{}", "internalField uniform 100005;\n{}"),
    ("internalField uniform 1;\n{}", "internalField uniform 1.0000001;\n{}"),
    ("{}", "{} "),
])
@pytest.mark.parametrize("walls, there", [
    ("type fixedValue; value uniform 1;", "type fixedValue; value nonuniform List<scalar> 2(1 5);"),
    ("type fixedGradient; gradient uniform 0;", "type fixedGradient; gradient uniform 500;"),
    ("type inletOutlet; phi phi; inletValue uniform 1;", "type inletOutlet; phi phi; inletValue uniform 2;"),
])
def test_every_value_counts_if_a_field_is_known_to_be_changed(case, whole, parts, walls, there):
    """What was set on faces, a small pulse on a large value, a gradient."""
    text = "FoamFile { class volScalarField; }\n%s\nboundaryField\n{\n    walls { %s }\n}\n"
    head = "internalField uniform 0;"
    put(case / "0/T", 1, text % (whole.format(head), walls))
    divided(case)
    assert not parallel.unreconstructed(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/T", 20, text % (parts.format(head), there if parts == "{} " else walls))
    assert parallel.unreconstructed(case).fields == {"0": ["T"]}


BOUNDARY = "FoamFile {{ class polyBoundaryMesh; }}\n{}\n(\n{}\n)\n"


def small_mesh(case, split=((0, 1), (2, 3))):
    """Four cells in a row, for two ranks: a wall and an outlet with a face for each cell, and three faces between them."""

    def write(root, at, points, owner, patches, **addressing):
        folder = root / "constant/polyMesh"
        body = "".join(f"    {n} {{ type {t}; nFaces {k}; startFace {i}; }}\n" for n, t, k, i in patches)
        files = {"points": [f"({x} 0 0)" for x in points], "owner": owner, "neighbour": [0], "faces": [f"for {owner}"], **addressing}
        for name, values in files.items():
            put(folder / name, at, f"FoamFile {{ object {name}; }}\n{len(values)}\n(\n" + "\n".join(map(str, values)) + "\n)\n")
        put(folder / "boundary", at, BOUNDARY.format(len(patches), body))

    write(case, 0, range(5), [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3], [("walls", "wall", 4, 3), ("outlet", "patch", 4, 7)])
    for i, cells in enumerate(split):
        a, b = cells
        write(
            case / f"processor{i}", 10, range(a, b + 2), [0, 0, 1, 0, 1, 1 if i == 0 else 0],
            [("walls", "wall", 2, 1), ("outlet", "patch", 2, 3), ("procBoundary", "processor", 1, 5)],
            cellProcAddressing=cells, pointProcAddressing=range(a, b + 2),
            faceProcAddressing=[a + 1, a + 4, b + 4, a + 8, b + 8, 2 if i == 0 else -2],
        )


def test_another_order_of_the_cells_is_another_mesh(case):
    """As after renumberMesh, which leaves the points as they are. reconstructPar would write the values into the wrong cells."""
    small_mesh(case)
    procs = fields.processor_dirs(case)
    assert parallel._same_mesh(case, procs, None)
    solve(case, 20, 5)
    owner = case / "constant/polyMesh/owner"
    put(owner, 30, owner.read_text().replace("0\n1\n2\n0\n1\n2\n3\n0\n1\n2\n3", "3\n2\n1\n3\n2\n1\n0\n3\n2\n1\n0"))
    put(case / "constant/polyMesh/faces", 30, "in another order")
    assert not parallel._same_mesh(case, procs, None)
    with pytest.raises(FoamError, match="got another mesh since"):
        decide(case)
    with pytest.raises(FoamError, match="cannot be reconstructed"):
        parallel.refuse_reconstruction(case)
    small_mesh(case)
    boundary = case / "constant/polyMesh/boundary"
    put(boundary, 31, boundary.read_text().replace("nFaces 4; startFace 3", "nFaces 3; startFace 3"))  # a face was moved to another patch
    assert not parallel._same_mesh(case, procs, None)


def test_patches_made_in_parallel(case):
    """createPatch may change nothing but the names and types."""
    small_mesh(case)
    parallel.apply(case, parallel.Action(["-fields"]), False, divide(case, 11))
    known = parallel._Known(case, fields.processor_dirs(case))
    names = [f"constant/polyMesh/{n}" for n in ("points", "faces", "boundary")]
    known.files |= {n: [parallel._stamp([case / n]), parallel._stamp(known.pieces(n))] for n in names}
    known.save()
    assert not parallel.unreconstructed(case)
    for i in (0, 1):
        p = case / f"processor{i}/constant/polyMesh/boundary"
        put(p, 20, p.read_text().replace("outlet", "outflow"))
    unique = parallel.unreconstructed(case)
    assert unique.mesh and unique.advice(True) == "reconstructParMesh -constant"


def test_patch_values_of_results_are_compared_through_the_addressing(case):
    small_mesh(case)
    text = "FoamFile {{ class volScalarField; }}\ninternalField uniform 0;\nboundaryField\n{{\n    walls {{ type calculated; value nonuniform List<scalar> {}({}); }}\n}}\n"
    put(case / "5/tau", 20, text.format(4, "1 2 3 4"))
    for i, values in enumerate(("1 2", "3 4")):
        put(case / f"processor{i}/5/tau", 30, text.format(2, values))
    assert not parallel.unreconstructed(case)
    put(case / "processor1/5/tau", 31, text.format(2, "3 5"))  # the shear stress was computed again: its inner values are all 0
    assert parallel.unreconstructed(case).fields == {"5": ["tau"]}


def test_particles_made_in_parallel(case):
    """mapFieldsPar puts them into the start time. They have no boundary conditions, but are not computed from anything."""
    for i in (0, 1):
        put(case / f"processor{i}/0/lagrangian/cloud/U", 20, "FoamFile { class vectorField; }\n2((0 0 0) (1 0 0))")
        put(case / f"processor{i}/0/Lagrangian/cloud/processorUniform/state", 20, "FoamFile { class dictionary; }")
    assert parallel.unreconstructed(case).fields == {"0": ["lagrangian/cloud/U"]}
    with pytest.raises(FoamError, match="initial fields that were changed in parallel .lagrangian/cloud/U"):
        decide(case, np=3)


@pytest.mark.parametrize("line", ['#include "../constant/settings"', 'entry { type fixedValue; #include "../constant/settings"\n}', '#include "$FOAM_CASE/constant/settings"', '#includeIfPresent "<constant>/settings"'])
def test_files_included_from_elsewhere(case, line):
    """decomposePar puts their content in place, so an edit has to be passed on like one of the field."""
    put(case / "constant/settings", 0, '#include "more"\nspeed 1;\n')
    put(case / "constant/more", 0, "x 1;")
    put(case / "0/U", 1, line + "\n" + FIELD.format("$speed"))
    os.utime(case / "log.decomposePar")
    assert not decide(case).rewrites
    put(case / "constant/more", 30, "x 2;")  # there is no record yet: the times tell
    assert "0/U changed" in decide(case).note
    divided(case)
    assert not decide(case).rewrites
    put(case / "constant/settings", 5, '#include "more"\nspeed 2;\n')
    assert "0/U changed" in decide(case).note
    parallel.apply(case, decide(case), False, divide(case, 40))
    assert not decide(case).rewrites
    (case / "constant/more").unlink()
    assert "0/U changed" in decide(case).note


def test_a_copy_with_new_times(tmp_path, case):
    """As `cp -r` makes it: neither a change in parallel nor an edit may be forgotten."""

    def copy(name):
        shutil.copytree(case, tmp_path / name, copy_function=shutil.copyfile, ignore=lambda *_: ["copy1", "copy2"])
        return tmp_path / name

    divided(case)
    put(case / "log.decomposePar", 11, "Time : 12:00:00\nEnd\n")
    parallel.apply(case, parallel.Action(["-force"]), False, lambda _: divide(case, 10)(["-fields"]))
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    parallel.remember(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 40, FIELD.format(7))
    assert parallel.unreconstructed(copy("copy1")).fields == {"0": ["U"]}
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    put(case / "5/U", 50, FIELD.format(2))
    assert decide(case).options == ["-fields"]
    action = decide(copy("copy2"))
    assert action.options == ["-fields"] and "5/U changed" in action.note


def test_the_record_of_a_case_that_somebody_else_has_divided(case):
    """It is made before the first parallel run, so that what that one changes is known, whatever happens to the times."""
    put(case / "0/T", 15, "added later")
    parallel.apply(case, parallel.Action(), False, pytest.fail)
    put(case / "processor1/0/U", 5, FIELD.format(7))  # the clock was set back
    assert parallel.unreconstructed(case).fields == {"0": ["U"]} and "0/T changed" in decide(case).note
    assert json.loads((case / "processor0" / parallel.RECORD).read_text())["files"].keys() == {
        "0/U", "0/p", *(f"constant/polyMesh/{n}" for n in ("points", "faces", "boundary"))
    }


def test_reconstructing_some_regions(case):
    """openfoam.com names the region once for all its times, openfoam.org in every line."""
    for region in ("air", "solid"):
        put(case / f"5/{region}/T", 20)
        put(case / f"processor0/5/{region}/T", 30)
        put(case / f"processor1/5/{region}/T", 30)
    assert parallel.unreconstructed(case).fields == {"5": ["air/T", "solid/T"]}
    com = "Exec   : reconstructPar -regions (air)\nOPENFOAM=2512\nUsing regions: (air)\nReconstructing fields\nregion=air\nTime = 5\n\n    Reconstructing volScalarFields\n\n        T\n\nEnd\n"
    org = "Exec   : reconstructPar -regions '(air)'\n      Time = 5s\nair   \nair       Reconstructing volScalarFields\nair   \nair           T\n      End\n"
    put(case / "5/air/T", 40)
    for k, log in enumerate((com, org)):
        put(case / "log.reconstructPar", 41 + k, log)
        assert parallel.unreconstructed(case).fields == {"5": ["solid/T"]}
    put(case / "log.reconstructPar", 45, "Exec   : reconstructPar -region air\nTime = 5\n        T\nEnd\n")
    assert parallel.unreconstructed(case).fields == {"5": ["solid/T"]}


def test_a_division_that_was_interrupted_is_finished_first(case):
    """The server was killed, or the sequence stopped, while the edited fields were being divided."""
    divided(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 20, FIELD.format(7))
    put(case / "0/U", 30, FIELD.format(2))
    (case / "elsewhere").mkdir()

    class Killed(BaseException):
        pass

    def decompose(options):
        divide(case, 35)(options)
        shutil.copytree(case, case / "elsewhere/killed", ignore=lambda *_: ["elsewhere"])
        raise Killed

    with pytest.raises(Killed):
        parallel.apply(case, decide(case), False, decompose)
    case = case / "elsewhere/killed"
    assert (case / "processor1/0/.kept.p").is_file()
    assert parallel.unreconstructed(case).fields == {"0": ["p"]}
    for np, app in ((3, "foamRun"), (2, "reconstructPar")):
        with pytest.raises(FoamError, match="interrupted: run checkMesh with np=2"):
            parallel.refuse_reconstruction(case, ["-withZero"]) if app == "reconstructPar" else decide(case, np=np)
    parallel.refuse_reconstruction(case)  # later times are not concerned
    action = decide(case, app="checkMesh")
    assert action.options == ["-fields"] and action.keep == ["p"] and "had been interrupted" in action.note
    parallel.apply(case, action, False, divide(case, 50))
    assert "uniform 7" in (case / "processor1/0/p").read_text() and "uniform 2" in (case / "processor1/0/U").read_text()
    assert not decide(case).rewrites and "reconstructPar -withZero" in parallel.unreconstructed(case).ways(False)
    parallel.refuse_reconstruction(case, ["-withZero"])


def test_a_finite_area_mesh_that_was_made_again(case):
    put(case / "constant/finite-area/faMesh/faceLabels", 0, "800")
    assert "the mesh is new" in decide(case).note  # it is not in processor*/ yet
    divided(case)
    assert not decide(case).rewrites
    put(case / "constant/finite-area/faMesh/faceLabels", 20, "400")
    assert "the mesh is new" in decide(case).note


def test_results_of_the_collated_file_handler_beside_the_mesh(case):
    """A solver was started with `-fileHandler collated` after decomposePar without it."""
    divided(case)
    put(case / "processors2/5/U", 20)
    put(case / "processors2/5/p", 20)
    procs = fields.processor_dirs(case)
    assert [p.name for p in procs] == ["processors2", "processor0", "processor1"] and fields.subdomains(procs) == 2
    assert parallel.split_times(procs) == ["0", "5"] and str(parallel.unreconstructed(case)) == "results for times ['5']"
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    assert not decide(case).rewrites
    put(case / "system/controlDict", 0, "startFrom startTime; startTime 0;")
    put(case / "0/U", 30, FIELD.format(2))
    assert decide(case).options == ["-fields"]
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    put(case / "5/p", 21)
    put(case / "log.reconstructPar", 22, joined(5, names=["p"]))
    put(case / "5/p", 30, FIELD.format(2))  # the solver goes on from processors2/5
    assert decide(case).options == ["-fields", "-time", "5", "-fileHandler", "collated"] or decide(case).options == ["-fields", "-fileHandler", "collated"]
    put(case / "processor1/constant/polyMesh/faces", 40, "refined")
    assert parallel.unreconstructed(case).mesh


def test_initial_fields_of_the_collated_file_handler(case):
    """setFields was started with it: reconstructPar would take the older ones from processor0, processor1, ..."""
    divided(case)
    put(case / "processors2/0/U", 20, FIELD.format(3))
    put(case / "processors2/0/p", 20, FIELD.format(0))
    assert parallel.unreconstructed(case).advice(True).startswith("reconstructPar -withZero -time 0 -fields '(U")
    assert parallel.unreconstructed(case).advice(True).endswith(")' -fileHandler collated")


def test_the_output_of_a_script_is_that_of_several_programs(case):
    """Its log ended when the last one did, not when decomposePar had finished."""
    (case / "log.decomposePar").rename(case / "log.Allrun")
    text = "FoamFile {{ class volScalarField; }}\n" + FIELD
    put(case / "0/U", 1, text.format(0))
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 12, text.format(3))
    put(case / "log.Allrun", 60, "Exec   : decomposePar -force\nEnd\nExec   : setFields -parallel\nEnd\nExec   : reconstructPar\nTime = 5\n    p\nEnd\n")
    (call,) = parallel._calls(case)
    assert call.app == "reconstructPar" and "p" in call.wrote["5"]
    assert parallel.unreconstructed(case).fields == {"0": ["U"]}


def test_a_mapped_mesh_needs_conditions_between_the_ranks(case):
    """renumberMesh reads the fields that a mesher's decomposition has copied undivided."""
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/boundary", 10, "1\n(\n procBoundary0to1 { type processor; nFaces 4; }\n)")
    assert "added conditions" in parallel.apply(case, decide(case, app="renumberMesh"), False, pytest.fail)
    assert parallel.apply(case, decide(case, app="checkMesh"), False, pytest.fail) is None


FILE = "FoamFile {{ class volScalarField; }}\ninternalField {};\nboundaryField\n{{\n{}}}\n"
ZERO = "    {} {{ type zeroGradient; }}\n"
ORG = "Exec   : reconstructPar {}\nTime = 5s\n\nReconstructing meshes\n\n        U\n        p\nEnd\n"


def put_together(case, at):
    """What openfoam.com's reconstructParMesh does. (The cells of `small_mesh` have been numbered rank by rank before.)"""
    small_mesh(case)
    for name in ("points", "faces", "boundary", "owner"):
        os.utime(case / "constant/polyMesh" / name, (NOW + at, NOW + at))
    put(case / "log.reconstructParMesh", at + 1, "OPENFOAM=2512\nExec   : reconstructParMesh -constant\nEnd\n")


def test_values_for_every_cell_after_the_mesh_was_put_together(case):
    """Those of the case are in the old order then, although there are as many: they must not replace the ones in processor*/."""
    small_mesh(case)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    for i, values in enumerate(("1 2", "3 4")):
        put(case / f"processor{i}/0/T", 10, FILE.format(f"nonuniform List<scalar> 2({values})", ZERO.format('".*"')))
    assert not parallel.unreconstructed(case)
    for i in (0, 1):
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "with baffles")
        put(case / f"processor{i}/constant/polyMesh/boundary", 20, "1\n(\n baffles { type wall; nFaces 4; startFace 3; }\n)")
    assert parallel.unreconstructed(case).advice(True) == "reconstructParMesh -constant, then reconstructPar -withZero -time 0 -fields '(T)',"
    put_together(case, 30)
    unique = parallel.unreconstructed(case)
    assert unique.fields == {"0": ["T"]} and "old order of the cells" in str(unique) and unique.advice(True) == "reconstructPar -withZero -time 0 -fields '(T)'"
    put(case / "0/U", 40, FIELD.format(2))
    action = decide(case)
    assert action.options == ["-fields"] and action.keep == ["T"]
    put(case / "0/T", 50, FILE.format("nonuniform List<scalar> 4(1 2 3 4)", ""))  # reconstructPar has done it
    put(case / "log.reconstructPar", 51, joined(0, names=["T", "U", "p"]))
    assert not parallel.unreconstructed(case)


def test_a_field_of_the_old_order_stays_one_after_an_edit(case):
    """set_dict of a boundary condition does not put the values into the order of the new mesh."""
    small_mesh(case)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    for i, values in enumerate(("1 2", "3 4")):
        put(case / f"processor{i}/0/T", 10, FILE.format(f"nonuniform List<scalar> 2({values})", ZERO.format('".*"')))
    assert not parallel.in_old_order(case, case / "0/T")
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "the same mesh, written by topoSet or a mesher")
    put_together(case, 30)
    assert parallel.in_old_order(case, case / "0/T") and not parallel.in_old_order(case, case / "0/U")  # which is uniform
    put(case / "0/T", 50, (case / "0/T").read_text())
    assert not parallel.in_old_order(case, case / "0/T")  # so its age has to stay what it was


def test_fields_that_fit_no_mesh(case):
    """refineMesh and createPatch in parallel leave behind what they do not read: then no program can read it any more."""
    small_mesh(case)
    for name, entry in (("T", '".*"'), ("S", "walls")):
        put(case / "0" / name, 5, FILE.format("uniform 1", ZERO.format(entry)))
        for i in (0, 1):
            put(case / f"processor{i}/0/{name}", 10, FILE.format("uniform 1", ZERO.format(entry)))

    def refine():
        for i in (0, 1):
            put(case / f"processor{i}/constant/polyMesh/faces", 20, "made in parallel")
            put(case / f"processor{i}/constant/polyMesh/owner", 20, 'FoamFile\n{\n    note "nCells: 3  nFaces: 9";\n}\n')

    for i in (0, 1):
        put(case / f"processor{i}/0/T", 15, FILE.format("nonuniform List<scalar> 2(1 2)", ZERO.format('".*"')))
        put(case / f"processor{i}/0/S", 15, FILE.format("nonuniform List<scalar> 3(1 2 3)", ZERO.format("walls")))
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
    assert parallel.unreconstructed(case).fields == {"0": ["T"]}  # S has never had an entry for the outlet
    refine()
    unique = parallel.unreconstructed(case)
    assert unique.mesh and not unique.fields and unique.unfit == ["0/S", "0/T"]  # no entry for the outlet; two values for three cells
    assert unique.advice(True) == "reconstructParMesh -constant" and "0/S, 0/T in processor*/ cannot be kept" in unique.ways(True)
    put_together(case, 30)
    refine()
    for i in (0, 1):
        put(case / f"processor{i}/0/finite-area/h", 25, FILE.format("uniform 1", ZERO.format("side")).replace("vol", "area"))
    put(case / "0/finite-area/h", 5, FILE.format("uniform 0", ZERO.format("side")).replace("vol", "area"))
    assert parallel.unreconstructed(case).fields == {"0": ["finite-area/h"]}  # whose patches are those of another mesh
    shutil.rmtree(case / "0/finite-area")
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}/0/finite-area")
    unique = parallel.unreconstructed(case)
    assert unique.unfit == ["0/S", "0/T"] and "initial fields that were changed in parallel before the mesh was (0/S, 0/T)" in str(unique)
    assert "give it a uniform internalField" in unique.ways(True) and "run reconstructPar" not in unique.ways(True)


def test_values_for_another_number_of_cells_are_not_divided(case):
    """decomposePar would stop at them, by then with a part of its work done."""
    small_mesh(case)
    put(case / "constant/polyMesh/owner", 0, 'FoamFile { note "nPoints: 5  nCells: 4  nFaces: 11  nInternalFaces: 3"; }\n1\n(\n0\n)\n')
    put(case / "0/T", 40, FILE.format("nonuniform List<scalar> 3(1 2 3)", ZERO.format("walls")))
    with pytest.raises(FoamError, match="0/T has values for 3 cells, but the mesh has 4"):
        parallel.apply(case, decide(case), False, pytest.fail)
    assert (case / "processor1/0/U").is_file()
    put(case / "0/T", 41, FILE.format("nonuniform List<scalar> 4(1 2 3 4)", ZERO.format("walls")))
    for name in ("0/cellDist", "0/coarse/T"):  # decomposePar does not read these
        put(case / name, 41, FILE.format("nonuniform List<scalar> 3(1 2 3)", ZERO.format("walls")))
    assert parallel.apply(case, decide(case), False, divide(case, 50))


def test_fields_in_the_order_of_an_earlier_mesh(case):
    """A mesh made in parallel has its cells rank by rank once it is put together. OpenFOAM does not notice that a field of the case does not follow."""
    small_mesh(case)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    put(case / "1/T", 6, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    for i in (0, 1):
        shutil.move(case / f"processor{i}/0", case / f"processor{i}/2")
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "with baffles")
        put(case / f"processor{i}/constant/polyMesh/boundary", 20, "1\n(\n baffles { type wall; nFaces 4; startFace 3; }\n)")
    put(case / "2/U", 7)
    unique = parallel.unreconstructed(case)
    assert unique.mesh and unique.apart == ["0", "1"]
    assert "As reconstructParMesh numbers the cells anew, the fields of time 0, 1, which only the case has, will not fit the mesh any more" in unique.ways(True)
    assert "As reconstructPar numbers the cells anew, the fields of time 0, 1," in unique.ways(False)
    assert parallel.in_wrong_cells(case, True) is None
    put_together(case, 30)
    for _ in range(2):
        assert "WARNING: 0/T: written before reconstructParMesh" in parallel.in_wrong_cells(case, True)
        assert "0/T, 1/T: written" in parallel.in_wrong_cells(case, True, ["0", "1", "2"]) and parallel.in_wrong_cells(case, True, []) is None
        assert parallel.in_wrong_cells(case, False, ["1"], ["T"]) is None
        for p in fields.processor_dirs(case):  # the logs tell it as well when these are gone
            shutil.rmtree(p)
    for app in ("icoFoam", "decomposePar"):
        _, steps = sequence(case, {"app": app, "argv": python("print('End')")}, com=True)
        assert "0/T: written before" in steps[-1]["note"]
    put(case / "0/T", 50, FILE.format("nonuniform List<scalar> 4(1 2 3 4)", ZERO.format('".*"')))
    assert parallel.in_wrong_cells(case, True) is None
    _, steps = sequence(case, {"app": "icoFoam", "argv": python("print('End')")}, com=True)
    assert "note" not in steps[-1]


def test_openfoam_org_numbers_the_cells_as_well(case):
    small_mesh(case)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    put(case / "0/cellLevel", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))  # nobody reads that
    put_together(case, 30)
    (case / "log.reconstructParMesh").unlink()
    put(case / "log.reconstructPar", 31, "Exec   : reconstructPar -withZero\nTime = 0s\n\n        U\nEnd\n")
    assert parallel.in_wrong_cells(case, False) is None  # no mesh was put together
    put(case / "log.reconstructPar", 32, "Exec   : reconstructPar -constant\nTime = constant\n\nTime = 5s\n\n        U\nEnd\n")
    assert parallel.in_wrong_cells(case, False) is None  # nor here: it has its addressing, so that it was only read
    put(case / "log.reconstructPar", 33, "Exec   : reconstructPar -constant\nReconstructing meshes\nEnd\n")
    assert "WARNING: 0/T: written before reconstructPar put" in parallel.in_wrong_cells(case, False)


def test_only_the_mesh_of_a_time_was_put_together(case):
    """By openfoam.org's reconstructPar, for a solver with an adaptive mesh. It begins with that of the first time before it names the time."""
    small_mesh(case)
    field = FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"'))
    put(case / "0/T", -5, field)
    for t in ("5", "7"):
        put(case / t / "T", 20, field)
        for name in ("faces", "boundary"):
            put(case / t / "polyMesh" / name, 30, (case / "constant/polyMesh" / name).read_text())
    log = "Exec   : reconstructPar\nReconstructing meshes\n\nTime = 5s\n\n        U\nTime = 6s\n\n        U\n{}End\n"
    put(case / "log.reconstructPar", 31, log.format(""))
    assert parallel._put_together(case) < 0 and [c.meshes for c in parallel._calls(case) if c.mesh] == [{"5"}]
    assert parallel.in_wrong_cells(case, False) is None
    assert parallel.in_wrong_cells(case, False, ["5", "7"]).startswith("WARNING: 5/T: written before")
    put(case / "log.reconstructPar", 32, log.format("Time = 7s\n\nReconstructing meshes\n\n        U\n"))
    assert parallel.in_wrong_cells(case, False, ["5", "7"]).startswith("WARNING: 5/T, 7/T: written before")
    shutil.rmtree(case / "5/polyMesh")
    assert parallel._put_together(case) > 0  # then it was that in constant/


def test_what_tells_the_order_of_the_cells_outlasts_later_logs(case):
    """openfoam.org's reconstructPar also runs after every parallel run, and only the log before the last one is kept."""
    small_mesh(case)
    put(case / "0/T", -5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    put(case / "log.reconstructPar", 5, "Exec   : reconstructPar -constant\nReconstructing meshes\nEnd\n")
    for k in (1, 2, 3):
        parallel.remember(case)
        os.replace(case / "log.reconstructPar", case / "log.reconstructPar.1")
        put(case / "log.reconstructPar", 10 * k, joined(k))
        assert "WARNING: 0/T: written before" in parallel.in_wrong_cells(case, False), k
    for p in fields.processor_dirs(case):
        shutil.rmtree(p)
    assert parallel.in_old_order(case, case / "0/T")  # so that set_dict keeps its age
    warned = [app for app in ("renumberMesh", "createPatch", "foamRun", "decomposePar", "checkMesh", "setFields") if _sequence.warning({"app": app}, case, False)]
    assert warned == ["renumberMesh", "createPatch", "foamRun", "decomposePar"]
    put(case / "constant/polyMesh/faces", 50)  # blockMesh
    parallel.remember(case)
    assert parallel.in_wrong_cells(case, False) is None


def test_logs_of_another_user(case):
    solve(case, 20, 5)
    (case / "log.other").write_text("Exec   : reconstructPar\nEnd\n")
    (case / "log.other").chmod(0)
    assert parallel.unreconstructed(case).fields and parallel.in_wrong_cells(case, True) is None
    assert find_solver_log(case) == case / "log.foamRun"


def test_the_mesh_of_a_restart_is_that_of_an_earlier_time(case):
    """openfoam.com's decomposePar divides it into the time that it begins with, for which the case has none of its own."""
    small_mesh(case)
    shutil.copytree(case / "constant/polyMesh", case / "3/polyMesh")
    for i in (0, 1):
        shutil.copytree(case / f"processor{i}/constant/polyMesh", case / f"processor{i}/5/polyMesh")
        put(case / f"processor{i}/5/U", 12, FIELD.format(1))
    put(case / "5/U", 9, FIELD.format(1))
    assert parallel.newer_meshes(case, fields.processor_dirs(case)) == []
    owner = case / "processor1/5/polyMesh/owner"
    put(owner, 10.01, owner.read_text().replace("\n1\n", "\n0\n"))  # another mesh
    assert parallel.newer_meshes(case, fields.processor_dirs(case)) == ["5"]


def test_how_to_bring_the_newest_results_into_the_case(case):
    procs = fields.processor_dirs(case)
    solve(case, 20, 5)
    assert [parallel.merging(case, procs, com) for com in (False, True)] == ["reconstructPar"] * 2
    for p in procs:
        put(p / "constant/polyMesh/faces", 15, "made by snappyHexMesh")
        (p / "constant/polyMesh/cellProcAddressing").unlink()
    assert parallel.merging(case, procs, False) == "reconstructPar -constant"
    assert parallel.merging(case, procs, True) == "reconstructParMesh -constant, then reconstructPar"


def test_how_to_bring_initial_fields_into_the_case(case):
    """After setFields on two ranks: a plain reconstructPar does nothing about them (openfoam.org), or stops."""
    procs = fields.processor_dirs(case)
    for p in procs:
        put(p / "0/p", 20, FIELD.format(1))
    assert [parallel.merging(case, procs, com) for com in (False, True)] == ["reconstructPar -withZero -time 0 -fields '(p)'"] * 2


def test_a_refined_mesh_that_has_lost_its_addressing(case):
    """openfoam.org's solvers remove it if they refine in the first step of a restart. reconstructPar cannot read that time any more."""
    procs = fields.processor_dirs(case)
    solve(case, 20, 5)
    reconstruct(case, 25, 5)
    for root in (case, *procs):
        for n in ("points", "faces", "boundary", *(("pointProcAddressing", "cellProcAddressing") if root != case else ())):
            put(root / "5/polyMesh" / n, 21, "refined")
    solve(case, 30, 10)
    assert parallel.merging(case, procs, False) == "reconstructPar"
    for p in procs:
        (p / "5/polyMesh/pointProcAddressing").unlink()
    assert parallel.merging(case, procs, False) == "reconstructPar -newTimes"
    assert "run reconstructPar -newTimes first" in parallel.unreconstructed(case, procs).ways(False)


def test_a_mesh_file_without_its_end(case):
    """What a program leaves that was stopped while it wrote. That in processor*/ may be the only good one then."""
    small_mesh(case)
    procs = fields.processor_dirs(case)
    whole = case / "constant/polyMesh/points"
    packed, text = whole.with_name("points.gz"), whole.read_bytes()
    parallel.refuse_cut_off(case, "Nothing was deleted")
    for end in (b"", b"\n\n// ***** //\n", b"\r\n"):
        whole.write_bytes(text + end)
        assert parallel._whole(whole)
    whole.write_bytes(b"FoamFile { format binary; }\n0\n\n// ***** //\n")
    assert parallel._whole(whole)
    for damaged in (text[:-4], b""):
        whole.write_bytes(damaged)
        with pytest.raises(FoamError, match="Nothing was deleted: constant/polyMesh/points is incomplete"):
            parallel.refuse_cut_off(case, "Nothing was deleted")
    whole.unlink()
    packed.write_bytes(gzip.compress(text))
    parallel.refuse_cut_off(case, "Nothing was deleted")
    assert parallel._same_mesh(case, procs, None)
    solve(case, 20, 5)
    packed.write_bytes(gzip.compress(text)[:-12])
    os.utime(packed, (NOW + 30, NOW + 30))
    assert not parallel._same_mesh(case, procs, None) and parallel.merging(case, procs, False)  # list_cases asks for this
    with pytest.raises(FoamError, match=r"Nothing was started: constant/polyMesh/points.gz is incomplete.*Make that of the case again first"):
        parallel.apply(case, parallel.Action(["-force"]), False, lambda options: pytest.fail("decomposePar was started"))
    assert all((p / "5/U").is_file() for p in procs)


def test_fields_for_another_number_of_cells(case):
    for p in fields.processor_dirs(case):
        shutil.rmtree(p)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 8(1 2 3 4 5 6 7 8)", ZERO.format('".*"')))
    put(case / "0/phi", 5, FILE.format("nonuniform List<scalar> 4(1 2 3 4)", "").replace("volScalar", "surfaceScalar"))
    put(case / "0/cellLevel", 5, FILE.format("nonuniform List<scalar> 4(1 2 3 4)", ""))
    assert parallel.from_other_mesh(case) is None
    make_mesh(case, 10, cells=16)
    text, names = parallel.from_other_mesh(case)
    assert names == ["T"] and text.startswith("0/: T has values for 8 cells, but the mesh has 16: it was made again")
    shutil.move(case / "constant/polyMesh", case / "0/polyMesh")
    assert parallel.from_other_mesh(case)[0].startswith("0/: T has values for 8 cells, but the mesh in 0/polyMesh has 16: they are not from that mesh. Make")


def test_the_mesh_that_a_solver_has_made_after_the_field(case):
    """Of an adaptive mesh, some while after: a later reconstructParMesh, of other times, has nothing to do with it."""
    small_mesh(case)
    for t, at in (("5", 20), ("7", 40)):
        put(case / t / "alpha.water", at, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
        for name in ("faces", "boundary"):
            put(case / t / "polyMesh" / name, at + 0.3, (case / "constant/polyMesh" / name).read_text())
    log = "OPENFOAM=2512\nExec   : reconstructParMesh\nTime = {}\n\nWriting merged mesh\nEnd\n"
    put(case / "log.reconstructParMesh", 50, log.format(7))
    assert "WARNING: 7/alpha.water: written before" in parallel.in_wrong_cells(case, True, ["5", "7"])
    assert not any(c.wrote for c in parallel._calls(case))  # the results are not from it
    put(case / "log.reconstructParMesh", 51, log.format(9))
    assert parallel.in_wrong_cells(case, True, ["5", "7"]) is None


def test_a_parallel_run_from_fields_in_the_order_of_an_earlier_mesh(case):
    small_mesh(case)
    put(case / "0/T", 5, FILE.format("nonuniform List<scalar> 4(3 1 4 2)", ZERO.format('".*"')))
    for i in (0, 1):
        shutil.move(case / f"processor{i}/0", case / f"processor{i}/2")
    put(case / "2/U", 11)
    put(case / "2/p", 11)
    put_together(case, 30)
    assert "WARNING: 0/T: written before" in parallel.apply(case, decide(case), True, divide(case, 50))
    for app in ("foamRun", "checkMesh"):  # whatever makes the decomposition from which the solver will start
        for p in fields.processor_dirs(case):
            shutil.rmtree(p)
        assert "WARNING: 0/T: written before" in parallel.apply(case, decide(case, app=app), True, divide(case, 60))


def test_a_second_mesh_after_the_first_was_put_together(case):
    """The record still held the files from before the first one, so that the case seemed to have got another mesh."""
    small_mesh(case)
    parallel.apply(case, parallel.Action(["-fields"]), False, divide(case, 11))
    known = parallel._Known(case, fields.processor_dirs(case))
    names = [f"constant/polyMesh/{n}" for n in ("points", "faces", "boundary")]
    known.files |= {n: [parallel._stamp([case / n], [(1, 1)]), parallel._stamp(known.pieces(n), [(1, 1), (1, 1)])] for n in names}  # of an earlier mesh
    known.save()
    put_together(case, 30)
    parallel.apply(case, parallel.Action(), False, pytest.fail)
    for i in (0, 1):
        for n in ("points", "faces"):
            put(case / f"processor{i}/constant/polyMesh/{n}", 40, "refined once more")
    assert not decide(case).rewrites and parallel.unreconstructed(case).mesh


def test_a_new_set_in_the_case_does_not_replace_a_mesh(case):
    """topoSet without np, then refineMesh in parallel: that goes on from the mesh in processor*/, which nobody has made again."""
    divided(case)
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 20, cells=9)
    put(case / "system/topoSetDict", 0, "actions ( { name c0; } );")
    put(case / "constant/polyMesh/sets/c0", 30)
    with pytest.raises(FoamError, match="its patches, zones or sets, was made again.*a mesh that was made in parallel"):
        decide(case, app="refineMesh")


@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_reconstruction_that_was_stopped(case, suffix):
    """The file it was writing is newer than its pieces, but holds only a part of them."""
    text = FILE.format("uniform 1", ZERO.format("walls")).encode()
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    put(case / "log.reconstructPar", 33, joined(5).removesuffix("End\n"))
    for root in (case, case / "processor0", case / "processor1"):
        put(root / "5/p", 31 if root == case else 20, FILE.format("uniform 1", ZERO.format("walls")))
        p = root / ("5/U" + suffix)
        (root / "5/U").unlink()
        p.write_bytes(gzip.compress(text) if suffix else text)
        os.utime(p, (NOW + (31 if root == case else 20),) * 2)
    assert not parallel.unreconstructed(case)
    p = case / ("5/U" + suffix)
    p.write_bytes(p.read_bytes()[:-20])
    os.utime(p, (NOW + 32, NOW + 32))
    unique = parallel.unreconstructed(case)
    assert unique.fields == {"5": ["U"]} and not unique.edited


def test_a_mesh_in_a_time_directory_that_was_made_again(case):
    """refineMesh without -overwrite."""
    shutil.copytree(case / "0", case / "5")
    put(case / "system/controlDict", 0, "startFrom startTime; startTime 5;")
    put(case / "5/polyMesh/faces", 5, "refined")
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
    parallel.apply(case, decide(case), False, divide(case, 10, start="5"))
    for i in (0, 1):
        put(case / f"processor{i}/5/polyMesh/faces", 10, "refined")
    assert not decide(case).rewrites
    put(case / "5/polyMesh/faces", 30, "refined more")
    assert "the mesh is new" in decide(case).note
    with pytest.raises(FoamError, match="cannot be reconstructed"):
        parallel.refuse_reconstruction(case)
    put(case / "log.reconstructParMesh", 31, "Exec   : reconstructParMesh\nEnd\n")  # it was this that wrote it
    assert not decide(case).rewrites
    parallel.refuse_reconstruction(case)


def test_a_finer_mesh_in_a_time_directory(case):
    """refineMesh without -overwrite: reconstructPar would fill the cells that processor*/ do not have with zeros."""
    for name in ("points", "faces", "boundary"):
        put(case / "5/polyMesh" / name, 15, "refined")
    put(case / "5/polyMesh/owner", 15, 'FoamFile\n{\n    note "nCells: 64  nFaces: 9";\n}\n')
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    with pytest.raises(FoamError, match="another mesh at time 5 .*move it to constant/polyMesh"):
        decide(case)
    put(case / "system/controlDict", 0, "startFrom startTime; startTime 0;")
    solve(case, 20, 5, 10)
    put(case / "7/U", 30)
    with pytest.raises(FoamError, match=r"at time 5 the case has another mesh.*copy the case .* its results for time 7 are not in processor\*/"):
        parallel.refuse_reconstruction(case)
    for i in (0, 1):
        put(case / f"processor{i}/5/polyMesh/faces", 20, "refined as well")
    parallel.refuse_reconstruction(case)


def test_an_adaptive_mesh_of_a_serial_run(case):
    """A solver puts its mesh into the time directory, too, and the fields for it: a parallel run can start from there."""
    for name in ("points", "faces", "boundary"):
        put(case / "5/polyMesh" / name, 25, "refined")
    put(case / "5/polyMesh/owner", 25, 'FoamFile\n{\n    note "nCells: 64  nFaces: 9";\n}\n')
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    put(case / "5/cellLevel", 25)  # from snappyHexMesh
    with pytest.raises(FoamError, match="another mesh at time 5"):
        decide(case)
    solve(case, 25, 5, np=1)
    action = decide(case)
    assert action.options == ["-force"] and "re-decomposed: the run starts from time 5, which only the case has" in action.note
    solve(case, 40, 2)  # a shorter parallel run from 0, which leaves time 5 of the earlier one
    assert not decide(case).rewrites and parallel.start_time(case, fields.time_dirs(case)) == "5"


def test_a_field_made_by_set_expr_fields(case):
    """It has `calculated` patches, like fields that are computed for output."""
    text = FILE.format("uniform 1", "    walls { type calculated; }\n")
    for i in (0, 1):
        put(case / f"processor{i}/0/Q", 20, text)
    assert not parallel.unreconstructed(case)
    put(case / "system/setExprFieldsDict", 0, "expressions ( Q { field Q; create yes; } );")
    assert parallel.unreconstructed(case).fields == {"0": ["Q"]}


def test_a_division_is_finished_although_the_case_went_on_in_serial(case):
    divided(case)
    known = parallel._Known(case, fields.processor_dirs(case))
    known.dividing = "0"
    known.files["0/U"] = parallel._AGAIN
    known.save()
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 20, FIELD.format(7))
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    solve(case, 30, 5, np=1)
    with pytest.raises(FoamError, match="run checkMesh with np=2 first"):
        decide(case)
    assert decide(case, app="checkMesh").options == ["-fields", "-time", "0"]


def test_programs_that_may_read_an_edited_field(case):
    divided(case)
    put(case / "0/U", 30, FIELD.format(5))
    assert not decide(case, app="checkMesh").note
    action = decide(case, app="postProcess")
    assert not action.rewrites and "changed in the case since it was decomposed: 0/U" in action.note
    put(case / "system/topoSetDict", 0, "source boxToCell;")
    assert not decide(case, app="topoSet").rewrites
    put(case / "system/topoSetDict", 0, "source fieldToCell; field U;")
    assert decide(case, app="topoSet").options == ["-force"]


def test_advice_that_leaves_edits_alone(case):
    """reconstructPar writes what is in processor*/ over them."""
    solve(case, 20, 5, 10)
    reconstruct(case, 30, 10)
    put(case / "10/U", 40, FIELD.format(3))
    unique = parallel.unreconstructed(case)
    assert unique.absent == ["5"] and unique.edited == ["10/U"] and unique.advice(False) == "reconstructPar -newTimes"
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 30, FIELD.format(7))
    put(case / "0/U", 40, FIELD.format(3))
    unique = parallel.unreconstructed(case)
    assert unique.edited == ["0/U", "10/U"] and "repeat your edit" not in unique.ways(False)
    assert unique.advice(False) == "reconstructPar -newTimes, then reconstructPar -withZero -time 0 -fields '(p)',"  # each leaves the edits alone
    reconstruct(case, 50, 5, 10)
    unique = parallel.unreconstructed(case)
    assert unique.advice(False) == "reconstructPar -withZero -time 0 -fields '(p)'" and "repeat your edit" not in unique.ways(False)
    assert "0/U" in parallel.overwritten(case, ["-withZero"]) and parallel.overwritten(case, []) is None
    for options, warned in (
        (["-withZero", "-fields", "(p)"], False), (["-withZero", "-fields", "(p U)"], True), (["-time", "0"], True), (["-time", "5:"], False),
        (["-time", "0:5"], True), (["-time", "'4,10'"], False), (["-withZero", "-latestTime"], False), (["-withZero", "-newTimes"], False), (["-noFields"], False),
    ):
        assert bool(parallel.overwritten(case, options)) == warned, options


def test_an_adaptive_mesh_is_divided_from_the_time_it_is_from(case):
    """openfoam.org: 'Decomposition must start from this earlier time'."""
    for t in (5, 10):
        solve(case, 20 + t, t, np=1, log=False)
    put(case / "5/polyMesh/faces", 25, "refined")
    put(case / "system/controlDict", 0, "startFrom latestTime;")
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
    assert decide(case).options == ["-force", "-time", "5:10"]
    assert parallel.decide(case, 2, "interFoam", True).options == ["-force"]
    put(case / "10/polyMesh/faces", 30, "refined")
    assert decide(case).options == ["-force"]


def test_the_mesh_of_an_earlier_run_is_in_the_way(case):
    """An adaptive mesh changes at other times in every run."""
    solve(case, 20, 5, 10, np=1, log=False)
    put(case / "5/polyMesh/faces", 20, "refined")
    solve(case, 40, 5, 10)
    unique = parallel.unreconstructed(case)
    assert unique.stale == ["5"] and "clean_case(keep_processor=true) first" in unique.ways(True)
    with pytest.raises(FoamError, match="mesh of an earlier run at time 5"):
        parallel.refuse_reconstruction(case)
    for i in (0, 1):
        put(case / f"processor{i}/5/polyMesh/faces", 40, "refined")
    unique = parallel.unreconstructed(case)
    assert not unique.stale and unique.remeshed == ["5"] and "clean_case" not in unique.ways(True).partition("To drop")[0]
    parallel.refuse_reconstruction(case, com=True)  # reconstructParMesh writes it again
    put(case / "7/U", 45)
    assert parallel.unreconstructed(case).lost == ["7"] and "results for time 7 are not in processor*/" in parallel.unreconstructed(case).ways(False)
    with pytest.raises(FoamError, match="mesh of an earlier run at time 5"):
        parallel.refuse_reconstruction(case, com=False)


def test_the_points_of_an_earlier_run_are_in_the_way(case):
    """Of a moving mesh, before blockMesh made another one: 'Point motion detected but number of points ... does not correspond to'."""
    solve(case, 20, 5, 10, np=1, log=False)
    solve(case, 40, 5, 10)
    for n, stale in ((9, []), (12, ["5"])):  # the mesh of the case has 9
        put(case / "5/polyMesh/points", 20, f"FoamFile\n{{\n    object points;\n}}\n// * * //\n\n{n}\n(\n(0 0 0)")
        assert parallel.unreconstructed(case).stale == stale
    with pytest.raises(FoamError, match="mesh of an earlier run at time 5"):
        parallel.refuse_reconstruction(case)


def test_a_mesh_that_openfoam_org_puts_together_unasked(case):
    """Its reconstructPar does so if a parallel program has left no addressing, also without -constant."""
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 20, cells=4)
        (case / f"processor{i}/constant/polyMesh/cellProcAddressing").unlink()
    solve(case, 30, 5)
    make_mesh(case, 40)
    reconstruct(case, 41, 5)
    put(case / "log.reconstructPar", 42, ORG.format("-latestTime"))
    assert not decide(case).rewrites


def test_patches_and_regions_made_after_the_fields_were_divided(case):
    """decomposePar leaves out what the mesh does not have, so the solver would not find it."""
    walls = "walls { type wall; nFaces 4; startFace 3; }"
    put(case / "0/T", 1, FILE.format("uniform 1", ZERO.format("walls") + ZERO.format('"baffle.*"')))
    put(case / "0/U", 1, FILE.format("uniform 1", ZERO.format("walls")))
    put(case / "constant/polyMesh/boundary", 0, f"1\n(\n{walls}\n)")
    put(case / "0/fluid/T", 1, FILE.format("uniform 1", ZERO.format("walls")))
    divided(case)
    for i in (0, 1):
        put(case / f"processor{i}/0/T", 10, FILE.format("uniform 1", ZERO.format("walls")))
        put(case / f"processor{i}/constant/polyMesh/boundary", 10, f"1\n(\n{walls}\n)")
        shutil.rmtree(case / f"processor{i}/0/fluid", ignore_errors=True)
    known = parallel._Known(case, fields.processor_dirs(case))
    known.files |= {n: [parallel._stamp([case / n]), parallel._stamp(known.pieces(n))] for n in ("0/T", "0/fluid/T", "constant/polyMesh/boundary")}
    known.save()
    assert not decide(case).rewrites
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/boundary", 20, f"3\n(\n{walls}\nbaffle1 {{ type wall; nFaces 1; startFace 7; }}\nprocBoundary0to1 {{ type processor; nFaces 1; }}\n)")
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "with baffles")
        make_mesh(case / f"processor{i}/constant/fluid", 20)
        shutil.move(case / f"processor{i}/constant/fluid/constant/polyMesh", case / f"processor{i}/constant/fluid/polyMesh")
        put(case / f"processor{i}/constant/fluid/polyMesh/boundary", 20, "1\n(\nprocBoundary0to1 { type processor; nFaces 1; }\n)")
    action = decide(case)
    assert action.copy == ["T", "fluid/T"] and "lacked patches that the mesh has got since" in action.note  # U has no entry in the case either
    note = parallel.apply(case, action, False, pytest.fail)
    assert "added conditions for the processor boundaries to T, U, fluid/T" in note
    assert "setConstraintTypes" in (case / "processor1/0/fluid/T").read_text() and "baffle" in (case / "processor1/0/T").read_text()
    assert not decide(case).rewrites


def test_conditions_of_patches_that_create_baffles_made(case):
    """It gives them the type `calculated`, for which there is no solver."""
    walls = "walls { type wall; nFaces 4; startFace 3; }"
    put(case / "0/T", 1, FILE.format("uniform 1", ZERO.format("walls") + ZERO.format("baffle")))
    put(case / "constant/polyMesh/boundary", 0, f"1\n(\n{walls}\n)")
    divided(case)
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/boundary", 20, f"2\n(\n{walls}\nbaffle {{ type wall; nFaces 1; startFace 7; }}\n)")
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "with baffles")
        put(case / f"processor{i}/0/T", 20, FILE.format("uniform 1", ZERO.format("walls") + "    baffle { type calculated; value uniform 0; }\n"))
    assert not parallel.unreconstructed(case).fields
    action = decide(case)
    assert action.copy == ["T"] and "0/T lacked patches" in action.note


def test_the_main_mesh_beside_regions(case):
    """`-allRegions` leaves it out if constant/regionProperties does not name it, however often reconstructPar is run."""
    for i in (0, 1):
        make_mesh(case / f"processor{i}", 20, cells=9)
        put(case / f"processor{i}/constant/fluid/polyMesh/faces", 20)
    unique = parallel.unreconstructed(case)
    assert unique.mesh and not unique.alone and unique.advice(False) == "reconstructPar -constant"
    put(case / "constant/fluid/polyMesh/faces", 30)
    put(case / "log.reconstructPar", 31, ORG.format("-constant -allRegions"))
    unique = parallel.unreconstructed(case)
    assert unique.alone == "region0" and unique.advice(False) == "reconstructPar -constant -region region0"
    assert unique.advice(True) == "reconstructParMesh -constant -region region0"


def test_a_region_that_is_not_listed(case):
    """splitMeshRegions may make some that are not wanted. "All regions" leaves them out, and no solver needs them."""
    put(case / "constant/regionProperties", 0, "regions ( fluid (air) );")
    make_region(case, "domain3", 0)
    make_region(case, "air", 0)
    for i in (0, 1):
        make_region(case / f"processor{i}", "air", 10, True, 4)
    solve(case, 20, 5)
    assert not decide(case, app="chtMultiRegionFoam").rewrites
    shutil.rmtree(case / "constant/domain3")
    for i in (0, 1):
        make_region(case / f"processor{i}", "domain3", 20)
    unique = parallel.unreconstructed(case)
    assert unique.alone == "domain3" and unique.advice(True) == "reconstructParMesh -constant -region domain3, then reconstructPar,"
    for i in (0, 1):
        put(case / f"processor{i}/constant/air/polyMesh/faces", 20, "refined")
    assert parallel.unreconstructed(case).advice(True).startswith("reconstructParMesh -constant, ")  # the others first
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}/constant/air")
    with pytest.raises(FoamError, match="held no part of the mesh of region air, which chtMultiRegionFoam needs"):
        decide(case, app="chtMultiRegionFoam")


def test_initial_fields_of_regions_are_put_together_one_by_one(case):
    """Those that a mesher has got undivided cannot be read by reconstructPar, and "all regions" would include them."""
    for r in ("solid", "fluid"):
        make_region(case, r, 0)
        put(case / f"0/{r}/T", 1, FIELD.format(0))
        for i in (0, 1):
            make_region(case / f"processor{i}", r, 10, True, 4)
            put(case / f"processor{i}/0/{r}/T", 10.5, FIELD.format(0))
    for i in (0, 1):
        put(case / f"processor{i}/0/solid/T", 20, FIELD.format(350))
    assert parallel.unreconstructed(case).advice(False) == "reconstructPar -region solid -withZero -time 0 -fields '(T)'"
    put(case / "0/fluid/T", 30, FIELD.format(1))
    assert "repeat your edit" not in parallel.unreconstructed(case).ways(False)
    for region, warned in (("solid", False), ("fluid", True), ("region0", False)):
        assert bool(parallel.overwritten(case, ["-region", region, "-withZero"])) == warned, region
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 20, FIELD.format(3))
    assert parallel.unreconstructed(case).advice(False) == (
        "reconstructPar -region region0 -withZero -time 0 -fields '(p)', then reconstructPar -region solid -withZero -time 0 -fields '(T)',")
    for i in (0, 1):
        put(case / f"processor{i}/0/solid/lagrangian/cloud/d", 20)
    assert parallel.unreconstructed(case).advice(False) == "reconstructPar -withZero -time 0"


def test_the_fields_of_a_region_whose_mesh_was_put_together(case):
    """extrudeToRegionMesh in parallel makes the region, reconstructPar brings it into the case, and its fields are there only."""
    put(case / "0/film/T", 1, FILE.format("uniform 1", ZERO.format("walls")))
    divided(case)
    for i in (0, 1):
        make_region(case / f"processor{i}", "film", 20, cells=4, patches="walls { type wall; nFaces 4; startFace 3; }")
        put(case / f"processor{i}/constant/film/polyMesh/cellProcAddressing", 30)
    make_region(case, "film", 30, patches="walls { type wall; nFaces 8; startFace 3; }")
    put(case / "log.reconstructPar", 31, "Exec   : reconstructPar -constant -allRegions\nReconstructing meshes\nEnd\n")
    parallel._Known(case, fields.processor_dirs(case)).note_mesh()
    assert "constant/film/polyMesh/faces" in parallel._Known(case, fields.processor_dirs(case)).files
    assert "0/film/T lacked patches" in decide(case).note
    put(case / "constant/regionProperties", 0, "regions ( fluid (other) );")  # then nobody divides those of the film
    assert not decide(case).rewrites


def test_a_listed_region_without_a_mesh(case):
    """A film that extrudeToRegionMesh is going to make: "all regions" would fail."""
    put(case / "constant/regionProperties", 0, "regions ( fluid (film) solid (panel) );")
    put(case / "constant/panel/polyMesh/faces", 0)
    assert parallel.regions(case, {}) == ["film", "panel"]
    assert parallel.passes(case, ["-force", "-allRegions"]) == [["-force"], ["-region", "panel"]]
    shutil.rmtree(case / "constant/polyMesh")
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
    assert parallel.passes(case, ["-force", "-allRegions"]) == [["-region", "panel"]]
    put(case / "constant/film/polyMesh/faces", 0)
    assert parallel.passes(case, ["-force", "-allRegions"]) == [["-force", "-allRegions"]]


def test_a_mesher_beside_the_regions_it_has_made(case):
    """Run once more, it starts from the main mesh, which "all regions" leaves out, and makes those of the regions again."""
    for i in (0, 1):
        shutil.rmtree(case / f"processor{i}")
    make_mesh(case / "constant/fluid", 1)
    shutil.move(case / "constant/fluid/constant/polyMesh", case / "constant/fluid/polyMesh")
    put(case / "constant/regionProperties", 0, "regions ( fluid (fluid) );")
    action = decide(case, app="splitMeshRegions")
    assert action.main and action.without == {"fluid"} and parallel.passes(case, action.options, action.main, action.without) == [["-force"]]
    action = decide(case, app="checkMesh")
    assert parallel.passes(case, action.options, action.main, action.without) == [["-force"], ["-region", "fluid"]]
    action = decide(case, app="checkMesh", args=["-region", "fluid"])
    assert not action.main and parallel.passes(case, action.options, action.main, action.without) == [["-force", "-allRegions"]]
    assert not decide(case, app="foamMultiRun").main
    put(case / "system/extrudeToRegionMeshDict", 0, "region fluid;")
    assert decide(case, app="extrudeToRegionMesh").without == {"fluid"}
    put(case / "system/extrudeToRegionMeshDict.film", 0, "region film;")
    assert decide(case, app="extrudeToRegionMesh", args=["-region", "fluid"]).without == {"film"}  # it starts from that one
    assert decide(case, app="extrudeToRegionMesh", args=["-dict", "system/extrudeToRegionMeshDict.film"]).without == {"film"}
    (case / "system/extrudeToRegionMeshDict.film").unlink()
    for i in (0, 1):
        make_mesh(case / f"processor{i}/constant/fluid", 10, True, 4)
        shutil.move(case / f"processor{i}/constant/fluid/constant/polyMesh", case / f"processor{i}/constant/fluid/polyMesh")
        for f in ("U", "p"):
            put(case / f"processor{i}/0/{f}", 10.5, FIELD.format(0))
    put(case / "log.decomposePar", 11, "End\n")
    assert "held no part of the mesh beside the regions" in decide(case, app="checkMesh").note
    assert not decide(case, app="foamMultiRun").rewrites


def test_a_region_list_in_braces(case):
    """openfoam.com reads that as well; the names in it do not matter as much as an answer."""
    put(case / "constant/regionProperties", 0, "regions { fluid (air); solid (panel); }")
    put(case / "constant/panel/polyMesh/faces", 0)
    assert parallel.regions(case, {}) == ["panel"] and parallel.passes(case, ["-allRegions"])
    assert parallel.regions(case, {}, lambda p: {"regions": "( fluid (water) )"}) == ["water", "panel"]


def test_fields_computed_before_the_solver_ran(case):
    """potentialFoam's: they belong to the results that clean_case removes, and need not stop it."""
    solve(case, 20, 5)
    for i in (0, 1):
        put(case / f"processor{i}/0/U", 18, FIELD.format(3))
    put(case / "log.potentialFoam", 19, "Exec   : potentialFoam\nnProcs : 2\nEnd\n")
    procs = fields.processor_dirs(case)
    assert parallel.computed_again(case, procs, parallel.unreconstructed(case)) is None  # nor are the results at 5 in the case
    reconstruct(case, 30, 5)
    unique = parallel.unreconstructed(case)
    assert unique.fields == {"0": ["U"]} and "0/U, computed by potentialFoam" in parallel.computed_again(case, procs, unique)
    for i in (0, 1):
        put(case / f"processor{i}/0/p", 17, FIELD.format(3))  # by setFields; clean_case has deleted its log
    unique = parallel.unreconstructed(case)
    assert unique.fields == {"0": ["U", "p"]} and parallel.computed_again(case, procs, unique) is None
    put(case / "log.potentialFoam", 19, "Exec   : potentialFoam -writep\nnProcs : 2\nEnd\n")
    assert "0/U, 0/p, computed by potentialFoam" in parallel.computed_again(case, procs, unique)
    put(case / "log.setFields", 19, "Exec   : setFields\nnProcs : 2\nEnd\n")
    (case / "log.potentialFoam").unlink()
    assert parallel.computed_again(case, procs, unique) is None


def test_the_log_of_a_reconstructed_mesh_may_go(case):
    """clean_case takes it along, and the third reconstructPar does."""
    small_mesh(case)
    known = parallel._Known(case, fields.processor_dirs(case))
    known.files = {n: [parallel._stamp([case / n]), parallel._stamp(known.pieces(n))] for n in ("constant/polyMesh/points", "constant/polyMesh/faces", "constant/polyMesh/boundary")}
    known.save()
    solve(case, 22, 5)
    put_together(case, 30)
    for i in (0, 1):
        put(case / f"processor{i}/constant/polyMesh/faces", 20, "refined")
        put(case / f"processor{i}/constant/polyMesh/cellZones", 20, ZONES)
    put(case / "constant/polyMesh/faces", 30, "refined in the case")
    put(case / "constant/polyMesh/cellZones", 30, ZONES)
    reconstruct(case, 32, 5)
    parallel.remember(case)
    (case / "log.reconstructParMesh").rename(case / "old")
    assert not parallel.unreconstructed(case) and not decide(case).rewrites


def test_a_serial_run_that_goes_on_from_the_parallel_one(case):
    """What was not reconstructed is the beginning of the same results, not those of an earlier run."""
    log = "Exec   : foamRun\nnProcs : 1\nTime = {}s\nTime = 20s\nExecutionTime = 1 s\nEnd\n"
    solve(case, 20, 5, 10, 15)
    reconstruct(case, 30, 15)
    solve(case, 40, 20, np=1)
    put(case / "log.foamRun", 42, log.format(16))
    unique = parallel.unreconstructed(case)
    assert not unique.old and unique.advice(False) == "reconstructPar -newTimes"
    put(case / "log.foamRun", 42, log.format(1))
    unique = parallel.unreconstructed(case)
    assert unique.old and "Do not run reconstructPar here" in unique.ways(False)


# ---------------------------------------------------------------- the worker of run_sequence


def sequence(case, *steps, com=False, **more):
    for i, s in enumerate(steps):
        s.setdefault("log", str(case / f"log.{i}"))
        s.setdefault("np", 1)
    spec = case / "spec.json"
    spec.write_text(json.dumps({"cwd": str(case), "com": com, "steps": steps, **more}))
    r = subprocess.run([sys.executable, _sequence.__file__, str(spec)], capture_output=True, text=True, timeout=60)
    assert not r.stderr, r.stderr
    return r.returncode, [json.loads(x.removeprefix("OFMCP_STEP ")) for x in r.stdout.splitlines()]


def python(code):
    return [sys.executable, "-c", code]


def test_sequence_decomposes_when_a_step_needs_it(case):
    solve(case, 20, 10)
    edit = {"app": "setFields", "argv": python("open('0/U', 'a').write('// changed')")}
    note = "import sys; open('options', 'a').write(' '.join(sys.argv[1:]) + ';')"
    run = {"app": "foamRun", "np": 2, "argv": python("print('End')"), "decompose": python(note)}
    rc, steps = sequence(case, edit, run)
    assert rc == 0 and (case / "options").read_text() == "-fields;"
    assert [(s["app"], s["state"]) for s in steps] == [
        ("setFields", "running"), ("setFields", "succeeded"), ("decomposePar", "running"), ("decomposePar", "succeeded"),
        ("foamRun", "running"), ("foamRun", "succeeded"),
    ]
    assert "decomposed again" in steps[-1]["note"]


def test_sequence_changes_the_number_of_subdomains_when_it_decomposes(case):
    put(case / "system/decomposeParDict", 0, "2")
    show = "import pathlib; print(pathlib.Path('system/decomposeParDict').read_text()); print('End')"
    solve(case, 20, 10)
    join = {"app": "reconstructPar", "argv": python(show + "; [pathlib.Path('10', f).write_text('') for f in ('U', 'p') if not pathlib.Path('10').mkdir(exist_ok=True)]")}
    run = {"app": "foamRun", "np": 3, "argv": python("print('End')"), "decompose": python(show)}
    rc, steps = sequence(case, join, run, dicts={"system/decomposeParDict": "3"})
    assert rc == 0 and [s["app"] for s in steps[::2]] == ["reconstructPar", "decomposePar", "foamRun"]
    assert (case / "log.0").read_text() == "2\nEnd\n" and (case / "log.decomposePar").read_text() == "3\nEnd\n"


def test_sequence_stops_before_losing_data(case):
    solve(case, 20, 10)
    mesh = {"app": "blockMesh", "argv": python("open('constant/polyMesh/faces', 'w').write('new')")}
    run = {"app": "foamRun", "np": 2, "argv": python("open('ran', 'w')"), "decompose": python("open('ran', 'w')")}
    rc, steps = sequence(case, mesh, run)
    assert rc == 2 and steps[-1]["state"] == "failed" and "Nothing was started" in steps[-1]["reason"]
    assert not (case / "ran").exists()


def test_sequence_tells_what_reconstruction_writes_over(case):
    solve(case, 20, 5)
    reconstruct(case, 30, 5)
    put(case / "5/U", 40, FIELD.format(3))
    rc, steps = sequence(case, {"app": "reconstructPar", "argv": python("print('End')")})
    assert rc == 0 and "5/U" in steps[-1]["note"] and "repeat your edit" in steps[-1]["note"]


def test_sequence_reports_a_failed_decomposition(tmp_path):
    make_mesh(tmp_path, 0)
    run = {"app": "foamRun", "np": 2, "argv": python("open('ran', 'w')"), "decompose": python("import sys; print('no'); sys.exit(3)")}
    rc, steps = sequence(tmp_path, run)
    assert rc == 2 and [(s["app"], s["state"]) for s in steps] == [("decomposePar", "running"), ("decomposePar", "failed")]
    assert (tmp_path / "log.decomposePar").read_text().strip() == "no" and not (tmp_path / "ran").exists()


def test_sequence_reconstructs_all_regions(case):
    put(case / "processor0/constant/air/polyMesh/faces", 10)
    write = python("import sys; open('options', 'a').write(' '.join(sys.argv[1:]) + ';')")
    rc, steps = sequence(case, {"app": "reconstructPar", "argv": write})  # -allRegions would not find it
    assert rc == 0 and (case / "options").read_text() == ";-region air;" and [s["log"] for s in steps][1:3] == ["log.0", "log.0-air"]
    assert parallel.passes(case, ["-force", "-allRegions"]) == [["-force"], ["-region", "air"]]
    assert parallel.log_name("decomposePar", ["-region", "air"]) == "log.decomposePar-air" and parallel.log_name("x", ["-force"]) == "log.x"
    put(case / "system/controlDict", 0, "regionSolvers { air fluid; }")
    assert parallel.passes(case, ["-force", "-allRegions"]) == [["-force", "-allRegions"]]
    put(case / "system/controlDict", 0, "")
    put(case / "constant/regionProperties", 0)
    (case / "options").unlink()
    sequence(case, {"app": "reconstructParMesh", "argv": [*write, "-constant"]}, {"app": "reconstructPar", "argv": [*write, "-region", "air"]})
    assert (case / "options").read_text() == "-constant -allRegions;-region air;"


# ---------------------------------------------------------------- one start at a time


def test_starts_on_one_case_wait_for_each_other(tmp_path, monkeypatch):
    jobs = JobManager(tmp_path)
    order = []

    def second():
        with jobs.starting("a"):
            order.append("second")

    with jobs.starting("a"):
        t = threading.Thread(target=second)
        t.start()
        with jobs.starting("b"):
            order.append("other case")
        time.sleep(0.3)
        order.append("first")
    t.join(5)
    assert order == ["other case", "first", "second"]
