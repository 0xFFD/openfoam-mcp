"""Solver logs as openfoam.org and openfoam.com write them."""

import os

import pytest

from openfoam_mcp import logs


def parse(text: str) -> logs.LogData:
    data = logs.LogData()
    for line in text.splitlines():
        data.feed(line)
    data.finish()
    return data


@pytest.mark.parametrize(
    ("text", "heeds"),
    [
        ("Exec   : /opt/bin/foamRun\nTime = 1s\n", True),
        ("Exec   : ./mySolver\nTime = 1\nExecutionTime = 1 s\n", True),
        ("Exec   : foamPostProcess -func Q\nTime = 1s\n", False),
        ("Exec   : reconstructPar\nTime = 1\n", False),
        ("Exec   : simpleFoam -postProcess -func yPlus\nTime = 1\nExecutionTime = 1 s\n", False),
        ("", False),
    ],
)
def test_what_ends_when_stopat_is_changed(tmp_path, text, heeds):
    (tmp_path / "log").write_text(text)
    assert logs.heeds_stop(tmp_path / "log") is heeds


def test_warning_without_blank_line_does_not_swallow_the_step():
    """openfoam.com goes on right after a warning, with no empty line in between."""
    step = """Time = {t}

--> FOAM Warning :
    From virtual bool Foam::functionObjects::yPlus::execute()
    in file yPlus/yPlus.C at line 131
    Unable to find turbulence model in the database: yPlus will not be calculated
DILUPBiCG:  Solving for Ux, Initial residual = 0.1, Final residual = 1e-06, No Iterations 3
ExecutionTime = {t} s  ClockTime = {t} s
"""
    data = parse("\n".join(step.format(t=t) for t in range(1, 11)) + "\nEnd\n")
    assert len(data.times) == 10 and len(data.residuals["Ux"]) == 10 and len(data.exec_time) == 10
    assert data.warnings == 10 and len(data.warning_samples) == 1
    assert logs.summarize(data, end_time=10)["state"] == "finished"


def test_time_units_and_progress():
    data = parse("Time = -155CAD\n\nTime = -150CAD\n")
    assert data.times == [-155, -150] and data.time_unit == "CAD"
    # A run of a single step that has reached its end is complete.
    assert logs.summarize(parse("Time = 0.01s\n\nEnd\n"), end_time=0.01)["progress_pct"] == 100.0
    assert logs.summarize(parse("Time = 1s\n\nTime = 3s\n"), end_time=5)["progress_pct"] == 50.0


def test_regions():
    """openfoam.org puts the region before the solver's name, openfoam.com announces it and names it in brackets."""
    data = parse(
        "Time = 1s\n\nfluid DILUPBiCGStab:  Solving for Ux, Initial residual = 1, Final residual = 1e-7, No Iterations 20\n"
        "solid GAMG:  Solving for e, Initial residual = 0.5, Final residual = 1e-7, No Iterations 4\n"
    )
    assert set(data.residuals) == {"fluid/Ux", "solid/e"}
    data = parse(
        "Region: bottomWater Courant Number mean: 0.0002 max: 0.0003\nRegion: topAir Courant Number mean: 0.018 max: 0.019\n"
        "Time = 0.1\n\nSolving for fluid region topAir\n"
        "GAMG:  Solving for p_rgh, Initial residual = 0.8, Final residual = 0.001, No Iterations 3\n"
        "time step continuity errors (topAir): sum local = 2.5e-06, global = 1.6e-07, cumulative = 1.6e-07\n"
    )
    assert set(data.residuals) == {"topAir/p_rgh"}
    assert data.courant == [(0, 0.018, 0.019)] and data.continuity[0][1] == 2.5e-06


def test_coupled_vector_residuals():
    data = parse("Time = 1\n\nDILUPBiCCCG:  Solving for Ux, Initial residual = 0.0033, Final residual = 8e-08, No Iterations (2 2 2)\n")
    assert data.residuals["Ux"] == [(0, 0.0033, 8e-08, 2)]


def test_boundedness_and_phase_fraction():
    step = "Time = {t}\n\nPhase-1 volume fraction = 0.13  Min(alpha.water) = {low}  Max(alpha.water) = 1.0\nbounding k, min: -0.002 max: 1 average: 0.1\n"
    rep = logs.summarize(parse("\n".join(step.format(t=t, low=-0.05) for t in range(1, 6))))
    assert rep["phase_fraction"]["alpha.water"]["min"] == -0.05 and rep["bounding"]["k"]["latest_min"] == -0.002
    assert any("alpha.water is unbounded" in a for a in rep["alarms"])


def test_rising_transient_residuals_are_not_called_diverging():
    text = "\n".join(
        f"Courant Number mean: 0.1 max: 0.4\nTime = {t}\n\nPCG:  Solving for p, Initial residual = {min(1e-4 * 1.3**t, 0.5)}, Final residual = 1e-07, No Iterations 5\n"
        for t in range(1, 60)
    )
    rep = logs.summarize(parse(text))
    assert rep["state"] == "in_progress" and any("rose" in a for a in rep["alarms"])


@pytest.mark.parametrize("latest,expected", [("failed", "log.icoFoam"), ("finished", "log.icoFoam")])
def test_solver_log_is_never_a_rotated_one(tmp_path, latest, expected):
    good = "Exec   : icoFoam\nTime = 1\n\nEnd\n"
    (tmp_path / "log.icoFoam.1").write_text(good)
    bad = "Exec   : icoFoam\n--> FOAM FATAL IO ERROR:\nUnknown patchField type fixedValu\n\nFOAM exiting\n"
    (tmp_path / "log.icoFoam").write_text(good if latest == "finished" else bad)
    assert logs.find_solver_log(tmp_path).name == expected


@pytest.mark.parametrize(
    "exe,end,shell,expected",
    [
        ("foamRun -parallel", "", "", ""),
        ("foamRun", "", "./Allrun: line 7:  4711 Killed                  foamRun > log.foamRun 2>&1", "Killed"),
        ("foamRun", "", "./Allrun: line 7:  4712 Killed                  foamRun > log.foamRun 2>&1", ""),  # another one
        ("simpleFoam", "mpirun noticed that process rank 1 with PID 5 on node x exited on signal 9 (Killed).\n", "", "Killed"),
        ("foamRun", "End\n\n", "", None),
        ("foamMultiRun", "      End\n\n", "", None),  # indented
        ("simpleFoam", "Finalising parallel run\n", "", None),
        ("simpleFoam -postProcess -func yPlus", "", "", None),
        ("blockMesh", "", "", None),
    ],
)
def test_a_solver_without_an_end(tmp_path, exe, end, shell, expected):
    log = tmp_path / "log.x"
    log.write_text(f"Exec   : /opt/bin/{exe}\nPID    : 4711\nTime = 1s\n\nExecutionTime = 1 s\n\n{end}")
    assert logs.unfinished(log, shell) == (None if expected is None else (4711, expected))


def test_warning_samples_hold_the_message():
    """A template signature of openfoam.com can be longer than everything else in the warning."""
    text = "--> FOAM Warning : \n    From {where}\n    in file fieldValues/x.C at line 7\n    Requested field {name} not found\n\n"
    data = parse("".join(text.format(where="bool Foam::f() [with Type = " + "Foam::Vector<double>, " * i + "]", name=n) for i, n in ((30, "a"), (31, "a"), (30, "b"))))
    assert data.warnings == 3 and data.warning_samples == [f"--> FOAM Warning : Requested field {n} not found" for n in "ab"]
    # Nothing but the place: better than an empty sample.
    assert "in file x.C" in parse("--> FOAM Warning :\n    From void f()\n    in file x.C at line 1\n\n").warning_samples[0]


def courant_ramp(values, tail="PCG:  Solving for p, Initial residual = 0.1, Final residual = 1e-07, No Iterations 5"):
    return parse("\n".join(f"Courant Number mean: 0.1 max: {co}\nTime = {t}\n\n{tail}\n" for t, co in enumerate(values, 1)))


def test_time_step_raised_on_purpose_is_not_divergence():
    ramp = [0.02 * 1.5**i for i in range(17)] + [18, 20, 21.8]
    assert logs.summarize(courant_ramp(ramp))["state"] == "diverging"
    rep = logs.summarize(courant_ramp(ramp), max_co=20)
    assert rep["state"] == "in_progress" and "alarms" not in rep
    assert logs.summarize(courant_ramp([*ramp, 35]), max_co=20)["state"] == "diverging"
    assert logs.summarize(courant_ramp([0.1] * 20 + [6]), max_co=1)["state"] == "diverging"


def test_courant_number_of_rhocentralfoam():
    for line in ("Mean and max Courant Numbers = 0.14 0.19", "Courant Numbers: min = 0.01, average = 0.14, max = 0.19", "Courant Numbers: min = 0.01 average = 0.14 max = 0.19"):
        assert parse(f"{line}\nTime = 1\n\nExecutionTime = 1 s  ClockTime = 1 s\n").courant == [(0, 0.14, 0.19)], line


def test_a_species_that_forms_is_no_alarm():
    step = "Time = {t}\n\nDILUPBiCGStab:  Solving for {f}, Initial residual = {r}, Final residual = 1e-300, No Iterations 1\n"
    rows = [("H2O", 10 ** min(-168 + 12 * t, -1.5)) for t in range(40)]
    rep = logs.summarize(parse("".join(step.format(t=t, f=f, r=r) for t, (f, r) in enumerate(rows))))
    assert "alarms" not in rep and rep["residuals"]["H2O"]["log10_trend"] > 100
    rising = logs.summarize(parse("".join(step.format(t=t, f="p", r=min(1e-6 * 2**t, 0.5)) for t in range(40))))
    assert rising["state"] == "diverging"


def test_post_processing_with_the_solver_is_not_a_run(tmp_path):
    """openfoam.com computes yPlus and the like with `simpleFoam -postProcess`."""
    run = "Exec   : /opt/bin/simpleFoam\nTime = 1\n\nPCG:  Solving for p, Initial residual = 0.1, Final residual = 1e-07, No Iterations 5\n"
    (tmp_path / "log.simpleFoam").write_text(run)
    os.utime(tmp_path / "log.simpleFoam", (1000, 1000))
    for n, args in enumerate(("simpleFoam -postProcess -func yPlus", "postProcess -func scalarTransport", "foamPostProcess -solver fluid")):
        (tmp_path / f"log.{n}").write_text(run.replace("simpleFoam", args))
    assert logs.find_solver_log(tmp_path).name == "log.simpleFoam"
