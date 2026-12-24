"""Runs the steps of a `run_sequence` job one after the other. Executed as a detached process, not imported.

Usage: <python> _sequence.py <spec.json>

The spec holds ready-made command lines, so this process needs neither the server nor OpenFOAM's environment
beyond what it inherits. It prints one `OFMCP_STEP {json}` line whenever a step starts or ends, and stops at the
first failure, or after the current step once the file `<spec>.stop` exists. Whether the case has to be decomposed is
decided when a parallel step comes up, by the same rules as for a single run: earlier steps may have made the mesh.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Python puts the directory of this file first, and with it modules such as `logs`; the package is one level up.
sys.path[0] = str(Path(__file__).resolve().parent.parent)


def emit(**kw):
    print("OFMCP_STEP " + json.dumps(kw), flush=True)


def execute(argv, log, cwd):
    if os.path.islink(log):
        os.unlink(log)
    with open(log, "wb") as f:
        try:
            return subprocess.run(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
        except OSError as e:
            f.write(str(e).encode())
            return 127


def perform(info, argv, log, cwd):
    """Run one command line and report it."""
    started = time.time()
    emit(**info, state="running", started=started)
    rc = execute(argv, log, cwd)
    emit(**info, state="failed" if rc else "succeeded", returncode=rc, elapsed_s=round(time.time() - started, 1))
    return rc


def write_dicts(spec):
    """The decomposeParDicts for the new number of subdomains, which earlier steps could not have worked with."""
    for name, text in spec.get("dicts", {}).items():
        Path(spec["cwd"], name).write_text(text)


def prepare(spec, step, info):
    """Decompose the case, or bring its processor directories up to date, before a parallel step. Returns a note."""
    from openfoam_mcp import parallel
    from openfoam_mcp.errors import FoamError

    case = Path(spec["cwd"])

    def decompose(options):
        write_dicts(spec)
        log = parallel.log_name("decomposePar", options)
        if perform({**info, "app": "decomposePar", "np": 1, "log": log}, [*step["decompose"], *options], str(case / log), case):
            raise FoamError("")

    return parallel.apply(case, parallel.decide(case, step["np"], step["app"], spec["com"], args=step["argv"]), spec["com"], decompose)


def by_region(step, case, com):
    """The command lines it takes to do a step for all regions of the case."""
    from openfoam_mcp import parallel

    if step["app"] == "reconstructPar":
        parallel.refuse_reconstruction(case, step["argv"], com)
    if step["app"] not in parallel.BY_REGION or any(x.startswith(("-region", "-allRegions")) for x in step["argv"]):
        return [step["argv"]]
    return [[*step["argv"], *more] for more in parallel.passes(case, parallel.region_options(case, step["app"]))]


def warning(step, case, com):
    """About fields that a step is going to write over, or that it should not start from."""
    from openfoam_mcp import parallel

    if step["app"] == "reconstructPar":
        return parallel.overwritten(case, step["argv"])
    return parallel.in_wrong_cells(case, com) if parallel.keeps_order(step["app"]) else None


def main():
    path = sys.argv[1]
    with open(path) as f:
        spec = json.load(f)
    cwd, steps = spec["cwd"], spec["steps"]
    for i, step in enumerate(steps):
        info = {"n": i + 1, "of": len(steps), "app": step["app"], "np": step["np"], "log": os.path.basename(step["log"])}
        if os.path.exists(path + ".stop"):
            emit(**info, state="not run", reason="the sequence was stopped")
            return 130
        calls = [step["argv"]]
        try:
            if step["np"] > 1:
                if note := prepare(spec, step, info):
                    info["note"] = note
            else:
                if step["app"] == "decomposePar":
                    write_dicts(spec)
                calls = by_region(step, Path(cwd), spec["com"])
                if note := warning(step, Path(cwd), spec["com"]):
                    info["note"] = note
        except Exception as e:  # noqa: BLE001 - whatever it is, it belongs in the report
            if str(e):
                emit(**info, state="failed", reason=str(e))
            return 2
        for k, argv in enumerate(calls):
            log = step["log"] + (f"-{argv[-1]}" if k else "")  # further regions
            rc = perform({**info, "log": os.path.basename(log)}, argv, log, cwd)
            if rc:
                return rc if 0 < rc < 256 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
