"""MCP tool definitions for OpenFOAM."""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import functools
import json
import logging
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time as _time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__, compare, dictparse, fields, flowcalc, gpu, logs, mesh, parallel, plotting, postproc, validate
from . import geometry as surface
from .config import Settings
from .errors import RETRY_AFTER_S, FoamError, ToolError
from .foam import RESTORE, Completed, FoamEnv, fatal_error, has_if_blocks, split_entry, strip_banner
from .jobs import Job, JobManager, _proc_start
from .paths import case_file, display, from_windows, new_case_name, resolve_case, within
from .render import ParaView

_LOG = logging.getLogger("openfoam_mcp")

INSTRUCTIONS = """\
OpenFOAM CFD server. Typical workflow:
1. foam_info -> what OpenFOAM version/flavour is installed (openfoam.org uses `foamRun` with a `solver`
   entry in controlDict; openfoam.com/ESI uses per-solver apps such as simpleFoam).
2. list_tutorials (query/contains) -> pick the closest tutorial; create_case clones it into the workspace.
   Prefer adapting a tutorial over writing a case from scratch.
3. case_summary -> solver, mesh, patches, boundary/initial conditions, numerics, function objects.
4. Edit with set_dict (entries like `endTime`, `boundaryField/inlet/value`); write_file for whole new files;
   import_file to bring in geometry (STL/OBJ) or files from $FOAM_TUTORIALS/resources.
   foam_reference lists valid boundary conditions, models, function objects and app options.
   geometry_info checks a surface (units, leaks, frontal area) and suggests a domain; flow_calculator gives
   first cell height, layers, inlet turbulence and time step.
5. Mesh: run blockMesh / snappyHexMesh (see the case's Allrun for the exact commands), then check_mesh.
   run_sequence runs several applications as one job. Cases with 0.orig need run(app="restore0Dir") before the solver.
6. Solve: validate_case finds common mistakes that would stop the solver. run(app="foamRun" or the solver, np=N)
   returns a job id when it outlasts the wait; poll solver_progress(case) / job_status(job_id).
   stop_job(mode="write") ends a run cleanly.
7. Inspect: render (field images; compare_case/compare_time put two side by side), field_stats, post_process
   (function objects, e.g. forceCoeffs, yPlus), list_postprocessing / read_postprocessing (tables, optional plots).
   Parallel results need no reconstructPar for these. compare_cases lists the settings in which two cases differ.
8. Videos: animate(case) renders every saved time step of a transient run into an MP4/GIF.
   gpu_simulate runs a fast transient GPU wind tunnel (lattice Boltzmann) on any STL and returns
   vortex/velocity videos - for visualisation; use OpenFOAM for engineering-grade numbers.
Case arguments are names inside the workspace (or absolute paths inside allowed roots).
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
# For tools that delete whole cases, results or runs. Editing files and running applications is what the server is for;
# flagging that too would have careful clients ask for confirmation at every step.
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

CaseArg = Annotated[str, Field(description="Case name in the workspace (e.g. 'pitzDaily') or an absolute path inside an allowed root.")]


class App:
    def __init__(self, settings: Settings):
        self.settings = settings.resolve()
        settings.workspace.mkdir(parents=True, exist_ok=True)
        self.jobs = JobManager(settings.state_dir)
        self.logs = logs.LogCache()
        self._foam: FoamEnv | None = None
        self._foam_error: tuple[float, str] | None = None
        self._lock = threading.Lock()
        self.start_lock = threading.Lock()  # tools run in worker threads; job starts must not race for a log file
        self._paraview: ParaView | None = None
        self._paraview_without_foam = False  # then look again: an OpenFOAM installation may bring its own
        self._tutorials: list[dict] | None = None
        self.gpu = gpu.GpuEngine(settings.gpu_python)

    @property
    def foam(self) -> FoamEnv:
        with self._lock:
            if self._foam is None:
                # Remember a failed search briefly: OpenFOAM may be installed while the server is running.
                if self._foam_error and _time.monotonic() - self._foam_error[0] < RETRY_AFTER_S:
                    raise FoamError(self._foam_error[1])
                try:
                    s = self.settings
                    self._foam = FoamEnv.detect(
                        bashrc=s.bashrc,
                        launcher=s.launcher,
                        container=s.container,
                        image=s.container_image,
                        container_cli=s.container_cli,
                        mounts=s.roots,
                    )
                except FoamError as e:
                    self._foam_error = (_time.monotonic(), str(e))
                    raise
            return self._foam

    @property
    def foam_if_any(self) -> FoamEnv | None:
        """For tools that work without OpenFOAM (GPU-only use, or a machine that only holds results)."""
        try:
            return self.foam
        except FoamError:
            return None

    @property
    def paraview(self) -> ParaView:
        if self._paraview is None or self._paraview_without_foam:
            f = self.foam_if_any
            if self._paraview is None or f:
                self._paraview = ParaView(self.settings.paraview_python, f.host_env if f else dict(os.environ))
            self._paraview_without_foam = f is None
        return self._paraview

    def editing(self, case_dir: Path) -> contextlib.AbstractContextManager:
        """Held while a dictionary is read, changed and written back: foamDictionary rewrites the whole file."""
        return self.jobs.editing(self.name(case_dir))

    def case(self, case: str, must_exist: bool = True) -> Path:
        return resolve_case(self.settings, case, must_exist)

    def name(self, case_dir: Path) -> str:
        return display(case_dir, self.settings)


APP: App | None = None


def _app() -> App:
    global APP
    if APP is None:
        APP = App(Settings.from_env())
    return APP


def configure(settings: Settings) -> App:
    global APP
    APP = App(settings)
    return APP


mcp = MCPServer(
    name="openfoam",
    title="OpenFOAM",
    version=__version__,
    instructions=INSTRUCTIONS,
    website_url="https://github.com/0xFFD/openfoam-mcp",
)


def _encode(result: Any) -> Any:
    """One compact JSON text block per result (images pass through), instead of the SDK default of
    pretty-printed text plus a duplicate structuredContent copy, which doubles token usage."""
    if isinstance(result, list) and any(isinstance(x, Image) for x in result):
        return [x if isinstance(x, Image) else _encode(x) for x in result]
    if isinstance(result, str):
        return result
    return json.dumps(_finite(result), ensure_ascii=False, default=str)


def _finite(x: Any) -> Any:
    """Replace NaN and infinities (a diverged residual, say) by strings: JSON has no way to write them."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _regex(pattern: str) -> re.Pattern:
    try:
        return re.compile(pattern)
    except re.error as e:
        raise FoamError(f"Invalid regular expression {pattern!r}: {e}. Escape special characters such as ( and [ with a backslash.") from None


def tool(annotations: ToolAnnotations):
    """Register a tool; the undecorated function stays callable from Python with native return values."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return _encode(fn(*args, **kwargs))
            except ToolError:
                raise
            except Exception as e:  # the SDK would only say that there was an error
                _LOG.exception("%s failed", fn.__name__)
                if isinstance(e, OSError) and e.strerror:
                    raise FoamError(f"{e.strerror}: {e.filename}" if e.filename else e.strerror) from e
                raise FoamError(f"{fn.__name__} failed unexpectedly ({type(e).__name__}: {e}).") from e

        mcp.add_tool(wrapper, annotations=annotations, structured_output=False)
        _refuse_unknown_arguments(fn.__name__)
        return fn

    return deco


def _refuse_unknown_arguments(name: str) -> None:
    """Report a misspelled argument instead of dropping it: the SDK's default runs the tool as if it was not given."""
    try:
        registered = mcp._tool_manager._tools[name]
        model = registered.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        registered.parameters = model.model_json_schema(by_alias=True)
    except (AttributeError, KeyError):  # not a public interface of the SDK; tools work without this
        pass


# ============================================================================ helpers


def _truncate(value: Any, n: int = 160) -> Any:
    if isinstance(value, str) and len(value) > n:
        return value[: n - 3] + "..."
    return value


def _compact(d: Any, depth: int = 3, max_items: int = 40) -> Any:
    """Shrink a parsed dictionary for display: limited depth, truncated strings."""
    if not isinstance(d, dict):
        return _truncate(d)
    if depth <= 0:
        return f"{{...{len(d)} entries}}"
    out = {}
    for i, (k, v) in enumerate(d.items()):
        if k == "FoamFile":
            continue
        if i >= max_items:
            out["..."] = f"{len(d) - max_items} more"
            break
        out[k] = _compact(v, depth - 1, max_items)
    return out


_OUTSIDE = "link that leads outside the allowed roots, not read"


def _readable(path: Path) -> bool:
    """Whether a file may be shown: a case that comes from someone else can hold links to any file of this machine."""
    a = _app()
    target = path.resolve()
    return any(within(target, r) for r in a.settings.roots) or bool((f := a.foam_if_any) and within(target, f.tutorials.resolve()))


def _read_dict(path: Path) -> dict:
    try:
        return dictparse.read(path) if _readable(path) else {}
    except (OSError, UnicodeError, RecursionError, ValueError):
        return {}


def _effective(p: Path) -> Path:
    """The file that OpenFOAM reads for a dictionary: openfoam.org takes X.orig where X is absent."""
    orig = p.with_name(f"{p.name}.orig")
    return orig if not p.is_file() and not _is_com() and orig.is_file() and _readable(orig) else p


def _control_file(case_dir: Path) -> Path:
    return _effective(case_dir / "system" / "controlDict")


def _control(case_dir: Path) -> dict:
    return _read_dict(_control_file(case_dir))


def _end_time(case_dir: Path) -> float | None:
    c = _control(case_dir)
    try:
        if dictparse.first_word(c.get("stopAt")) in (None, "endTime"):
            end = float(dictparse.first_word(c.get("endTime")) or "nan")
            return end if math.isfinite(end) else None
    except ValueError:
        pass
    return None


def _max_co(case_dir: Path) -> float | None:
    """The Courant number a solver aims for, if it adjusts the time step itself."""
    c = _control(case_dir)
    try:
        if dictparse.first_word(c.get("adjustTimeStep")) in ("yes", "on", "true", "y", "t"):
            return float(dictparse.first_word(c.get("maxCo")) or 1)
    except ValueError:
        pass
    return None


def _progress(case_dir: Path, data: logs.LogData, running: bool) -> dict:
    """The report on a solver's log, the same in every tool that gives one."""
    rep = logs.summarize(data, _end_time(case_dir), max_co=_max_co(case_dir))
    if not running and rep["state"] == "in_progress":
        rep["state"] = "stopped"
        rep.pop("eta_s", None)
    return rep


def _solver_of(control: dict) -> str | None:
    return dictparse.first_word(control.get("solver")) or dictparse.first_word(control.get("application"))


def _solver_label(control: dict) -> str | None:
    """The solver for display; multi-region cases of openfoam.org name one per region."""
    regions = control.get("regionSolvers")
    if isinstance(regions, dict) and regions:
        return f"foamMultiRun ({', '.join(f'{r}: {dictparse.first_word(s)}' for r, s in regions.items() if s)})"
    return _solver_of(control)


def _mtime_skew(case_dir: Path) -> float:
    """fileModificationSkew in effect for running solvers (printed in every log header; default 10 s)."""
    for log in sorted(case_dir.glob("log.*"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]:
        with open(log, errors="replace") as f:
            head = f.read(4000)
        if m := re.search(r"fileModificationSkew (\d+(?:\.\d+)?)", head):
            return float(m.group(1))
    return 10.0


def _edit_live(case_dir: Path, path: Path, old_mtime: float | None) -> bool:
    """Make an edit visible to running solvers.

    With timeStamp-based modification checking OpenFOAM ignores a change unless the new mtime is more
    than fileModificationSkew seconds newer than the previous one, so rapid successive edits are
    silently dropped. Push the mtime past that window when a job is running on the case.
    """
    a = _app()
    if not a.jobs.running_for(a.name(case_dir)) or old_mtime is None:
        return False
    target = max(_time.time(), old_mtime + _mtime_skew(case_dir) + 1)
    os.utime(path, (target, target))
    return True


@contextlib.contextmanager
def _working_copy(case_dir: Path, path: Path, source: Path):
    """A copy of a dictionary to edit, by its path in the case. It takes the place of the original in one go at the end, unless
    there was an error. A running solver reads a changed file at once: it would stop at one that is half written, and overlook
    whatever is changed after that, because of fileModificationSkew."""
    folder = path.with_name(f".edit.{os.getpid()}")
    copy = folder / path.name  # foamDictionary writes the name of the file into its header
    try:
        folder.mkdir(exist_ok=True)
        shutil.copy(source, copy)
        yield str(copy.relative_to(case_dir))
        _edit_live(case_dir, copy, source.stat().st_mtime)  # running solvers know the source, and compare a new file with it
        os.replace(copy, path)
    except FoamError as e:
        raise FoamError(str(e).replace(f"{folder.name}/", "")) from None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _live_note(rel: str) -> str:
    """What an edit means for a job that is running: solvers watch their settings, but not fields or the input of other tools."""
    top, name = rel.split("/")[0], Path(rel).name
    if re.fullmatch(r"[\d.]+(\.orig)?|processors?\d.*", top) or "polyMesh" in rel or (name.endswith("Dict") and name != "controlDict"):
        return "A job is running on this case. A solver does not look at this file again: the change counts from the next run on."
    return "A job is running on this case; the solver will re-read this file at its next time step if runTimeModifiable is on."


def _log_path(case_dir: Path, app_name: str, log_name: str | None) -> Path:
    """Where a run's log goes: always `log.<something>` directly inside the case."""
    if log_name is None:
        return case_dir / f"log.{Path(app_name).name.lstrip('./')}"
    if not re.fullmatch(r"[\w.+-]+", log_name):
        raise FoamError(f"log must be a plain file name such as 'log.fine', not '{log_name}'.")
    return case_dir / (log_name if log_name.startswith("log.") else f"log.{log_name}")


def _find_log(case_dir: Path, name: str) -> Path:
    """An existing log given as 'log.foamRun', 'foamRun' or any other file name inside the case."""
    p = case_file(case_dir, name)
    if not p.is_file() and not name.startswith("log."):
        p = case_file(case_dir, f"log.{name}")
    if not p.is_file():
        raise FoamError(f"No such log: {name}. Logs: {sorted(x.name for x in case_dir.glob('log.*'))}")
    return p


def _wait(job: Job, seconds: float) -> Job:
    a = _app()
    deadline = _time.time() + max(0.0, seconds)
    job = a.jobs.refresh(job)
    while job.running and _time.time() < deadline:
        _time.sleep(0.4)
        job = a.jobs.refresh(job)
    if job.returncode == 0 and (job.app == "reconstructPar" or job.is_sequence or job.is_script) and not a.jobs.running_for(job.case):
        with contextlib.suppress(FoamError):  # the case is gone
            parallel.remember(a.case(job.case))
    return _after_finish(job)


def _is_time(d: Path, p: Path) -> bool:
    return fields._NUM_TIME.match(p.relative_to(d).parts[0]) is not None


def _before_edit(d: Path, p: Path) -> None:
    """A file is going to be changed. If it is a field that was reconstructed, take that down first: later only its time would tell."""
    a = _app()
    if _is_time(d, p) and not a.jobs.running_for(a.name(d)):
        parallel.remember(d)


def _after_finish(job: Job) -> Job:
    """Restore controlDict entries changed by a graceful stop once the job has ended, and see how a case script went."""
    if job.running:
        return job
    a = _app()
    if job.restore and (restore := a.jobs.take_restore(job)):
        try:
            case_dir = a.case(job.case)
            with a.editing(case_dir):
                for entry, value in restore.items():
                    a.foam.dictionary(["system/controlDict", "-entry", entry, "-set", value], cwd=case_dir)
        except FoamError:
            pass  # the case is gone
    if job.is_script and not job.examined:
        steps = _script_steps(job)
        failed = [s for s in steps if "error" in s]
        a.jobs.update(job, examined=all(s["state"] != "running" for s in steps), problem=f"{failed[0]['log']}: {failed[0]['error']}" if failed else None)
    return job


def _script_output(job: Job) -> str:
    return logs.tail(Path(job.log), 400) if Path(job.log).is_file() else ""


_KILLED = "If nobody stopped it, the system may have killed it for lack of memory."


def _has_gone(job: Job, log: Path, pid: int, killed: str) -> bool:
    """Whether the solver of a case script that has not come to its end, see logs.unfinished(), is no longer there."""
    if killed or _proc_start(pid):  # a script may leave one behind in the background
        return bool(killed)
    if not job.running:
        return True
    # The shell says nothing of one that was terminated or that ran in a pipe. PIDs of a container or another machine mean nothing here.
    here = not job.pidfile and _app().logs.get(log).header.get("Host", "").strip('"') == socket.gethostname()
    return here and _time.time() - log.stat().st_mtime > 2  # its last lines may still be on their way


def _script_steps(job: Job) -> list[dict]:
    """The logs a case script has written, oldest first, and how each of these steps went. Scripts carry on after a
    failure, so their own exit code says little."""
    case_dir = Path(job.log).parent
    shell = _script_output(job)
    end = job.finished + 2 if job.finished else math.inf
    found = []
    for p in [*case_dir.glob("log.*"), *case_dir.glob("*/log.*")]:
        if p.is_file() and str(p) != job.log and not p.name.endswith(".1") and job.started - 0.05 <= p.stat().st_mtime <= end:
            found.append((p.stat().st_mtime, p))
    steps = []
    for _, p in sorted(found):
        end_of_log = logs.tail(p, 200)
        step: dict = {"log": str(p.relative_to(case_dir))}
        if err := fatal_error(end_of_log) or logs.crash_line(end_of_log):
            step |= {"state": "failed", "error": err}
        elif solver := logs.unfinished(p, shell):
            if _has_gone(job, p, *solver):
                killed = solver[1]
                step |= {"state": "stopped", "error": f"The solver did not come to its end{f': {killed}' if killed else ''}. {_KILLED}"}
            else:
                step["state"] = "running"
        else:
            step["state"] = "done" if not job.running or logs.has_ended(end_of_log) else "running"
        steps.append(step)
    return steps


def _script_solver_log(job: Job, case_dir: Path) -> Path | None:
    """The log of the solver that a case script has started last."""
    inner = logs.find_solver_log(case_dir, _readable)
    return inner if inner and inner.stat().st_mtime >= job.started - 0.05 else None


def _active_log(job: Job, case_dir: Path) -> Path | None:
    """The log a job's solver writes to: its own, or for a sequence or case script the one it is producing now (None if that
    solver was killed and the script goes on)."""
    log = Path(job.log)
    if job.is_sequence:
        steps = _sequence_steps(log)
        return _step_log(job, steps[-1]) if steps else log
    if job.is_script and (inner := _script_solver_log(job, case_dir)):
        solver = logs.unfinished(inner, _script_output(job))
        return None if solver and _has_gone(job, inner, *solver) else inner
    return log


def _sequence_steps(log: Path) -> list[dict]:
    """State of every step of a sequence that has started, from its log (the latest record per step counts).
    One step may take several calls: decomposePar before it, or one for each region."""
    steps: dict[tuple[int, str, str], dict] = {}
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("OFMCP_STEP "):
                try:
                    s = json.loads(line[len("OFMCP_STEP ") :])
                except ValueError:
                    continue
                steps[(s["n"], s["app"], s["log"])] = s
    return list(steps.values())


def _step_log(job: Job, step: dict) -> Path:
    """Where a step's log is now: a later run may have moved it. The log of the implicit decomposePar comes last."""
    k = step["n"] - 1
    if k < len(job.logs) and Path(job.logs[k]).name.removesuffix(".1") == step["log"]:
        return Path(job.logs[k])
    return next((Path(x) for x in reversed(job.logs) if Path(x).name.removesuffix(".1") == step["log"]), Path(job.log).parent / step["log"])


def _sequence_report(job: Job) -> dict:
    rep = job.public()
    log = Path(job.log)
    case_dir = log.parent
    rep["steps"] = steps = [{k: v for k, v in s.items() if k not in ("of", "started")} for s in _sequence_steps(log)]
    if not steps:
        rep["log_tail"] = logs.tail(log, 10) if log.is_file() else ""
        return rep
    current = _step_log(job, steps[-1])
    if not job.running and steps[-1]["state"] == "running":
        steps[-1]["state"] = "stopped"
    if current.is_file() and steps[-1]["state"] not in ("succeeded", "not run"):
        data = _app().logs.get(current)
        if data.residuals:
            rep["progress"] = _progress(case_dir, data, job.running)
        if not job.running:
            err = fatal_error(logs.tail(current, 200))
            if err and "progress" not in rep:
                rep["error"] = err
            rep["log_tail"] = f"[{current.name}]\n" + logs.tail(current, 6 if err else 20)
    return rep


def _job_report(job: Job, tail_lines: int = 20) -> dict:
    a = _app()
    log = Path(job.log)
    rep = _sequence_report(job) if job.is_sequence else job.public()
    if job.is_sequence:
        pass
    elif log.is_file() and log.name == "log.gpu":
        if (prog := gpu.last_progress(log)) is not None:
            rep["progress"] = prog
        if not job.running:
            rep["log_tail"] = logs.tail(log, 6)
    elif job.is_script:
        steps = _script_steps(job)
        rep["steps"] = [{k: _truncate(v, 600) for k, v in s.items()} for s in steps[-12:]]
        inner = _script_solver_log(job, log.parent)
        if inner and (data := a.logs.get(inner)).residuals:
            rep["progress"] = {"log": inner.name, **_progress(log.parent, data, job.running and _active_log(job, log.parent) == inner)}
        if log.is_file():
            text = logs.tail(log, 400)
            if not job.running:
                rep["log_tail"] = "\n".join(text.splitlines()[-tail_lines:])
            if job.problem and not job.stop_requested:
                failed = any(s["state"] == "failed" for s in steps)
                rep["warning"] = (
                    f"The script went on after a step had {'failed' if failed else 'been cut short'}; see `steps`." if job.returncode == 0
                    else f"A step {'failed' if failed else 'was cut short'}; see `steps`."
                )
            elif skipped := re.findall(r"^(\S+) already run on .*remove log file", text, re.M):
                rep["warning"] = (
                    f"The script skipped {', '.join(dict.fromkeys(skipped))}: their log files exist from an earlier run. "
                    "To run them again, call clean_case first."
                )
    elif log.is_file():
        data = a.logs.get(log)
        if data.residuals:
            rep["progress"] = _progress(log.parent, data, job.running)
        if not job.running or not data.residuals:
            err = fatal_error(logs.tail(log, 200)) if not job.running and job.returncode else None
            if err and "progress" not in rep:
                rep["error"] = err
            rep["log_tail"] = logs.tail(log, 6 if err else tail_lines)
        if not job.running and job.returncode == 0:
            # Some utilities are kept as stubs that only print a notice and exit successfully
            # (e.g. reconstructParMesh in openfoam.org 12+), so a zero exit code is not proof of work done.
            notice = re.search(r"^.*(?:has been superseded|has been replaced|is deprecated|no longer supported).*$",
                               logs.tail(log, 40), re.M | re.I)
            if notice:
                rep["warning"] = f"The application reported: '{notice.group(0).strip()}' - it may not have done anything. See log_tail."
                rep["log_tail"] = logs.tail(log, 15)
    if job.running:
        also = "" if log.name == "log.gpu" else f" or solver_progress('{job.case}')"
        rep["hint"] = f"Still running. Poll with job_status('{job.id}'){also}."
    return rep


_ENV_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")


def _bad_path(case_dir: Path) -> str | None:
    """openfoam.org 14 takes everything from 'processor' on in the path of a case, even within a word, for a processor directory."""
    f = _app().foam_if_any
    if f is None or f.flavor != "org" or (f.major or 99) < 14 or "processor" not in str(case_dir):
        return None
    return f"OpenFOAM {f.version} cannot use a case whose path contains 'processor' ({case_dir}): it looks for the files elsewhere. Use another name."


def _command(case_dir: Path, app_name: str, args: list[str], np: int = 1) -> list[str]:
    a = _app()
    foam = a.foam
    if problem := _bad_path(case_dir):
        raise FoamError(problem)
    # On newer openfoam.org versions postProcess is a script that starts foamPostProcess.
    prefix = foam.resolve_app(foam.post_process_app if app_name == "postProcess" else app_name, case_dir, a.settings.allow_scripts)
    # Expand $VARS (e.g. $FOAM_TUTORIALS) like a shell would, without involving a shell.
    args = [_ENV_VAR.sub(lambda m: foam.env.get(m.group(1) or m.group(2), m.group(0)), x) for x in args]
    _check_args(case_dir, args)
    if prefix[0] != "bash":
        foam.check_args(prefix[0], args)
    if np == 1 or prefix[0] == "bash":
        return [*prefix, *args]
    return [*foam.mpi_command(np), *prefix, *args, *([] if "-parallel" in args else ["-parallel"])]


def _unquoted(args: list[str] | None) -> list[str]:
    """Arguments without the quotes that a shell would take off, as in the advice `-fields '(U p)'`: there is no shell here."""
    return [x[1:-1] if len(x) > 1 and x[0] == x[-1] == "'" else x for x in args or []]


def _check_args(case_dir: Path, args: list[str]) -> None:
    """Keep applications on this case and inside the allowed directories (or OpenFOAM's own, e.g. tutorials)."""
    a = _app()
    for arg in args:
        if arg in ("-case", "-roots", "-hostRoots"):
            raise FoamError(f"{arg} is not allowed: applications run in the case given by the `case` parameter.")
        if arg.startswith(("/", "~")) or ".." in Path(arg).parts:
            target = (case_dir / Path(arg).expanduser()).resolve()
            allowed = [*a.settings.roots, a.foam.project_dir, Path(a.foam.env.get("FOAM_TUTORIALS") or a.foam.project_dir)]
            if not any(within(target, r) or within(target, r.resolve()) for r in allowed):
                raise FoamError(f"Argument '{arg}' points outside the workspace, allowed roots and the OpenFOAM installation.")


def _start(case_dir: Path, app_name: str, args: list[str], np: int = 1, log_name: str | None = None, way_out: str = "") -> Job:
    a = _app()
    argv = _command(case_dir, app_name, args, np)
    log = _log_path(case_dir, app_name, log_name)
    _restore_pending(case_dir)
    with a.start_lock:
        _refuse_busy_logs(case_dir, [log], way_out)
        a.jobs.rotate_log(log)
        return a.jobs.start(case_dir, a.name(case_dir), app_name, argv, log, a.foam, np=np)


def _restore_pending(case_dir: Path) -> None:
    # A solver stopped gracefully while nobody was watching leaves stopAt at writeNow, which would end this run too.
    a = _app()
    for old in a.jobs.pending_restore(a.name(case_dir)):
        _after_finish(old)


def _refuse_busy_logs(case_dir: Path, wanted: list[Path], way_out: str = "") -> None:
    a = _app()
    for other in a.jobs.running_for(a.name(case_dir)):
        if taken := {str(p) for p in wanted} & {other.log, *other.logs}:
            raise FoamError(
                f"Job '{other.id}' is still running and writes {', '.join(sorted(Path(t).name for t in taken))}. Wait for it "
                f"(job_status) or stop it (stop_job).{way_out}"
            )


def _exclusive(fn):
    """For tools that delete: not while another call decomposes the case or starts something in it."""

    @functools.wraps(fn)
    def inner(case: str, *args, **kwargs):
        a = _app()
        with a.jobs.starting(a.name(a.case(case, must_exist=False))):
            return fn(case, *args, **kwargs)

    return inner


def _is_com() -> bool:
    f = _app().foam_if_any
    return f is not None and f.flavor == "com"


def _refuse_busy_case(case_dir: Path, apps: list[str], way_out: str = "") -> list[str]:
    """Jobs that are running on the case. Raises FoamError if one of `apps` would write the same files."""
    others = [j.id for j in _app().jobs.running_for(_app().name(case_dir))]
    if others and any(parallel.changes_case(x) for x in apps):
        raise FoamError(
            f"Job '{others[0]}' is still running on this case, and both would write the same files. Follow it with job_status, or stop it "
            f"(stop_job).{way_out}"
        )
    return others


def _refuse_rewrite(case_dir: Path, action: parallel.Action) -> None:
    """Never touch processor directories that a running job uses, or is going to make."""
    a = _app()
    if action.rewrites:
        exist = bool(fields.processor_dirs(case_dir))
        for j in a.jobs.running_for(a.name(case_dir)):
            if exist or j.np > 1 or j.is_sequence or j.is_script:
                raise FoamError(
                    f"Job '{j.id}' is still running on this case, and this would write its processor directories again"
                    f"{f' ({action.note})' if action.note else ''}. Wait for it (job_status) or stop it (stop_job) first."
                )


def _ensure_decomposed(case_dir: Path, np: int, method: str | None, app: str, args: list[str]) -> str | None:
    """Make sure processor* directories for `np` subdomains hold what the case does. Returns a note if work was done."""
    action = parallel.decide(case_dir, np, app, _is_com(), args=args)
    _refuse_rewrite(case_dir, action)

    def decompose(options: list[str]) -> str | None:
        again, path = "-fields" in options, case_dir / "system" / "decomposeParDict"
        before = path.read_bytes() if method and path.is_file() else None
        used = _set_subdomains(case_dir, np, None if again else method, app)
        res = _app().foam.run_app("decomposePar", options, case_dir, timeout=3600)
        log = case_dir / parallel.log_name("decomposePar", options)
        _app().jobs.rotate_log(log)  # it may be a link to anywhere
        log.write_text(res.output)
        if res.returncode != 0:
            if before is not None:
                path.write_bytes(before)  # the next run is not to fail because of a method that was misspelt here
            elif method:
                path.unlink(missing_ok=True)
            raise FoamError("decomposePar failed:\n" + (fatal_error(res.output) or logs_tail_text(res.output)))
        return None if again or "-region" in options else f"decomposed into {np} subdomains with method '{used}' (log.decomposePar)"

    return parallel.apply(case_dir, action, _is_com(), decompose)


def _own_file(case_dir: Path, path: Path) -> Path:
    """A file that is about to be changed; one that is a link, perhaps to a file that several cases share, becomes a copy."""
    case_file(case_dir, str(path.parent.relative_to(case_dir)))
    if path.is_symlink():
        if not path.is_file() or not _readable(path):
            raise FoamError(f"{path.relative_to(case_dir)} is a link to {os.readlink(path)}, which does not exist or is outside the allowed roots.")
        content = path.read_bytes()
        path.unlink()
        path.write_bytes(content)
    return path


def _set_subdomains(case_dir: Path, np: int, method: str | None, app: str = "") -> str:
    """Prepare system/decomposeParDict for `np` subdomains. Returns the method (and what else was changed, if anything was)."""
    a = _app()
    note = None
    # openfoam.org's snappyHexMesh spreads the refined cells over the ranks again and fails without a method for that.
    spreads = a.foam.flavor == "org" and (a.foam.major or 99) >= 10
    dict_path = _own_file(case_dir, case_dir / "system" / "decomposeParDict")
    if method in ("simple", "hierarchical"):
        d = _read_dict(dict_path) if dict_path.exists() else {}
        if not re.search(r"[#$]", str(d)) and _parts({**d, _decomposer_key(d): method}) != np:
            # openfoam.org reads a sub-dictionary `simple` rather than `simpleCoeffs`, if there is one, and wants an `order` with `hierarchical`
            place = method if not _is_com() and isinstance(d.get(method), dict) else f"{method}Coeffs"
            coeffs = f"{place} {{ n ({np} 1 1); {'order xyz; ' if method == 'hierarchical' else ''}}}"
            whole = f"FoamFile {{ format ascii; class dictionary; object decomposeParDict; }} numberOfSubdomains {np}; {_decomposer_key(d)} {method}; {coeffs}"
            raise FoamError(
                f"Nothing was started: '{method}' needs the number of parts along x, y and z, {np} in all. "
                + (f"Set e.g. `{coeffs}` in system/decomposeParDict" if d else f"Write e.g. `{whole}` to system/decomposeParDict")
                + ", or use decompose_method='scotch', which needs no such entry."
            )
    if not dict_path.exists():
        key = _decomposer_key({})
        dict_path.write_text(
            "FoamFile\n{\n    format      ascii;\n    class       dictionary;\n    object      decomposeParDict;\n}\n\n"
            f"numberOfSubdomains {np};\n\n{key:<16}{method or 'scotch'};\n" + ("distributor     ptscotch;\n" if spreads else "")
        )
    else:
        # Keep the case's own method (it may carry coefficients) unless one was requested explicitly.
        key = _decomposer_key(_read_dict(dict_path))
        a.foam.dictionary(["system/decomposeParDict", "-entry", "numberOfSubdomains", "-set", str(np)], case_dir)
        if not method and (mismatch := _split_mismatch(_read_dict(dict_path), np)):
            method = "scotch"
            note = mismatch
        if method:
            a.foam.dictionary(["system/decomposeParDict", "-entry", key, "-set", method], case_dir)
        if _split_mismatch(_read_dict(dict_path), np, "distributor"):
            a.foam.dictionary(["system/decomposeParDict", "-entry", "distributor", "-set", "ptscotch"], case_dir)
            note = "; ".join(x for x in (note, "`distributor` set to ptscotch for the same reason") if x)
        if spreads and app == "snappyHexMesh" and "distributor" not in _read_dict(dict_path):
            a.foam.dictionary(["system/decomposeParDict", "-entry", "distributor", "-set", "ptscotch"], case_dir)
            note = "; ".join(x for x in (note, "added `distributor ptscotch`, which snappyHexMesh needs") if x)
    for regional in _decompose_dicts(case_dir):  # multi-region cases may have one each
        if regional.resolve() != dict_path.resolve():
            _own_file(case_dir, regional)
            rel = str(regional.relative_to(case_dir))
            a.foam.dictionary([rel, "-entry", "numberOfSubdomains", "-set", str(np)], case_dir)
            if _split_mismatch(_read_dict(regional), np):
                a.foam.dictionary([rel, "-entry", _decomposer_key(_read_dict(regional)), "-set", "scotch"], case_dir)
    used = dictparse.first_word(_read_dict(dict_path).get(key)) or method or "scotch"
    return f"{used}; {note}" if note else used


def _decompose_dicts(case_dir: Path) -> list[Path]:
    return [p for g in ("decomposeParDict", "*/decomposeParDict") for p in sorted((case_dir / "system").glob(g)) if p.is_file()]


def _match_subdomains(case_dir: Path, np: int) -> str | None:
    """No parallel run starts while decomposeParDict asks for more subdomains than it has ranks, and openfoam.org's
    reconstructPar takes the number of processor directories from there: if it is another, it says 'Cannot find file "points"'."""
    have = fields.subdomains(fields.processor_dirs(case_dir))
    path = case_dir / "system" / "decomposeParDict"
    asked = dictparse.first_word(_read_dict(path).get("numberOfSubdomains")) if path.is_file() else None
    if not have or not asked or not asked.isdigit() or int(asked) == have or (_is_com() and (np == 1 or int(asked) < have)):
        return None
    _own_file(case_dir, path)
    _app().foam.dictionary(["system/decomposeParDict", "-entry", "numberOfSubdomains", "-set", str(have)], case_dir)
    return f"set numberOfSubdomains in decomposeParDict from {asked} to {have}, the number of processor directories"


def _decomposer_key(d: dict) -> str:
    """openfoam.org >= 10 calls the entry `decomposer`; older versions and openfoam.com use `method`."""
    if "decomposer" in d:
        return "decomposer"
    if "method" in d:
        return "method"
    f = _app().foam
    return "decomposer" if f.flavor == "org" and (f.major or 0) >= 10 else "method"


def _split_mismatch(d: dict, np: int, key: str | None = None) -> str | None:
    """For simple/hierarchical decomposition, report when the `n (a b c)` split does not give np domains."""
    if (product := _parts(d, key)) not in (None, np):
        return f"switched from {dictparse.first_word(d.get(key or _decomposer_key(d)))} (n = {product} domains) to scotch for np={np}"
    return None


def _parts(d: dict, key: str | None = None) -> int | None:
    """The product of `n (a b c)`, for the methods that use it."""
    method = dictparse.first_word(d.get(key or _decomposer_key(d)))
    if method in ("simple", "hierarchical"):
        # Only the first of these that exists is read. The top level: openfoam.com, and older versions of openfoam.org.
        places = (f"{method}Coeffs", "coeffs") if _is_com() else (method, f"{method}Coeffs")
        scope = next((d[x] for x in places if isinstance(d.get(x), dict)), d)
        nums = re.findall(r"\d+", scope["n"]) if isinstance(scope.get("n"), str) else []
        if len(nums) == 3:
            return int(nums[0]) * int(nums[1]) * int(nums[2])
    return None


def logs_tail_text(text: str, n: int = 25) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


# ============================================================================ environment


@tool(READ_ONLY)
def foam_info() -> dict:
    """OpenFOAM installation, server configuration and resources (version, flavour, paths, cores, ParaView)."""
    a = _app()
    try:
        f = a.foam
    except FoamError as e:  # still useful: the GPU engine works without OpenFOAM, and this is how to find out what is wrong
        f = None
        info: dict = {"openfoam": {"error": str(e)}}
    pool = ThreadPoolExecutor(2)  # each of these starts other programs, and may take 15 s the first time
    gpu_info = pool.submit(a.gpu.info)
    if f:
        paraview = pool.submit(a.paraview.resolve)
        info = {"openfoam": {
            "version": f.version,
            "flavor": "openfoam.org (Foundation)" if f.flavor == "org" else "openfoam.com (ESI)",
            "project_dir": str(f.project_dir),
            "source": f.origin,
            **f.runner.describe(),
            "tutorials": str(f.tutorials),
            "solver_style": "foamRun + `solver` in controlDict" if f.uses_foam_run else "one application per solver",
            "post_process_app": f.post_process_app,
            "applications": len(f.apps),
        }}
    info |= {
        "server": {
            "version": __version__,
            "workspace": str(a.settings.workspace),
            "extra_roots": [str(r) for r in a.settings.extra_roots],
            "scripts_allowed": a.settings.allow_scripts,
            "default_wait_seconds": a.settings.wait_seconds,
        },
        "machine": {"platform": sys.platform, "cpus": os.cpu_count(), "mpirun": f.mpirun if f else None},
        "running_jobs": [j.public() for j in a.jobs.all() if j.running],
    }
    if f:
        try:
            info["paraview"] = {"python": paraview.result()[0], "version": paraview.result()[2]}
        except FoamError as e:
            info["paraview"] = {"error": str(e)}
    info["gpu"] = gpu_info.result()
    pool.shutdown()
    return info


@tool(READ_ONLY)
def foam_reference(
    topic: Annotated[
        str,
        Field(
            description="One of: solvers, apps, scalarBCs, vectorBCs, turbulenceModels, functionObjects, functions (configured "
            "post-processing templates), fvModels, fvConstraints, 'help:<app>' (an application's options); on openfoam.org also "
            "tables, 'table:<name>' (e.g. table:RAScompressibleMomentumTransportModel) and 'search:<name>' (which tables contain a type)."
        ),
    ],
    filter: Annotated[str | None, Field(description="Case-insensitive substring to filter output lines.")] = None,
) -> str:
    """Look up what OpenFOAM supports: valid boundary-condition types, models, function objects, solvers, app options."""
    f = _app().foam
    t = topic.strip()
    cwd = _app().settings.workspace
    if t == "apps":
        text = "\n".join(sorted(f.apps))
    elif t == "solvers" and not f.uses_foam_run:
        text = "\n".join(sorted(a for a in f.apps if a.endswith("Foam")))
    elif t.startswith("help:"):
        res = f.run_app(t[5:].strip(), ["-help"], cwd)
        text = res.output
    elif t == "functions":
        res = f.run_app(f.post_process_app, ["-list"], cwd)
        text = strip_banner(res.output)
    elif f.flavor == "com" and "simpleFoam" in f.apps:
        flags = {
            "scalarBCs": ["-listScalarBCs"],
            "vectorBCs": ["-listVectorBCs"],
            "fvModels": ["-listFvOptions"],  # called fvOptions there, and not separate from constraints
            "fvConstraints": ["-listFvOptions"],
            "turbulenceModels": ["-listTurbulenceModels"],
            "functionObjects": ["-listFunctionObjects", *(x for lib in _FUNCTION_LIBS for x in ("-lib", lib))],
        }
        if t not in flags:
            raise FoamError(f"On openfoam.com the topics are apps, solvers, functions, {', '.join(flags)} and 'help:<app>', not '{topic}'.")
        text = strip_banner(f.run_app("simpleFoam", flags[t], cwd, timeout=180).output)
    elif t == "turbulenceModels" and "foamToC" in f.apps:
        found = [f.run_app("foamToC", ["-table", f"{kind}incompressibleMomentumTransportModel"], cwd, timeout=180).output for kind in ("laminar", "RAS", "LES")]
        text = "\n".join(map(strip_banner, found))
    else:
        if "foamToC" not in f.apps:
            raise FoamError("This topic needs foamToC (openfoam.org 10 and later). Try 'apps', 'functions' or 'help:<app>'.")
        flags = {
            "solvers": ["-solvers"],
            "scalarBCs": ["-scalarBCs"],
            "vectorBCs": ["-vectorBCs"],
            "functionObjects": ["-functionObjects"],
            "fvModels": ["-fvModels"],
            "fvConstraints": ["-fvConstraints"],
            "tables": ["-tables"],
        }
        if t in flags:
            argv = flags[t]
        elif t.startswith("table:"):
            argv = ["-table", t[6:].strip()]
        elif t.startswith("search:"):
            argv = ["-search", t[7:].strip()]
        else:
            raise FoamError(f"Unknown topic '{topic}'. Topics: apps, functions, turbulenceModels, {', '.join(flags)}, 'help:<app>', 'table:<name>' and 'search:<name>'.")
        res = f.run_app("foamToC", argv, cwd, timeout=180)
        text = strip_banner(res.output)
    lines = text.splitlines()
    if filter:
        lines = [ln for ln in lines if filter.lower() in ln.lower()]
    if len(lines) > 400:
        lines = lines[:400] + [f"... {len(lines) - 400} more lines; use filter"]
    return "\n".join(lines) or "(no matches)"


_FUNCTION_LIBS = ("fieldFunctionObjects", "forces", "sampling", "solverFunctionObjects", "utilityFunctionObjects")


# ============================================================================ cases


def _tutorial_index() -> list[dict]:
    a = _app()
    if a._tutorials is not None:
        return a._tutorials
    root = a.foam.tutorials
    index = []
    for dirpath, dirnames, _ in os.walk(root):
        d = Path(dirpath)
        if _control_file(d).is_file():
            dirnames[:] = []
            control = _control(d)
            sysfiles = {p.name for p in (d / "system").iterdir()}
            allrun = (d / "Allrun").read_text(errors="replace") if (d / "Allrun").is_file() else ""
            meshing = [m for m in parallel.MESHERS if re.search(rf"\b{m}\b", allrun) or f"{m}Dict" in sysfiles]
            if not meshing and (d / "constant" / "polyMesh").is_dir():
                meshing = ["polyMesh (supplied)"]
            index.append(
                {
                    "tutorial": str(d.relative_to(root)),
                    "solver": _solver_label(control),
                    "allrun": bool(allrun),
                    "mesh": meshing,
                    "parallel": "decomposeParDict" in sysfiles,
                }
            )
        dirnames[:] = sorted(n for n in dirnames if not n.startswith((".", "processor")))
    a._tutorials = index
    return index


@tool(READ_ONLY)
def list_tutorials(
    query: Annotated[str | None, Field(description="Words that must all appear in the tutorial path or solver, e.g. 'pitzDaily' or 'VoF dam'.")] = None,
    contains: Annotated[str | None, Field(description="Regex searched inside the tutorial files, e.g. 'kOmegaSST' or 'forceCoeffs' - find working examples of a feature.")] = None,
    limit: int = 40,
) -> dict:
    """Find OpenFOAM tutorial cases to start from (and working examples of any keyword or feature)."""
    a = _app()
    items = _tutorial_index()
    if query:
        words = query.lower().split()
        items = [t for t in items if all(w in f"{t['tutorial']} {t['solver']}".lower() for w in words)]
    results = []
    total = len(items)
    if contains:
        rx = _regex(contains)
        root = a.foam.tutorials
        for t in items:
            d = root / t["tutorial"]
            hits = []
            for p in sorted(d.rglob("*")):
                if not p.is_file() or p.stat().st_size > 1_000_000 or "polyMesh" in p.parts:
                    continue
                try:
                    for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{p.relative_to(d)}:{i}: {line.strip()[:120]}")
                            break
                except OSError:
                    continue
                if len(hits) >= 3:
                    break
            if hits:
                results.append({**t, "matches": hits})
            if len(results) >= limit:
                total = None  # there may be more
                break
        else:
            total = len(results)
    else:
        results = items[:limit]
    out = {"tutorials_dir": str(a.foam.tutorials), "count": len(results), "matches": total, "total_indexed": len(_tutorial_index()), "results": results}
    if total is None or total > len(results):
        out["note"] = f"Only the first {len(results)} matches are listed; add words to `query` or raise `limit`."
        if total is None:
            del out["matches"]
    return out


_RESULT_DIR = re.compile(r"^(processors?\d+(_\d+-\d+)?|postProcessing|images|animation|VTK|dynamicCode)$")


def _is_case(d: Path) -> bool:
    return (d / "system").is_dir() or (d / gpu.MARKER).is_file()


def _materialise_links(src: Path, dest: Path) -> None:
    """Replace links that lead out of the source case (some tutorials share files with a sibling) by copies."""
    a = _app()
    readable = [*a.settings.roots, *([f.tutorials.resolve()] if (f := a.foam_if_any) else [])]
    for folder, dirs, files in os.walk(dest):
        for n in [*dirs, *files]:
            link = Path(folder) / n
            if not link.is_symlink():
                continue
            target = (src / link.relative_to(dest)).resolve()
            if within(target, src.resolve()) or not target.exists() or not any(within(target, r) for r in readable):
                continue
            link.unlink()
            if target.is_dir():
                shutil.copytree(target, link, symlinks=True)  # os.walk comes to the links in it next
            else:
                shutil.copy2(target, link)


def _remove(p: Path) -> None:
    """Delete a directory; of a symlink only the link, never the data it points to."""
    if p.is_symlink():
        p.unlink()
    else:
        shutil.rmtree(p)


def _remove_for_overwrite(dest: Path, name: str, overwrite: bool) -> None:
    """Delete an existing case that is about to be replaced; anything that is not a case is left alone."""
    a = _app()
    if not overwrite:
        raise FoamError(f"'{name}' already exists. Pass overwrite=true or choose another name.")
    _refuse_link(name, dest)
    if not dest.is_dir() or (any(dest.iterdir()) and not _is_case(dest)):
        raise FoamError(f"'{name}' exists but is not a case (it may hold several); it will not be overwritten. Choose another name.")
    _refuse_nested(dest)
    if a.jobs.running_for(a.name(dest)):
        raise FoamError(f"'{name}' has running jobs; stop them first.")
    _remove(dest)


def _refuse_link(name: str, d: Path) -> None:
    """Deleting a case by the name of a link to it would delete a case of another name."""
    given = _app().settings.workspace / Path(from_windows(name)).expanduser()
    if given.is_symlink():
        raise FoamError(f"'{name}' is a link to {_app().name(d)}. Give that name instead, or remove the link yourself.")


def _refuse_nested(d: Path) -> None:
    found = (p for depth in ("*", "*/*") for name in ("controlDict", "controlDict.orig") for p in d.glob(f"{depth}/system/{name}"))
    if inner := sorted({str(p.parent.parent.relative_to(d)) for p in found}):
        raise FoamError(f"{_app().name(d)} contains other cases ({', '.join(inner[:5])}); delete or move those first.")


@tool(DESTRUCTIVE)  # overwrite=true replaces a case
def create_case(
    name: Annotated[str, Field(description="New case name (directory) in the workspace.")],
    source: Annotated[str, Field(description="Tutorial path from list_tutorials (e.g. 'incompressibleFluid/pitzDaily') or an existing case name/path to copy.")],
    overwrite: Annotated[bool, Field(description="Replace an existing case with this name.")] = False,
    include_results: Annotated[bool, Field(description="When copying a case, also copy time directories, logs and postProcessing.")] = False,
) -> dict:
    """Create a case by cloning a tutorial or copying an existing case (results are left behind unless include_results)."""
    a = _app()
    dest = a.case(name, must_exist=False)
    new_case_name(dest)
    if problem := _bad_path(dest):
        raise FoamError(problem)
    src, kind = _tutorial_or_case(source)
    if within(src.resolve(), dest) or within(dest, src.resolve()) or (dest.exists() and dest.samefile(src)):
        raise FoamError(f"'{name}' and its source '{source}' are the same directory or inside one another; choose another name.")
    times, first = fields.time_dirs(src), _initial_time(src)

    def ignore(d: str, names: list[str]) -> set[str]:
        if include_results or Path(d) != src:
            return set()
        skip = {n for n in names if _RESULT_DIR.match(n) or n.startswith("log.") or n.endswith(".foam")}
        skip |= {n for n in names if n in times and n != first or n.endswith((".mp4", ".gif"))}  # animate puts its videos there
        return skip

    with a.jobs.starting(a.name(dest)):
        if dest.exists():
            _remove_for_overwrite(dest, name, overwrite)
        shutil.copytree(src, dest, symlinks=True, ignore=ignore)
        _materialise_links(src, dest)
    out = {"case": a.name(dest), "path": str(dest), "from": f"{kind}:{source}"}
    allrun = dest / "Allrun"
    if allrun.is_file() and _readable(allrun):
        out["allrun"] = "\n".join(
            ln for ln in allrun.read_text(errors="replace").splitlines() if ln.strip() and not ln.startswith("#")
        )
        out["note"] = "Allrun shows the intended steps; run them individually with run(), or run(app='Allrun')."
    if (dest / "0.orig").is_dir() and not fields.time_dirs(dest):
        out["initial_fields"] = _RESTORE_NOTE
    if kind == "case" and not include_results:
        procs = fields.processor_dirs(src)
        there = parallel.unreconstructed(src, procs)
        if there.mesh or (there.meshes and not there.old):
            out["warning"] = (
                f"The current mesh of '{source}' is only in its processor*/ and was NOT copied: this case has the one from before the parallel "
                f"mesher, if any. Run {dataclasses.replace(there, fields={}).advice(_is_com())} there and copy it again, or use include_results=true."
            )
        elif names := there.zones + there.fields.get(there.start, []):
            out["warning"] = (
                f"{', '.join(names[:6])} of '{source}' was made in parallel, exists only in its processor*/ and was NOT copied. Make it again in "
                "this case (without np), or use include_results=true."
            )
        if wrong := parallel.in_wrong_cells(src, _is_com(), [first] if first else []):  # the logs that tell it stay behind
            out["warning"] = " ".join(x for x in (out.get("warning"), wrong.removeprefix("WARNING: ")) if x)
    out["summary"] = case_summary(a.name(dest))
    return out


_RESTORE_NOTE = (
    "The initial fields are in 0.orig/. Edit them there; run(app='restore0Dir') then copies them to 0/ (after meshing in "
    "parallel: args=['-processor']), before setFields and the solver."
)


@tool(READ_ONLY)
def list_cases() -> list[dict]:
    """List cases in the workspace with solver, mesh/result state and running jobs."""
    a = _app()
    ws = a.settings.workspace
    running: dict[str, list[str]] = {}
    for j in a.jobs.all():
        if j.running:
            running.setdefault(j.case, []).append(j.id)
    out = []
    for d in (p.parent for depth in ("*", "*/*") for p in sorted(ws.glob(f"{depth}/system")) if _control_file(p.parent).is_file()):
        if any(p.startswith(".") for p in d.relative_to(ws).parts):
            continue
        times = fields.time_dirs(d)
        name = a.name(d)
        out.append(
            {
                "case": name,
                "solver": _solver_label(_control(d)),
                "mesh": (d / "constant" / "polyMesh" / "faces").exists() or (d / "constant" / "polyMesh" / "faces.gz").exists(),
                "times": len(times),
                "latest_time": times[-1] if times else None,
                "processors": fields.subdomains(fields.processor_dirs(d)),
                **_split_results(d),
                "running_jobs": running.get(name, []),
            }
        )
    for marker in sorted(ws.glob(f"*/{gpu.MARKER}")):
        d = marker.parent
        name = a.name(d)
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").is_file() else {}
        out.append(
            {
                "case": name,
                "engine": "gpu (XLB lattice Boltzmann)",
                "cells": meta.get("cells"),
                "frames": len(list((d / "frames").glob("vortex_*.png"))) if (d / "frames").is_dir() else 0,
                "videos": sorted(p.name for p in d.glob("*.mp4")),
                "running_jobs": running.get(name, []),
            }
        )
    return out


def _split_results(d: Path) -> dict:
    """The latest time of a decomposed run when it has not been reconstructed yet."""
    procs = fields.processor_dirs(d)
    now = parallel.saved(d, procs)
    out = {"latest_time": now.serial[-1], "note": now.note} if now.note and now.serial else {}
    if now.split and parallel.holds_latest(d, procs):
        note = f"newer results are only in processor*/: run {parallel.merging(d, procs, _is_com())} to merge them"
        out |= {"latest_time_decomposed": now.split[-1], "note": f"{note}; {now.note}" if now.note else note}
    return out


def _field_bcs(path: Path) -> dict:
    d = _read_dict(path)
    if not d:
        return {"error": "could not parse" if _readable(path) else _OUTSIDE}
    out: dict = {}
    if "dimensions" in d:
        out["dimensions"] = d["dimensions"]
    out["internalField"] = _truncate(d.get("internalField"), 80)
    bcs = {}
    for patch, spec in (d.get("boundaryField") or {}).items():
        if isinstance(spec, dict):
            parts = [str(spec.get("type", "?"))]
            for k, v in spec.items():
                if k != "type":
                    parts.append(f"{k}={_truncate(v if isinstance(v, str) else '{...}', 60)}")
            bcs[patch] = "; ".join(parts)
        elif spec is None:
            bcs[patch] = "(directive)"
    out["boundaryField"] = bcs
    return out


def _initial_conditions(folder: Path) -> dict:
    return {f.name.removesuffix(".gz"): _field_bcs(f) for f in sorted(folder.iterdir()) if f.is_file() and not f.name.startswith(".")}


def _properties(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.glob("*")):
        if p.is_file() and p.stat().st_size < 200_000 and not p.name.endswith((".stl", ".obj", ".gz", ".eMesh")):
            if parsed := _read_dict(p):
                out[p.name] = _compact(parsed, depth=2, max_items=15)
            elif not _readable(p):
                out[p.name] = _OUTSIDE
    return out


def _numerics(folder: Path) -> dict:
    sol, sch = _read_dict(folder / "fvSolution"), _read_dict(folder / "fvSchemes")
    out = {}
    if sol:
        out["fvSolution"] = {k: _compact(v, 2) for k, v in sol.items() if k not in ("FoamFile", "solvers")}
        out["fvSolution"]["solvers"] = sorted(sol["solvers"]) if isinstance(sol.get("solvers"), dict) else []
    if sch:
        out["fvSchemes"] = {k: _compact(v, 1, 20) for k, v in sch.items() if k != "FoamFile"}
    return out | {n: _OUTSIDE for n in ("fvSolution", "fvSchemes") if not _readable(folder / n)}


@tool(READ_ONLY)
def case_summary(
    case: CaseArg,
    include_fields: Annotated[bool, Field(description="Include initial/boundary conditions of every field.")] = True,
) -> dict:
    """One-call overview of a case: solver, run control, mesh & patches, initial/boundary conditions, physics, numerics, results."""
    a = _app()
    d = a.case(case)
    control = _control(d)
    out: dict = {"case": a.name(d), "path": str(d), "solver": _solver_label(control)}
    keys = (
        "startFrom", "startTime", "stopAt", "endTime", "deltaT", "writeControl", "writeInterval",
        "adjustTimeStep", "maxCo", "maxAlphaCo", "writeFormat", "purgeWrite",
    )
    out["controlDict"] = {k: control[k] for k in keys if k in control}
    funcs = control.get("functions")
    if isinstance(funcs, dict):
        out["function_objects"] = {
            k: (dictparse.first_word(v.get("type")) if isinstance(v, dict) else "#include") for k, v in funcs.items()
        }
    fpath = d / "system" / "functions"
    if fpath.is_file():
        out["system/functions"] = _compact(_read_dict(fpath), depth=1) if _readable(fpath) else _OUTSIDE

    procs = fields.processor_dirs(d)
    split = validate.split_mesh(d, procs)  # e.g. from parallel snappyHexMesh
    patches, size = mesh.read_split(procs, at=split) if split else (mesh.read_boundary(d), mesh.mesh_size(d))
    regions = parallel.regions(d, control, _read_dict)
    out["mesh"] = {
        "exists": patches is not None,
        "size": size,
        "patches": patches,
        "regions": regions or None,
        **({"source": f"the {mesh.describe_split(fields.subdomains(procs), split)}"} if split else {}),
    } if (patches is not None or regions) else {"exists": False, "note": _no_mesh(d)}

    start = next((s for s in ("0", "0.orig") if (d / s).is_dir()), None) if include_fields else None
    if start:
        out["initial_conditions"] = {"dir": start, **_initial_conditions(d / start)}
        if start == "0.orig":
            out["initial_conditions"]["note"] = _RESTORE_NOTE
    out["constant"] = _properties(d / "constant")
    out |= _numerics(d / "system")
    if regions:
        out["regions"] = {}
        for r in regions[:12]:
            start = next((s for s in ("0", "0.orig") if (d / s / r).is_dir()), None) if include_fields else None
            rep = {
                "patches": [f"{b['name']} ({b['type']})" for b in (mesh.read_split(procs, r, split)[0] if split else mesh.read_boundary(d, r)) or []],
                "initial_conditions": _initial_conditions(d / start / r) if start else {},
                "constant": _properties(d / "constant" / r),
                **_numerics(d / "system" / r),
            }
            out["regions"][r] = {k: v for k, v in rep.items() if v}
        if len(regions) > 12:
            out["regions"]["..."] = f"{len(regions) - 12} more: {', '.join(regions[12:])}"

    times = fields.time_dirs(d)
    out["results"] = {
        "time_dirs": len(times),
        "first": times[0] if times else None,
        "latest": times[-1] if times else None,
        "processor_dirs": fields.subdomains(procs),
        **_split_results(d),
        "logs": sorted(p.name for p in d.glob("log.*")),
        "postProcessing": sorted(p.name for p in (d / "postProcessing").glob("*")) if (d / "postProcessing").is_dir() else [],
    }
    scripts = sorted(p.name for p in d.glob("All*") if p.is_file())
    if scripts:
        out["scripts"] = scripts
    jobs = a.jobs.running_for(a.name(d))
    if jobs:
        out["running_jobs"] = [j.public() for j in jobs]
    return out


@tool(READ_ONLY)
def validate_case(case: CaseArg) -> dict:
    """Pre-flight check without running anything: patch/boundary-condition mismatches, missing fields, properties files,
    solver entries, schemes or surfaces, wall functions on non-walls, leftover stopAt, run-control mistakes. Call it before a
    solver run. It finds common mistakes, not all of them: `checked` says what was looked at. Dimensions, misspelt types and
    models or wrong properties, for example, only show when the solver starts."""
    a = _app()
    d = a.case(case)
    foam = a.foam_if_any
    control = _control(d)
    regions = parallel.regions(d, control, _read_dict)
    if linked := [x for x in validate.sources(d, regions) if not _readable(d / x)]:  # the report quotes from what it reads
        return {"case": a.name(d), "verdict": "not checked", "skipped": [f"{x}: {_OUTSIDE}" for x in linked[:20]],
                "note": "Start the server with --root for the directory these links lead to, or replace them by copies."}
    rep = {"case": a.name(d), **validate.validate(d, foam and foam.flavor, regions)}
    np = fields.subdomains(fields.processor_dirs(d))
    # openfoam.org's `solver` is a module; the application is foamRun.
    solver = "foamMultiRun" if control.get("regionSolvers") else "foamRun" if control.get("solver") else _solver_of(control) or "foamRun"
    try:
        if np > 1:
            parallel.refuse_unfit(d, parallel.decide(d, np, solver, _is_com()))  # what it takes care of needs no mention
    except FoamError as e:
        why = str(e).removeprefix("Nothing was started: ")
        rep["warnings"].append(f"run(np={np}) would be refused. {why[:1].upper()}{why[1:]}")
    if np <= 1 and (found := parallel.from_other_mesh(d)):
        needed = any(validate.is_read(d, n, control, foam and foam.flavor) for n in found[1])
        rep["errors" if needed else "warnings"].append(found[0] if needed else f"{found[0]} A solver that reads them stops.")
        if needed:
            rep["verdict"] = "problems found"
    if wrong := parallel.in_wrong_cells(d, _is_com()):
        rep["warnings"].append(wrong.removeprefix("WARNING: "))
    if control.get("functions") and _functions_ignored(d):
        rep["warnings"].append("system/controlDict: OpenFOAM ignores `functions` there, because the case has a system/functions as well.")
    if rep["warnings"] and rep["verdict"] == "ready":
        rep["verdict"] = "ready, with warnings"
    return rep


@tool(READ_ONLY)
def compare_cases(
    case: CaseArg,
    other: Annotated[str, Field(description="Case to compare with, or a tutorial path from list_tutorials (e.g. the one this case was cloned from).")],
) -> dict:
    """What differs between two cases (or a case and its tutorial): dictionary entries as [other, case], files only in one of them.
    Formatting and comments are ignored; meshes, geometry and results are not compared."""
    a = _app()
    d = a.case(case)
    src, kind = _tutorial_or_case(other)
    return {"case": a.name(d), "other": f"{kind}:{other}", "values": "[other, case]", **compare.compare(d, src, readable=_readable)}


def _tutorial_or_case(source: str) -> tuple[Path, str]:
    a = _app()
    if f := a.foam_if_any:
        root = f.tutorials
        tut = root / source.strip("/")
        if (tut / "system").is_dir() and within(tut.resolve(), root.resolve()):
            return tut, "tutorial"
    try:
        return a.case(source), "case"
    except FoamError as e:
        if f and str(e).startswith("Case not found"):
            raise FoamError(f"There is no tutorial and no case '{source}'. list_tutorials and list_cases show what there is.") from None
        if f:
            raise
        raise FoamError(f"{e} Tutorials are not available: no OpenFOAM was found (see foam_info).") from None


@tool(DESTRUCTIVE)
@_exclusive
def clean_case(
    case: CaseArg,
    keep_mesh: Annotated[bool, Field(description="Keep constant/polyMesh. Mesh removal is refused when the case cannot regenerate it.")] = True,
    keep_logs: bool = False,
    keep_processor: Annotated[bool, Field(description="Keep processor* (decomposed) directories.")] = False,
    processor_only: Annotated[bool, Field(description="Remove nothing but the processor* directories, e.g. after reconstructPar.")] = False,
    discard_processor_data: Annotated[bool, Field(description="Allow deleting processor* dirs even when they hold a mesh or results that were never reconstructed.")] = False,
) -> dict:
    """Remove results: time directories after the first, postProcessing, logs, processor dirs and optionally the mesh."""
    a = _app()
    d = a.case(case)
    if a.jobs.running_for(a.name(d)):
        raise FoamError("Case has running jobs; stop them first.")
    procs = fields.processor_dirs(d)
    if processor_only:
        keep_processor, keep_logs, keep_mesh = False, True, True
    note = None
    if procs and keep_processor:
        parallel.remember(d)  # the logs that tell what has been reconstructed go
    if procs and not keep_processor and not discard_processor_data:
        unique = parallel.unreconstructed(d, procs)
        note = parallel.computed_again(d, procs, unique)
        if unique and not note:
            raise FoamError(
                f"Nothing was deleted: processor*/ holds {unique}, which the case itself does not have. {unique.ways(_is_com())} "
                "keep_processor=true cleans the rest."
            )
        if keep_mesh:
            parallel.refuse_cut_off(d, "Nothing was deleted")
    if not keep_mesh:
        case_file(d, "constant")  # refuses a link that leads out of the case: the mesh behind it is not this case's own
        regenerable = any((d / "system" / n).exists() for n in ("blockMeshDict", "snappyHexMeshDict")) or (
            (d / "Allrun").is_file() and re.search(r"blockMesh|snappyHexMesh|fluentMeshToFoam|gmshToFoam", (d / "Allrun").read_text(errors="replace"))
        )
        if not regenerable:
            raise FoamError("Refusing to delete constant/polyMesh: this case has no mesh generator to rebuild it. Nothing was removed.")
    removed = []
    targets = []
    first = _initial_time(d)
    if keep_mesh and not (keep_processor and keep_logs):  # they tell it; a mesh that blockMesh makes again has the order from before
        wrong = parallel.in_wrong_cells(d, _is_com(), fields.time_dirs(d) if processor_only else [first] if first else [])
        note = "; ".join(x for x in (note, wrong) if x) or None
    if not processor_only:
        for t in [t for t in fields.time_dirs(d) if t != first]:
            _remove(d / t)
            removed.append(t)
        targets += [d / "postProcessing", d / "VTK", d / "dynamicCode"]
    if not keep_processor:
        targets += fields.processor_dirs(d)
    for t in targets:
        if t.exists():
            _remove(t)
            removed.append(t.name)
    if not keep_logs:
        kept = "log.decomposePar" if keep_processor and procs else None  # it tells what was changed in processor*/ since
        for p in [p for p in d.glob("log.*") if p.is_file() and p.name != kept]:
            p.unlink()
            removed.append(p.name)
    if not keep_mesh:
        pm = d / "constant" / "polyMesh"
        if pm.exists():
            _remove(pm)
            removed.append("constant/polyMesh")
    out = {"case": a.name(d), "removed": removed}
    if not first and (d / "0.orig").is_dir():
        note = f"{note}. {_RESTORE_NOTE}" if note else _RESTORE_NOTE
    if note:
        out["note"] = note
    return out


def _initial_time(d: Path) -> str | None:
    """The time directory with the initial fields. If they are in 0.orig/ and were only restored in processor*/, the first one is a result."""
    first = next(iter(fields.time_dirs(d)), None)
    if first is None or float(first) == 0 or not (d / "0.orig").is_dir() or not any((d / first / "uniform").glob("time*")):
        return first
    control = _control(d)
    begins = dictparse.first_word(control.get("startFrom")) == "startTime" and dictparse.first_word(control.get("startTime"))
    return first if begins == first else None


@tool(DESTRUCTIVE)
@_exclusive
def delete_case(
    case: CaseArg,
    confirm: Annotated[bool, Field(description="Must be true to actually delete.")] = False,
) -> dict:
    """Permanently delete a case directory from the workspace."""
    a = _app()
    d = a.case(case, must_exist=False)
    _refuse_link(case, d)
    if not within(d, a.settings.workspace.resolve()):
        raise FoamError("Only cases inside the workspace can be deleted.")
    if not d.is_dir():
        raise FoamError(f"No case at {d}.")
    if any(d.iterdir()) and not _is_case(d):
        raise FoamError(f"{a.name(d)} is not a case (no system/ directory); it may hold several. Delete them one by one.")
    _refuse_nested(d)
    if a.jobs.running_for(a.name(d)):
        raise FoamError("Case has running jobs; stop them first.")
    if not confirm:
        return {"case": a.name(d), "deleted": False, "note": "Call again with confirm=true to delete."}
    _remove(d)
    return {"case": a.name(d), "deleted": True}


# ============================================================================ files & dictionaries


@tool(READ_ONLY)
def list_files(
    case: CaseArg,
    subdir: Annotated[str, Field(description="Directory inside the case to list, e.g. 'system' or 'constant/triSurface'.")] = "",
    depth: int = 2,
) -> list[str]:
    """List files in a case (sizes in bytes; long runs of time directories are collapsed)."""
    a = _app()
    d = a.case(case)
    base = case_file(d, subdir) if subdir else d
    if not base.is_dir():
        raise FoamError(f"{subdir} is not a directory.")
    out: list[str] = []
    times = set(fields.time_dirs(d)) if base == d else set()
    shown_times = sorted(times, key=float)
    keep_times = set(shown_times[:2] + shown_times[-2:])

    def walk(p: Path, level: int, prefix: str) -> None:
        entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name))
        collapsed = False
        for e in entries:
            if p == d and e.name in times and e.name not in keep_times:
                if not collapsed:
                    out.append(f"{prefix}... {len(times) - len(keep_times)} more time directories")
                    collapsed = True
                continue
            if e.is_symlink() and e.exists() and not _readable(e):
                out.append(f"{prefix}{e.name}  ({_OUTSIDE})")
            elif e.is_dir():
                out.append(f"{prefix}{e.name}/")
                if level < depth and not e.name.startswith("processor"):
                    walk(e, level + 1, prefix + "  ")
            else:
                out.append(f"{prefix}{e.name}  ({e.stat().st_size if e.exists() else 'broken link'})")
            if len(out) > 500:
                out.append("... truncated")
                return

    walk(base, 1, "")
    return out


@tool(READ_ONLY)
def read_file(
    case: CaseArg,
    path: Annotated[str, Field(description="File path relative to the case, e.g. 'system/fvSolution' or '0/U'.")],
    start_line: Annotated[int, Field(description="First line to return, counted from 1.")] = 1,
    max_lines: Annotated[int, Field(ge=1)] = 400,
    elide_lists: Annotated[bool, Field(description="Replace large nonuniform value lists with a placeholder.")] = True,
) -> str:
    """Read a text file from a case (dictionaries, logs, scripts). Large value lists are elided by default."""
    a = _app()
    d = a.case(case)
    p = case_file(d, path)
    if p.is_dir():
        raise FoamError(f"{path} is a directory: list_files shows what is in it.")
    if not p.is_file():
        raise FoamError(f"No such file: {path}")
    if p.stat().st_size > 50_000_000:
        raise FoamError("File is larger than 50 MB; use read_log with grep, or field_stats.")
    raw = p.read_bytes()
    if b"\0" in raw[:8000]:
        raise FoamError("Binary file; not shown.")
    text = raw.decode(errors="replace")
    if elide_lists:
        text = dictparse._elide_lists(text)
    lines = text.splitlines()
    start_line = max(1, start_line)
    chunk = lines[start_line - 1 : start_line - 1 + max_lines]
    footer = ""
    if start_line - 1 + max_lines < len(lines):
        footer = f"\n... ({len(lines)} lines total; continue with start_line={start_line + max_lines})"
    return "\n".join(chunk) + footer


@tool(WRITES)
def write_file(
    case: CaseArg,
    path: Annotated[str, Field(description="File path relative to the case.")],
    content: str,
    append: bool = False,
) -> dict:
    """Create or overwrite a file in a case (new dictionaries, STL-free text inputs, scripts). Prefer set_dict for edits."""
    a = _app()
    d = a.case(case)
    p = case_file(d, path)
    if p.name.startswith("All") and not a.settings.allow_scripts:
        raise FoamError("Writing case scripts is disabled on this server (--no-scripts).")
    if p.is_dir():
        raise FoamError(f"{path} is a directory.")
    p.parent.mkdir(parents=True, exist_ok=True)
    with a.editing(d):
        old_mtime = p.stat().st_mtime if p.is_file() else None
        _before_edit(d, p)
        with open(p, "a" if append else "w", newline="\n") as f:
            f.write(content)
    if p.name.startswith("All"):
        p.chmod(p.stat().st_mode | 0o755)
    out: dict = {"written": str(p.relative_to(d)), "bytes": p.stat().st_size}
    if p.parent.name in ("system", "constant", "0") or (p.parent.parent == d and fields._NUM_TIME.match(p.parent.name)):
        if ("FoamFile" in content or p.parent.name == "system") and a.foam_if_any:
            res = a.foam.dictionary([str(p.relative_to(d)), "-keywords"], d)
            if res.returncode != 0:
                out["warning"] = "OpenFOAM could not parse this file:\n" + (fatal_error(res.output) or logs_tail_text(res.output, 10))
            else:
                out["keywords"] = _keywords(res.stdout, str(p.relative_to(d)))
    if _edit_live(d, p, old_mtime):
        out["live"] = _live_note(str(p.relative_to(d)))
    return out


def _keywords(output: str, file: str) -> list[str]:
    """Keywords printed by foamDictionary; openfoam.com labels directives with file and line: '#includesystem/controlDict18'."""
    return [k.split(file)[0] if k.startswith("#") else k for k in output.split()]


def _resolve_source(raw: str) -> Path:
    """A readable source file: `$FOAM_TUTORIALS/...` or a path inside the workspace/allowed roots."""
    a = _app()
    raw = raw.strip()
    if m := re.match(r"^\$\{?FOAM_TUTORIALS\}?/?(.*)$", raw):
        tut = a.foam.tutorials.resolve()
        src, allowed = (tut / m.group(1)).resolve(), [tut]
    else:
        src = (a.settings.workspace.resolve() / Path(from_windows(raw)).expanduser()).resolve()
        allowed = list(a.settings.roots)
        if f := a.foam_if_any:
            allowed.append(f.tutorials.resolve())
    if not any(within(src, r) for r in allowed):
        raise FoamError(f"{src} is outside the workspace, allowed roots and tutorials. Start the server with --root <dir> to read from there.")
    if not src.exists():
        raise FoamError(f"Source not found: {src}")
    return src


def _check_links(src: Path, target: Path, case_dir: Path) -> None:
    """Refuse to copy a directory if links would take the copy to files outside the allowed roots, at either end."""
    for folder, dirs, files in os.walk(src, followlinks=True):
        for p in (Path(folder) / n for n in [*dirs, *files]):
            if p.is_symlink() and not _readable(p):
                raise FoamError(f"{p} is a link to {p.resolve()}, outside the allowed roots. Nothing was copied.")
            if p.is_symlink() and within(p.parent.resolve(), p.resolve()):
                raise FoamError(f"{p} is a link to a directory that contains it. Nothing was copied.")
            case_file(case_dir, str(target.relative_to(case_dir) / p.relative_to(src)))


@tool(WRITES)
def import_file(
    case: CaseArg,
    source: Annotated[str, Field(description="File or directory to copy: '$FOAM_TUTORIALS/resources/geometry/motorBike.obj.gz', "
                                 "or a path inside the workspace/allowed roots (Windows paths like C:\\\\models\\\\car.stl are accepted under WSL).")],
    dest: Annotated[str, Field(description="Destination inside the case: a directory ending in '/' (e.g. 'constant/geometry/') or a file path.")],
) -> dict:
    """Copy geometry (STL/OBJ), meshes or other files into a case, e.g. the surface for snappyHexMesh."""
    a = _app()
    d = a.case(case)
    src = _resolve_source(source)
    target = case_file(d, dest)
    if dest.endswith(("/", "\\")) or target.is_dir():
        target = case_file(d, str(target.relative_to(d) / src.name))  # there may be a link of that name
    if target == src or (src.is_dir() and within(target, src)):
        raise FoamError(f"{dest} is the source itself or lies inside it; choose another destination.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with a.editing(d):
        old_mtime = target.stat().st_mtime if target.is_file() else None
        _before_edit(d, target)
        if src.is_dir():
            _check_links(src, target, d)
            shutil.copytree(src, target, dirs_exist_ok=True)
            now = _time.time()
            for p in (target / p.relative_to(src) for p in src.rglob("*") if p.is_file()):
                if not any(fields.PROCESSOR_N.match(x) for x in p.relative_to(d).parts):  # there the times tell what belongs together
                    os.utime(p, (now, now))
        else:
            shutil.copy2(src, target)
            os.utime(target)  # a new file as far as the case is concerned, whatever the age of the original
            _edit_live(d, target, old_mtime)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) if target.is_dir() else target.stat().st_size
    return {"case": a.name(d), "copied": str(src), "to": str(target.relative_to(d)), "bytes": size}


# Directives with which expanding a dictionary may run code (that of openfoam.com's #eval is not compiled).
_CODE = re.compile(rb"#(calc|code|eval|include)")
_COMPILED = re.compile(rb"#(calc|code|include)")


def _dict_file(d: Path, file: str) -> tuple[Path, Path]:
    """A dictionary of a case, and the file that OpenFOAM reads for it."""
    p = case_file(d, file)
    return p, _effective(p)


@tool(READ_ONLY)
def get_dict(
    case: CaseArg,
    file: Annotated[str, Field(description="Dictionary path relative to the case, e.g. 'system/controlDict', '0/U'.")],
    entry: Annotated[str | None, Field(description="Entry path with '/' separators, e.g. 'boundaryField/inlet' or 'SIMPLE/residualControl'. Omit for the whole file.")] = None,
    keywords: Annotated[bool, Field(description="Only list the keywords at that level.")] = False,
    expand: Annotated[bool, Field(description="Expand #include, $macros and #calc first (code in #calc/#codeStream is compiled and run).")] = False,
) -> str:
    """Read a dictionary or one entry through OpenFOAM's foamDictionary (authoritative parsing)."""
    a = _app()
    d = a.case(case)
    p, source = _dict_file(d, file)
    if not source.is_file():
        raise FoamError(f"No such file: {file}")
    argv = [str(p.relative_to(d))]
    if entry:
        argv += ["-entry", entry]
    if keywords:
        argv.append("-keywords")
    if expand:
        if not a.settings.allow_scripts and _CODE.search(source.read_bytes()):
            raise FoamError("This file contains or includes code that expanding it could run, which is disabled on this server (--no-scripts).")
        argv.append("-expand")
    elif _is_com() and _COMPILED.search(text := source.read_bytes()) and has_if_blocks(text):
        raise FoamError(
            "This file has #if blocks, so openfoam.com's foamDictionary can only read it expanded, and that would run the code it contains "
            f"or includes. Use read_file{', or expand=true to run it' if a.settings.allow_scripts else ''}."
        )
    res = a.foam.dictionary(argv, d)
    if res.returncode != 0:
        if entry and (hint := _dots_hint(source, entry)):
            raise FoamError(hint[0].upper() + hint[1:])
        raise FoamError((fatal_error(res.output) or res.output[-2000:]) + ("" if expand else _unreadable(d, argv[0])))
    if keywords:
        return "\n".join(_keywords(res.stdout, argv[0]))
    text = dictparse._elide_lists(strip_banner(res.stdout) if not entry else res.stdout.strip())
    if len(text) > 60_000:
        text = text[:60_000] + "\n... truncated; request a narrower entry"
    return text


@tool(WRITES)
def set_dict(
    case: CaseArg,
    file: Annotated[str, Field(description="Dictionary path relative to the case, e.g. 'system/controlDict', '0/U', 'constant/momentumTransport'.")],
    set: Annotated[
        dict[str, str] | None,
        Field(description="Entries to set or add: {'endTime': '2000', 'boundaryField/inlet/value': 'uniform (5 0 0)', "
              "'RAS/model': 'kOmegaSST', 'boundaryField/outlet': '{ type zeroGradient; }'}. Values use OpenFOAM syntax without the trailing ';'. "
              "Patterns keep their quotes: 'solvers/\"(U|k)\"/tolerance'."),
    ] = None,
    remove: Annotated[list[str] | None, Field(description="Entry paths to remove.")] = None,
) -> dict:
    """Edit dictionary entries safely via foamDictionary (set/add/remove), then read them back. If one fails, none is changed."""
    a = _app()
    d = a.case(case)
    p, source = _dict_file(d, file)
    if not source.is_file():
        raise FoamError(f"No such file: {file}. Use write_file to create it.")
    if source != p and fields._NUM_TIME.match(p.parent.name):  # setFields and scripts start from X.orig, whatever X holds
        raise FoamError(f"No such file: {file}. OpenFOAM reads {file}.orig instead: edit that one.")
    if not set and not remove:
        raise FoamError("Nothing to do: give entries to `set` or to `remove`.")
    set, remove = {_checked_entry(k): v for k, v in (set or {}).items()}, [_checked_entry(k) for k in remove or []]
    if hint := next(filter(None, (_dots_hint(source, k) for k in [*set, *remove])), None):
        raise FoamError(f"Nothing was changed: {hint} A new entry that really has a dot in its name needs write_file.")
    with a.editing(d):
        _before_edit(d, p)
        old = p.stat().st_mtime_ns if "internalField" not in set and _is_time(d, p) and parallel.in_old_order(d, p) else None
        out = _set_dict(d, p, source, set, remove)
        if old is not None:  # its values are still those of the earlier mesh, which its age has to tell
            os.utime(p, ns=(old + 1000, old + 1000))
    if source != p:
        out["note"] = f"{file} did not exist and is now a copy of {file}.orig with these changes. From now on OpenFOAM reads it instead of the original."
    return out


def _dots_hint(source: Path, entry: str) -> str:
    """openfoam.com's foamDictionary separates by dots, this server does not: many names have one (`rho.air`)."""
    path = dictparse.slashes(dictparse.read(source), split_entry(entry)) if "." in entry else entry
    return f"there is no entry '{entry}'. Entry paths have slashes: '{path}'." if path != "/".join(split_entry(entry)) else ""


def _checked_entry(entry: str) -> str:
    """An entry path without blanks around it. foamDictionary takes the first word of `a b` for the name and the second for the value."""
    entry = entry.strip()
    parts = split_entry(entry) if entry.strip("/") else []
    if not parts or any(re.search(r"\s", x) for x in parts if not x.startswith(('"', "#"))):
        raise FoamError(f"Nothing was changed: '{entry}' is not the name of an entry. Give paths such as 'boundaryField/inlet/value', without blanks.")
    return entry


def _check_value(entry: str, value: str) -> None:
    """foamDictionary takes the first value or sub-dictionary it is given and drops the rest without a word."""
    tokens = dictparse.tokenize(value.rstrip().rstrip(";"))
    depth = 0
    for i, t in enumerate(tokens):
        depth += (t == "{") - (t == "}")
        if depth < 0 or (depth == 0 and (t == ";" or (t == "}" and tokens[0] == "{" and i + 1 < len(tokens)))):
            raise FoamError(
                f"Nothing was changed: the value for '{entry}' goes on after its end ('{' '.join(tokens[: i + 1][-6:])}'), and the rest would be "
                "lost. Give each entry separately in `set`, or a whole sub-dictionary as '{ a 1; b 2; }'."
            )
    if depth:
        raise FoamError(f"Nothing was changed: the value for '{entry}' lacks {depth} closing brace{'s' * (depth > 1)}.")


def _functions_ignored(case_dir: Path) -> bool:
    """openfoam.org 14 takes the function objects from system/functions if there is one, and then none from controlDict."""
    f = _app().foam_if_any
    return f is not None and f.flavor == "org" and (f.major or 0) >= 14 and (case_dir / "system" / "functions").is_file()


def _set_dict(d: Path, p: Path, source: Path, set: dict[str, str], remove: list[str]) -> dict:
    a = _app()
    for entry, value in set.items():
        _check_value(entry, str(value))
    rel = str(p.relative_to(d))
    done: dict = {}
    removed: list[str] = []
    text = source.read_bytes()
    a.foam.check_edit(rel, text)
    patterns = re.search(rb'(?:^|[{};])\s*"', text, re.M) or any(_PATTERN.search(x) for x in [*set, *remove])
    with _working_copy(d, p, source) as copy:
        for entry, value in set.items():
            value = str(value).rstrip().rstrip(";")
            if _is_directive(entry):
                res = _add_line(d, copy, entry, value)
            else:
                path, option = _how_to_set(d, copy, entry) if patterns else (entry, "-set")
                res = a.foam.dictionary([copy, "-entry", path, option, value], d)
            if res.returncode != 0:
                raise FoamError(f"Setting '{entry}' failed, so nothing was changed:\n" + (fatal_error(res.output) or res.output[-1500:]) + (_unreadable(d, copy) or _parent_hint(d, copy, entry, value)))
            back = a.foam.dictionary([copy, "-entry", entry], d)
            done[entry] = "added as a new line" if _is_directive(entry) else _truncate(back.stdout.strip(), 400)
        for entry in remove:
            if _is_directive(entry) and _level(d, copy, entry).count(split_entry(entry)[-1]) != 1:
                raise FoamError(f"foamDictionary cannot tell which line '{entry}' means, so nothing was changed. Take it out with read_file and write_file.")
            res = a.foam.dictionary([copy, "-entry", entry], d)  # openfoam.com says nothing when there is no such entry
            if res.returncode == 0 and patterns and (key := _covering(_level(d, copy, entry), split_entry(entry)[-1])):
                raise FoamError(
                    f"'{entry}' has no entry of its own that could be removed, so nothing was changed: "
                    f"the pattern {key} applies to it. To remove that one, give '{'/'.join([*split_entry(entry)[:-1], key])}'."
                )
            if res.returncode == 0:
                res = a.foam.dictionary([copy, "-entry", entry, "-remove"], d)
            if res.returncode != 0:
                raise FoamError(f"Removing '{entry}' failed, so nothing was changed:\n" + (fatal_error(res.output) or res.output[-1500:]) + _unreadable(d, copy))
            removed.append(entry)
    out = {"file": rel, "set": done, "removed": removed}
    if a.jobs.running_for(a.name(d)):
        out["live"] = _live_note(rel)
    if warning := _not_in_effect(d, p, rel, done, removed):
        out["warning"] = warning
    elif rel == "system/controlDict" and any(split_entry(e)[0] == "functions" for e in done) and _functions_ignored(d):
        out["warning"] = "OpenFOAM ignores `functions` in controlDict here, because the case has a system/functions: edit that file instead."
    return out


def _is_directive(entry: str) -> bool:
    """`#includeFunc yPlus` as an entry. foamDictionary takes `#includeFunc` for the keyword, which many lines can have."""
    return "".join(split_entry(entry)[-1:]).startswith("#")


def _add_line(d: Path, rel: str, entry: str, value: str) -> Completed:
    """Add a directive as a line of its own. foamDictionary of openfoam.org would replace the first line with that directive, and
    cannot read all arguments, so it adds an entry whose place the line then takes."""
    *parents, directive = split_entry(entry)
    res = _app().foam.dictionary([rel, "-entry", "/".join([*parents, "newLine_"]), "-add", "0"], d)
    if res.returncode != 0:
        return res
    text = re.sub(rb"\bnewLine_\s+0;", lambda _: f"{directive} {value}".strip().encode(), (d / rel).read_bytes())
    (d / rel).write_bytes(text)
    return _app().foam.dictionary([rel, "-keywords"], d)


_PATTERN = re.compile(r'"|(?:^|/)\(|\.\*')  # in an entry path: "(U|k)", or the same without its quotes


def _level(d: Path, rel: str, entry: str) -> list[str]:
    """The keywords beside an entry, as the file has them; none if the dictionary they would be in does not exist."""
    parent = "/".join(split_entry(entry)[:-1])
    res = _app().foam.dictionary([rel, *(["-entry", parent] if parent else []), "-keywords"], d)
    return [k.strip() for k in res.stdout.splitlines()] if res.returncode == 0 else []


def _covering(keywords: list[str], name: str) -> str | None:
    """The pattern that OpenFOAM applies to a name without an entry of its own: the last one that matches."""
    name = name.strip('"')
    if name in keywords or f'"{name}"' in keywords:
        return None
    for key in reversed(keywords):
        try:
            if key.startswith('"') and re.fullmatch(key.strip('"'), name):
                return key
        except re.error:
            pass
    return None


def _how_to_set(d: Path, rel: str, entry: str) -> tuple[str, str]:
    """The entry path and the option to set it with, in a file with patterns such as "(U|k)"."""
    keywords, name = _level(d, rel, entry), split_entry(entry)[-1]
    if name not in keywords and '"' not in name and (f'"{name}"' in keywords or name.startswith("(") or ".*" in name):
        entry, name = entry.removesuffix(name) + f'"{name}"', f'"{name}"'  # foamDictionary cannot write it without quotes
    # To set a new entry `U`, foamDictionary would first empty the pattern that has applied to it so far.
    return entry, "-set" if name in keywords or not keywords else "-add"


def _unreadable(d: Path, rel: str) -> str:
    """What to do about a file in which foamDictionary finds no entry because it cannot read it at all."""
    if _app().foam.dictionary([rel, "-keywords"], d).returncode == 0:
        return ""
    return f"\nfoamDictionary cannot read {rel}{' without expanding it' if _is_com() else ''}: use read_file and write_file."


def _parent_hint(d: Path, rel: str, entry: str, value: str) -> str:
    """What to do about an entry that could not be set because of the dictionary it should go to."""
    *parents, name = split_entry(entry)
    if not parents:
        return ""
    parent = "/".join(parents)
    if _app().foam.dictionary([rel, "-entry", parent, "-keywords"], d).returncode != 0:
        return f"\nTo add a new sub-dictionary, set it as a whole: {{'{parent}': '{{ {name} {value}; }}'}}."
    if key := _covering(_level(d, rel, parent), parents[-1]):
        return (
            f"\n'{parent}' has no entry of its own: the pattern {key} applies to it. Set '{'/'.join([*parents[:-1], key, name])}' to "
            f"change it for all names that match, or give '{parent}' a sub-dictionary of its own."
        )
    return ""


def _not_in_effect(d: Path, p: Path, rel: str, done: dict, removed: list[str]) -> str | None:
    """A warning for edits that OpenFOAM will not see. foamDictionary of openfoam.org changes the first definition of an entry
    it finds: with #if blocks that may be in a branch that is not used, and of two definitions OpenFOAM uses the last."""
    a = _app()
    text = p.read_bytes()
    if a.foam.flavor == "com":  # edits only files without #if blocks, and merges the definitions
        return None
    branches = has_if_blocks(text)
    entries = [*done, *removed]
    if not branches:
        count = {e: dictparse.definitions(text.decode(errors="replace"), split_entry(e)) if b"\0" not in text else [] for e in entries}
        entries = [e for e in entries if (len(count[e]) == len(split_entry(e)) if e in removed else any(n > 1 for n in count[e]))]
        if not entries:
            return None
    unsure = not a.settings.allow_scripts and bool(_CODE.search(text))
    differ = []
    for entry in [] if unsure else entries:
        res = a.foam.dictionary([rel, "-entry", entry, "-expand"], d)
        keyword, value = (res.stdout.split(None, 1) + ["", ""])[:2]
        if entry in removed:
            wrong = res.returncode == 0 and keyword == split_entry(entry)[-1].strip('"')  # it may be a pattern that applies now
        elif res.returncode != 0 or re.search(r"[$#]", done[entry]):
            wrong, unsure = False, True
        else:
            wrong = _truncate(res.stdout.strip(), 400) != done[entry]
        if wrong:
            differ.append(f"{entry} = {_truncate(' '.join(value.split()).rstrip(';'), 200)}")
    if differ:
        why = "has #if blocks, and the edit went to a branch that is" if branches else "defines this more than once, and the edit went to a definition that is"
        return f"This file {why} not in effect. OpenFOAM still reads {'; '.join(differ)}. Change what is in effect with read_file and write_file."
    if unsure and branches:
        return "This file has #if blocks: check with read_file that the edit is in the branch in effect."
    return f"This file defines {', '.join(entries)} more than once, and OpenFOAM uses the last definition: check with read_file that it is the right one." if unsure else None


# ============================================================================ running


@tool(WRITES)
def run(
    case: CaseArg,
    app: Annotated[str, Field(description="OpenFOAM application (blockMesh, snappyHexMesh, foamRun, simpleFoam, decomposePar, reconstructPar, setFields, ...) or a case script such as Allrun.")],
    args: Annotated[list[str] | None, Field(description="Command-line arguments, e.g. ['-overwrite'] or ['-dict', 'system/blockMeshDict.fine'].")] = None,
    np: Annotated[int, Field(description="MPI ranks. >1 runs with mpirun and -parallel, decomposing the case first if needed.", ge=1)] = 1,
    wait_seconds: Annotated[float | None, Field(description="How long to wait for completion before returning a job id (default ~45 s). 0 returns immediately.")] = None,
    decompose_method: Annotated[str | None, Field(description="Decomposition method (scotch, hierarchical, simple...) if the case must be decomposed for np>1. Default: the case's decomposeParDict, else scotch.")] = None,
    log: Annotated[str | None, Field(description="Log file name (default log.<app>; the previous one is kept as .1).")] = None,
) -> dict:
    """Run an OpenFOAM application or case script as a background job; waits briefly and reports the outcome or progress."""
    a = _app()
    d = a.case(case)
    args = _unquoted(args)
    notes = []
    app = app.strip()
    if np > 1 and app.removeprefix("./").startswith("All"):
        notes.append("np is ignored for case scripts: they start their own parallel steps.")
        np = 1
    elif np > 1:
        a.foam.resolve_app(app, d, a.settings.allow_scripts)  # refuse unknown applications before decomposing anything
    with a.jobs.starting(a.name(d)):
        both = " To run both at once anyway, give this run its own `log` name."
        others = _refuse_busy_case(d, [] if log else [app], both)
        _need_initial_fields(d, app, np)
        if app in parallel.BY_REGION and not any(x.startswith(("-region", "-allRegions")) for x in args):
            if more := parallel.region_options(d, app):
                first, *further = parallel.passes(d, more)
                args += first
                notes.append(
                    f"only {f'region {first[1]}' if first else 'the main region'}: run it again with args {' and '.join(str(x) for x in further)} (regions "
                    "that are not listed in constant/regionProperties, or some of which have no mesh yet, need a call of their own)" if further
                    else f"added {' '.join(first)}: the case has several regions"
                )
        parallel.remember(d)
        if app == "reconstructPar":
            parallel.refuse_reconstruction(d, args, _is_com())
            if note := parallel.overwritten(d, args):
                notes.append(note)
        if np > 1:
            if app == "decomposePar":
                notes.append(f"decomposing into {np} subdomains with method '{_set_subdomains(d, np, decompose_method)}'")
                np = 1
            elif not a.foam.supports_parallel(app):
                notes.append(f"{app} has no parallel mode; it was run in serial.")
                np = 1
            elif note := _ensure_decomposed(d, np, decompose_method, app, args):
                notes.append(note)
        if (np > 1 or app == "reconstructPar") and (note := _match_subdomains(d, np)):
            notes.append(note)
        if logs.is_solver(app) and (note := _earlier_results(d, np)):
            notes.append(note)
        if parallel.keeps_order(app) and np == 1 and (note := parallel.in_wrong_cells(d, _is_com())):
            notes.append(note)
        job = _start(d, app, args, np, log, both)
    job = _wait(job, a.settings.wait_seconds if wait_seconds is None else wait_seconds)
    rep = _job_report(job)
    if app == "checkMesh" and not job.running:
        rep["check"] = mesh.parse_check_mesh(Path(job.log).read_text(errors="replace"))
    if notes:
        rep["notes"] = notes
    if others:
        rep["warning"] = f"Other jobs were already running on this case: {others}"
    return rep


def _earlier_results(d: Path, np: int) -> str | None:
    """Point out saved times that make a run end at once, or that it will not overwrite."""
    procs = fields.processor_dirs(d) if np > 1 else []
    times = parallel.split_times(procs) if procs else fields.time_dirs(d)
    start, end = parallel.start_time(d, times), _end_time(d)
    if start is None or end is None or end != end:
        return None
    if float(start) < end and start in parallel.saved(d, procs).old and _latest_time(d):
        return (
            f"WARNING: with startFrom latestTime this run goes on from time {start}, which an earlier and longer run has left; the last one ended before "
            "that. If this is not wanted, stop it, delete the later times or set startTime, and start again."
        )
    if float(start) >= end:
        return f"The run starts from time {start}, which is not before endTime {end:g}: there is nothing to compute. Check startFrom/startTime and endTime."
    if float(times[-1]) > end * (1 + 1e-9):
        return (
            f"Results of an earlier run, up to time {times[-1]}, stay beside those of this run, which ends at {end:g}. The tools leave them out when "
            "asked for the latest time, but a later run with startFrom latestTime would begin there. clean_case deletes ALL results, so use "
            "it before a run, not after it."
        )
    return None


def _latest_time(d: Path) -> bool:
    return (dictparse.first_word(_control(d).get("startFrom")) or "latestTime") == "latestTime"


def _need_initial_fields(d: Path, app: str, np: int = 1) -> None:
    """Without 0/, setFields reports success having done nothing, and a solver stops with a missing file."""
    if not (logs.is_solver(app) or app == "setFields") or not (d / "0.orig").is_dir() or parallel.start_time(d, fields.time_dirs(d)):
        return
    procs = fields.processor_dirs(d) if np > 1 else []
    if not (procs and parallel.start_time(d, parallel.split_times(procs))):
        raise FoamError(f"There are no fields to start {app} from. {_RESTORE_NOTE}")


class Step(BaseModel, extra="forbid"):
    app: str = Field(description="OpenFOAM application or case script.")
    args: list[str] = Field(default=[], description="Its command-line arguments.")
    np: int = Field(default=1, ge=1, description="MPI ranks.")


@tool(WRITES)
def run_sequence(
    case: CaseArg,
    steps: Annotated[
        list[str | Step],
        Field(description="Steps in order: command lines such as 'snappyHexMesh -overwrite', or {'app': 'foamRun', 'np': 4, 'args': [...]} "
              "for parallel runs. E.g. ['blockMesh', {'app': 'foamRun', 'np': 4}, 'reconstructPar -latestTime'].", min_length=1, max_length=50),
    ],
    wait_seconds: Annotated[float | None, Field(description="How long to wait before returning a job id (default ~45 s). 0 returns immediately.")] = None,
    decompose_method: Annotated[str | None, Field(description="Decomposition method if a step with np>1 has to decompose the case.")] = None,
) -> dict:
    """Run several applications one after the other as ONE unattended background job (e.g. mesh, solve, reconstruct).

    Stops at the first step that fails. The case is decomposed when the first parallel step needs it. Every step
    writes its own log.<app>; job_status and solver_progress follow the step that is running.
    """
    a = _app()
    d = a.case(case)
    with a.jobs.starting(a.name(d)):
        job, plan, notes, others = _start_sequence(d, steps, decompose_method)
    rep = _job_report(_wait(job, a.settings.wait_seconds if wait_seconds is None else wait_seconds))
    rep["planned"] = [s["app"] + (f" (np={s['np']})" if s["np"] > 1 else "") for s in plan]
    if notes:
        rep["notes"] = notes
    if others:
        rep["warning"] = f"Other jobs were already running on this case: {others}"
    return rep


def _start_sequence(d: Path, steps: list[str | Step], decompose_method: str | None) -> tuple[Job, list[dict], list[str], list[str]]:
    a = _app()
    foam = a.foam
    notes: list[str] = []
    plan: list[dict] = []
    used: dict[str, int] = {}
    ranks: set[int] = set()
    split: set[int] = set()  # what decomposePar is asked for
    for raw in steps:
        if isinstance(raw, str):
            try:
                words = shlex.split(raw)
            except ValueError as e:
                raise FoamError(f"Cannot parse step {raw!r}: {e}") from None
            if not words:
                raise FoamError("Empty step.")
            step = Step(app=words[0], args=words[1:])
        else:
            step = raw if isinstance(raw, Step) else Step(**raw)
        app = step.app.strip()
        foam.resolve_app(app, d, a.settings.allow_scripts)
        np = step.np
        if np > 1 and app == "decomposePar":
            split.add(np)
            np = 1
        elif np > 1 and (app.removeprefix("./").startswith("All") or not foam.supports_parallel(app)):
            notes.append(f"{app} has no parallel mode; it runs in serial.")
            np = 1
        name = f"log.{Path(app).name.lstrip('./')}"
        used[name] = used.get(name, 0) + 1
        entry = {"app": app, "args": _unquoted(step.args), "np": np, "log": str(d / (name if used[name] == 1 else f"{name}-{used[name]}"))}
        if np > 1:
            ranks.add(np)
        plan.append(entry)
    if len(ranks | split) > 1:
        raise FoamError(f"All parallel steps must use the same np (got {sorted(ranks | split)}).")
    for s in plan:
        if s["app"] == RESTORE or s["app"].removeprefix("./").startswith("All"):
            break  # from here on there are initial fields
        _need_initial_fields(d, s["app"], s["np"])
    others = _refuse_busy_case(d, [s["app"] for s in plan])
    dicts: dict[str, str] = {}
    first = next((i for i, s in enumerate(plan) if s["np"] > 1), len(plan))
    if ranks:
        np = next(iter(ranks))
        # The worker decides again when it comes to a parallel step. What is certain to fail is better refused now.
        remesh = any(s["app"] in parallel.MESHERS for s in plan[:first])
        settled = any(s["app"] in ("reconstructPar", "reconstructParMesh") or parallel.is_script(s["app"]) for s in plan[:first])
        _refuse_rewrite(d, parallel.Action([]) if settled else parallel.decide(d, np, plan[first]["app"], _is_com(), remesh, plan[first]["args"]))
    divided = next((i for i, s in enumerate(plan) if s["app"] == "decomposePar" or parallel.is_script(s["app"])), first)
    if any(s["app"] == "reconstructPar" for s in plan[: min(first, divided)]) and (note := _match_subdomains(d, 1)):
        notes.append(note)
    if ranks or split:
        np = next(iter(ranks | split))
        meshes = any(s["app"] == "snappyHexMesh" and s["np"] > 1 for s in plan)
        before = {p: p.read_bytes() for p in _decompose_dicts(d)}
        method = _set_subdomains(d, np, decompose_method, "snappyHexMesh" if meshes else "")
        if before and fields.subdomains(fields.processor_dirs(d)) not in (0, np):
            # Earlier steps still need the old number: openfoam.org's reconstructPar goes by it. The worker writes the new one.
            dicts = {str(p.relative_to(d)): p.read_text() for p in _decompose_dicts(d)}
            for p, content in before.items():
                p.write_bytes(content)
        notes.append(f"parallel steps use {np} subdomains (method '{method}')")
    solver = next((i for i, s in enumerate(plan) if logs.is_solver(s["app"])), None)
    if solver is not None and not any(parallel.is_script(s["app"]) for s in plan[:solver]) and (note := _earlier_results(d, plan[solver]["np"])):
        notes.append(note)
    for s in plan:
        s["argv"] = _command(d, s["app"], s.pop("args"), s["np"])
        if s["np"] > 1:
            s["decompose"] = foam.resolve_app("decomposePar")
    log = d / "log.sequence"
    parallel.remember(d)
    _restore_pending(d)
    with a.start_lock:
        logs_used = [s["log"] for s in plan] + ([str(d / "log.decomposePar")] if ranks else [])
        _refuse_busy_logs(d, [log, *map(Path, logs_used)])
        job_id = a.jobs.new_id("sequence")
        pidfile = a.jobs.pidfile(job_id, foam)
        for s in plan:
            for key in ("argv", "decompose"):
                if key in s:
                    s[key] = foam.wrap(s[key], d, pidfile)
        spec = a.jobs.steps_file(job_id)
        spec.write_text(json.dumps({"cwd": str(d), "com": _is_com(), "dicts": dicts, "steps": plan}, indent=1))
        for p in [log, *map(Path, logs_used)]:
            a.jobs.rotate_log(p)
        worker = [sys.executable, str(Path(__file__).with_name("_sequence.py")), str(spec)]
        job = a.jobs.start(d, a.name(d), "sequence", worker, log, foam, np=max(ranks, default=1), job_id=job_id, on_host=True, logs=logs_used)
    return job, plan, notes, others


@tool(READ_ONLY)
def job_status(
    job_id: Annotated[str | None, Field(description="Job to inspect. Omit to list running and recent jobs.")] = None,
    wait_seconds: Annotated[float, Field(description="Wait up to this long for the job to finish before reporting.")] = 0,
) -> dict:
    """Status of a job (progress, residuals, errors, log tail) or a list of running and recent jobs."""
    a = _app()
    if job_id:
        job = _wait(a.jobs.get(job_id), wait_seconds)
        return _job_report(job)
    jobs = a.jobs.all()
    for j in jobs:
        _after_finish(j)
    running = [j.public() for j in jobs if j.running]
    recent = [j.public() for j in jobs if not j.running][:15]
    a.jobs.prune()
    return {"running": running, "recent": recent}


@tool(DESTRUCTIVE)
def stop_job(
    job_id: str,
    mode: Annotated[
        Literal["write", "now", "kill"],
        Field(description="'write': solver writes the current time and exits cleanly (controlDict stopAt writeNow); "
              "'now': exit at next step without writing; 'kill': terminate the process group immediately."),
    ] = "write",
) -> dict:
    """Stop a running job, gracefully (results written) or forcibly."""
    a = _app()
    job = a.jobs.get(job_id)
    if not job.running:
        return {"job": job.public(), "note": "Job is not running."}
    stop_file = a.jobs.steps_file(job.id).with_suffix(".steps.stop") if job.is_sequence else None  # no steps after the current one
    note = None
    if mode in ("write", "now"):
        d = a.case(job.case)
        log = _active_log(job, d)
        if not (log and log.is_file() and a.logs.get(log).times):
            note = "No solver is running or has come to its first time step, so the job was terminated instead of being asked to stop."
        elif not logs.heeds_stop(log):
            note = "The application that was running does not look at stopAt as solvers do, so the job was terminated."
        else:
            control, source = _dict_file(d, "system/controlDict")
            before = {"stop_requested": job.stop_requested, "restore": job.restore}
            target = "writeNow" if mode == "write" else "noWriteNow"
            try:
                with a.editing(d), _working_copy(d, control, source) as copy:
                    text = source.read_bytes()
                    a.foam.check_edit("system/controlDict", text)
                    if not _is_com() and max(dictparse.definitions(text.decode(errors="replace"), ["stopAt"]), default=1) > 1:
                        raise FoamError("system/controlDict defines stopAt more than once, and the solver would not see the change.")
                    prev = a.foam.dictionary([copy, "-entry", "stopAt", "-value"], d)
                    original = prev.stdout.strip() or "endTime"
                    if original in ("writeNow", "noWriteNow"):  # a previous stop is still pending
                        original = job.restore.get("stopAt", "endTime")
                    a.jobs.mark_stop(job, mode, {"stopAt": original})  # first, so that the entry is restored whatever happens next
                    if stop_file:
                        stop_file.touch()
                    res = a.foam.dictionary([copy, "-entry", "stopAt", "-set", target], d)
                    if res.returncode != 0:
                        raise FoamError("Could not edit controlDict: " + (fatal_error(res.output) or res.output[-800:]))
            except (FoamError, OSError) as e:
                a.jobs.update(job, **before)
                if stop_file and not before["stop_requested"]:
                    stop_file.unlink(missing_ok=True)
                raise FoamError(
                    f"{e} The job goes on. To end the solver cleanly, add the line `stopAt {target};` at the end of system/controlDict with write_file "
                    "(append=true) and take it out again afterwards; mode='kill' ends it at once without writing."
                ) from None
            job = _wait(job, 30)
            rep = {"job": job.public()}
            rep["note"] = (
                f"stopAt set to {target}; the solver stops at its next time step (requires runTimeModifiable yes). "
                f"stopAt will be restored to '{original}' when the job ends."
                if job.running
                else "Stopped cleanly."
            )
            if source != control:
                rep["note"] += " system/controlDict is now a copy of controlDict.orig, and OpenFOAM reads it instead of the original."
            return rep
    foam = a.foam if job.pidfile else None  # only container jobs need it, and GPU jobs run without any OpenFOAM
    if stop_file:
        stop_file.touch()
    a.jobs.mark_stop(job, "kill")
    a.jobs.kill(job, signal.SIGTERM, foam)
    job = _wait(job, 5)
    if job.running:
        a.jobs.kill(job, signal.SIGKILL, foam)
        job = _wait(job, 3)
    return {"job": job.public(), **({"note": note} if note else {})}


@tool(READ_ONLY)
def read_log(
    case: CaseArg,
    log: Annotated[str | None, Field(description="Log file, e.g. 'log.foamRun' or just 'foamRun'. Default: most recently modified log.")] = None,
    tail: Annotated[int, Field(description="Number of trailing lines to return (ignored with grep).", ge=1)] = 80,
    grep: Annotated[str | None, Field(description="Regex; return matching lines (with line numbers) instead of the tail.")] = None,
) -> str:
    """Read the tail of a log, or grep it (e.g. 'FOAM Warning|bounding|Courant')."""
    a = _app()
    d = a.case(case)
    if log:
        p = _find_log(d, log)
    else:
        candidates = [x for x in d.glob("log.*") if x.is_file() and _readable(x)]
        if not candidates:
            raise FoamError(f"No log.* files in this case{''.join(f'; {x.name}: {_OUTSIDE}' for x in d.glob('log.*') if not _readable(x))}.")
        p = max(candidates, key=lambda x: x.stat().st_mtime)
    if grep:
        rx = _regex(grep)
        hits = []
        with open(p, errors="replace") as f:
            for i, line in enumerate(f, 1):
                if rx.search(line):
                    hits.append(f"{i}: {line.rstrip()}")
                    if len(hits) >= 300:
                        hits.append("... more matches truncated")
                        break
        return f"[{p.name}]\n" + ("\n".join(hits) or "(no matches)")
    return f"[{p.name}]\n" + logs.tail(p, tail)


@tool(READ_ONLY)
def solver_progress(
    case: CaseArg,
    log: Annotated[str | None, Field(description="Solver log; default is the most recent log containing time steps.")] = None,
    plot: Annotated[bool, Field(description="Also return a residual (and Courant) plot image.")] = False,
):
    """Convergence report from a solver log: state (converged/diverging/failed...), residuals and trends, Courant, continuity, ETA."""
    a = _app()
    d = a.case(case)
    if log:
        p = _find_log(d, log)
    else:
        p = logs.find_solver_log(d, _readable)
        if p is None:
            names = sorted(x.name if _readable(x) else f"{x.name} ({_OUTSIDE})" for x in d.glob("log.*"))
            raise FoamError(f"No solver log found in this case. Logs: {names or 'none'}")
    jobs = [j for j in a.jobs.running_for(a.name(d)) if _active_log(j, d) == p]
    data = a.logs.get(p)
    rep = {"case": a.name(d), "log": p.name, **_progress(d, data, bool(jobs))}
    rep["running"] = bool(jobs)
    if jobs:
        rep["job_id"] = jobs[0].id
        if rep["state"] == "in_progress" and not data.times:
            rep["state"] = "starting"
    if not plot:
        return rep
    cour = None
    if rows := [c for c in data.courant if c[0] >= 0]:
        cour = ([data.times[c[0]] for c in rows], [c[1] for c in rows], [c[2] for c in rows])
    png = plotting.residuals(logs.series(data), f"{a.name(d)} - {p.name}", cour)
    return [rep, Image(data=png, format="png")]


# ============================================================================ geometry, estimates & mesh


@tool(READ_ONLY)
def geometry_info(
    geometry: Annotated[str, Field(description="STL or OBJ (optionally .gz): a path inside the workspace or allowed roots, e.g. "
                                   "'mycase/constant/geometry/car.stl', or '$FOAM_TUTORIALS/resources/geometry/motorBike.obj.gz'.")],
    flow_axis: Annotated[str | None, Field(description="Flow direction (x, y, z, or e.g. '-x') to also get a suggested external-flow domain, background cell size and locationInMesh.")] = None,
) -> dict:
    """Inspect a surface before meshing it: bounds, likely unit mistakes, watertightness, normals, volume, frontal (projected) areas, named parts."""
    src = _resolve_source(geometry)
    if not src.is_file():
        raise FoamError(f"{geometry} is not a file.")
    return {"file": str(src), **surface.inspect(src, flow_axis)}


@tool(READ_ONLY)
def flow_calculator(
    speed: Annotated[float, Field(description="Reference speed in m/s.", gt=0)],
    length: Annotated[float, Field(description="Reference length in m: chord or body length; the hydraulic diameter with internal=true.", gt=0)],
    fluid: Annotated[str, Field(description="'air', 'water', 'mars', or 'custom' with rho and nu.")] = "air",
    rho: Annotated[float | None, Field(description="Density in kg/m3 (overrides the fluid's).")] = None,
    nu: Annotated[float | None, Field(description="Kinematic viscosity in m2/s (overrides the fluid's).")] = None,
    y_plus: Annotated[float, Field(description="Target y+ of the first cell: about 1 to resolve the wall, 30-300 for wall functions.", gt=0)] = 30.0,
    expansion_ratio: Annotated[float, Field(ge=1, le=2)] = 1.2,
    intensity: Annotated[float, Field(description="Inlet turbulence intensity as a fraction (0.05 = 5 %).", gt=0, lt=1)] = 0.05,
    turbulence_length: Annotated[float | None, Field(description="Turbulence length scale in m (default 0.07 x length).", gt=0)] = None,
    viscosity_ratio: Annotated[float | None, Field(description="Inlet nut/nu instead of a length scale; 1-10 is usual for external aerodynamics.", gt=0)] = None,
    area: Annotated[float | None, Field(description="Reference area in m2: returns the force that corresponds to a coefficient of 1.", gt=0)] = None,
    cell_size: Annotated[float | None, Field(description="Smallest streamwise cell in m: returns the time step for the Courant number.", gt=0)] = None,
    courant: Annotated[float, Field(gt=0)] = 1.0,
    internal: Annotated[bool, Field(description="Pipe or duct flow instead of external flow.")] = False,
) -> dict:
    """Estimates for setting up a case: Reynolds number and regime, first cell height and layers for a target y+, inlet k/epsilon/omega/nut/nuTilda, time step."""
    return flowcalc.estimate(speed, length, fluid, rho, nu, y_plus, expansion_ratio, intensity, turbulence_length, viscosity_ratio, area, cell_size, courant, internal)


@tool(WRITES)  # log.checkMesh and, with some options, sets of bad cells
def check_mesh(
    case: CaseArg,
    run: Annotated[bool, Field(description="Run checkMesh now (false: parse the existing log.checkMesh).")] = True,
    args: Annotated[list[str] | None, Field(description="Extra checkMesh options, e.g. ['-allGeometry', '-allTopology'] or ['-latestTime'].")] = None,
    region: Annotated[str | None, Field(description="Region of a multi-region case (default: every region in turn).")] = None,
    wait_seconds: float = 120,
) -> dict:
    """Run checkMesh and return structured mesh statistics, failed checks and practical advice."""
    a = _app()
    d = a.case(case)
    regions = parallel.split_regions(d)
    if region is not None and region not in regions:
        raise FoamError(f"No region '{region}' with a mesh. Regions: {regions or 'none'}.")
    if region is None and regions and not any(x.startswith(("-region", "-allRegions")) for x in args or []):
        reports = {}
        for r in regions:
            reports[r] = {k: v for k, v in check_mesh(case, run, args, r, wait_seconds).items() if k != "case"}
            if "job" in reports[r]:
                break
        return {"case": a.name(d), "regions": reports}
    log = d / (f"log.checkMesh.{region}" if region else "log.checkMesh")
    checked: dict = {}
    if run:
        # A decomposed case may have its current mesh in processor*/ only (parallel snappyHexMesh): check the newer one.
        procs = fields.processor_dirs(d)
        serial = procs and parallel.changed_mesh(d, procs)
        np = 1 if serial else fields.subdomains(procs) or 1
        chosen = ["-region", region] if region else []
        with a.jobs.starting(a.name(d)):
            note = _match_subdomains(d, np) if np > 1 else None
            job = _start(d, "checkMesh", [*chosen, *_unquoted(args)], np=np, log_name=log.name)
        job = _wait(job, wait_seconds)
        if job.running:
            again = f"check_mesh('{case}', {f'region={region!r}, ' if region else ''}run=false)"
            return {"job": job.public(), "hint": f"checkMesh still running; call {again} after it finishes."}
        if job.returncode and not fatal_error(log.read_text(errors="replace")):
            raise FoamError("checkMesh failed:\n" + logs.tail(log, 25))
        checked = {"checked": f"the mesh in processor*/ ({np} subdomains)"} if np > 1 else {}
        if note:
            checked["note"] = note
    if not log.is_file():
        raise FoamError(f"No {log.name} yet; call with run=true.")
    text = log.read_text(errors="replace")
    if err := fatal_error(text):
        raise FoamError("checkMesh failed:\n" + err)
    return {"case": a.name(d), **checked, **mesh.parse_check_mesh(text)}


# ============================================================================ post-processing


# Without the solver's models openfoam.com does not fail on these: it overwrites good results with zeros.
_NEEDS_MODELS = re.compile(r"yPlus|wall(ShearStress|HeatFlux|HeatTransferCoeff)|shearStress|heatTransferCoeff|force|turbulence(Fields|Intensity)")


@tool(WRITES)
def post_process(
    case: CaseArg,
    func: Annotated[str, Field(description="Function, e.g. 'mag(U)', 'vorticity', 'yPlus', 'wallShearStress', \"patchAverage(p, patch=outlet)\" (openfoam.com: name=outlet), 'Q'. List options with foam_reference('functions').")],
    time: Annotated[str, Field(description="'latest', 'all', or a time value / range like '100:200'.")] = "latest",
    with_solver: Annotated[bool | None, Field(description="Construct the solver's physical models. Default: for the functions that need them (yPlus, wallShearStress, wallHeatFlux, forces, turbulenceFields).")] = None,
    args: list[str] | None = None,
    wait_seconds: float = 120,
) -> dict:
    """Run a post-processing function object on saved results (writes fields and/or postProcessing/ data)."""
    a = _app()
    d = a.case(case)
    f = a.foam
    # Results of a decomposed run that was not reconstructed live in processor*/: process them in parallel.
    procs = fields.processor_dirs(d)
    if time == "latest" or fields._NUM_TIME.match(time):
        at, in_split, note = parallel.pick(d, procs, time)
        if at is None and time != "latest" and (there := _all_times(fields.time_dirs(d), parallel.split_times(procs))):
            raise FoamError(f"No time '{time}'. Available: {there}")  # OpenFOAM would take the nearest one
    else:
        at, in_split, note = None, parallel.holds_most(d, procs), None
    argv = ["-func", func]
    if time == "latest" and at in (None, *fields.time_dirs(procs[0] if in_split else d)[-1:]):
        argv.append("-latestTime")
    elif time != "all":
        argv += ["-time", at if time == "latest" else time]
    solver = _solver_of(_control(d))
    if with_solver is None:
        with_solver = solver is not None and _NEEDS_MODELS.match(func) is not None
    if with_solver:
        if f.uses_foam_run:
            app_name = f.post_process_app
            argv += ["-solver", solver or ""]
        else:
            app_name = solver or f.post_process_app
            argv = ["-postProcess", *argv]
    else:
        app_name = f.post_process_app
    np = fields.subdomains(procs) if in_split else 1

    def snapshot() -> dict[Path, float]:
        watched = [d / "postProcessing", *(d / t for t in fields.time_dirs(d)), *(procs[:1] if np > 1 else [])]
        return {p: p.stat().st_mtime for w in watched if w.is_dir() for p in w.rglob("*") if p.is_file()}

    before = snapshot()
    with a.jobs.starting(a.name(d)):
        if np > 1:
            note = "; ".join(x for x in (note, _match_subdomains(d, np)) if x)
        job = _start(d, app_name, [*argv, *_unquoted(args)], np=np, log_name=f"log.{f.post_process_app}")
    job = _wait(job, wait_seconds)
    rep = _job_report(job, tail_lines=30)
    if note:
        rep["note"] = note
    if not job.running:
        text = Path(job.log).read_text(errors="replace")
        times = re.findall(r"^Time = (\S+)", text, re.M)
        at = {t.removesuffix("s") for t in times}  # a solver that is still running may have written other times meanwhile
        changed = [p for p, m in snapshot().items() if before.get(p) != m and ("postProcessing" in p.parts or at & {*p.relative_to(d).parts})]
        rep["postProcessing_files"] = sorted(str(p.relative_to(d)) for p in changed if "postProcessing" in p.parts)[:50]
        rep["fields_written"] = sorted({f"{p.parent.name}/{p.name}" for p in changed if "postProcessing" not in p.parts})[:50]
        if others := [j.id for j in a.jobs.running_for(a.name(d))]:
            rep["note"] = "; ".join(x for x in (note, f"{others[0]} is running on this case too: files it has written meanwhile may be among these") if x)
        rep["times"] = times if len(times) <= 8 else [*times[:3], "...", *times[-3:]]
        trouble = re.search(r"^(?!.* not active: ).*(?:failed to execute|[Cc]annot find|not be calculated|Unknown function|not found).*$", text, re.M)
        if job.returncode == 0 and trouble:
            rep["warning"] = f"The function may not have run: '{trouble.group(0).strip()}'. See log_tail."
        elif job.returncode == 0 and not changed:
            rep["warning"] = "Nothing was written; see log_tail."
    return rep


@tool(READ_ONLY)
def list_postprocessing(case: CaseArg) -> list[dict]:
    """List function-object output files under postProcessing/ with their column names."""
    a = _app()
    out = sorted(postproc.list_outputs(a.case(case), 10_000, _readable), key=lambda g: "columns" not in g)  # tables first
    if len(out) > 100:
        where = Counter("/".join(g["latest"].split("/")[:2]) for g in out[100:]).most_common()
        out[100:] = [{"note": f"{len(out) - 100} more are not listed: {', '.join(f'{n} in {k}/' for k, n in where[:20])}{', ...' if len(where) > 20 else ''}"}]
    return out


@tool(READ_ONLY)
def read_postprocessing(
    case: CaseArg,
    path: Annotated[str, Field(description="File path from list_postprocessing, e.g. 'postProcessing/forceCoeffs/0/forceCoeffs.dat', or its `pattern` "
                               "'postProcessing/forceCoeffs/<time>/forceCoeffs.dat' to join the pieces of a restarted run, or just the "
                               "name of the function object ('forceCoeffs', or 'region/name').")],
    columns: Annotated[list[str] | None, Field(description="Columns to return/plot (default: all).")] = None,
    where: Annotated[dict[str, str] | None, Field(description="Only rows with these values in text columns, e.g. {'patch': 'lowerWall'} for yPlus.")] = None,
    max_rows: Annotated[int, Field(description="Rows to include (evenly sampled). 0 returns statistics only.", ge=0)] = 30,
    plot: Annotated[bool, Field(description="Also return a line plot of the selected columns.")] = False,
):
    """Read a postProcessing table (forces, coefficients, probes, sampled lines...) with statistics and optional plot."""
    a = _app()
    d = a.case(case)
    rep: dict = {}
    if "/" not in path or not (path.startswith("postProcessing/") or "<time>" in path or case_file(d, path).is_file()):
        path = postproc.find_function(d, path, _readable)
    if "<time>" in path:
        case_file(d, path)
        table, rep["joined"], outdated = postproc.merge_restarts(d, path, _readable)
        if outdated:
            rep["warning"] = outdated
    else:
        p = case_file(d, path)
        if not p.is_file():
            raise FoamError(f"No such file: {path}")
        table = postproc.load_table(p)
        if (newest := postproc.newest_version(p)) != p:
            rep["warning"] = f"A later run from the same start time wrote {newest.relative_to(d)}; this file holds an earlier run."
        if note := postproc.names_note(p, table):
            rep["warning"] = " ".join(filter(None, (rep.get("warning"), note)))
        if probes := postproc.probe_locations(p):
            rep["probes"] = probes
    names, arr, labels = postproc.select(table, where) if where else table
    try:
        rep = {"file": path, **rep, **postproc.summarize_table(names, arr, columns, max_rows, labels)}
    except KeyError as e:
        raise FoamError(" ".join(filter(None, (f"{e.args[0]}.", rep.get("warning"))))) from None
    if not plot or arr.shape[0] == 0:
        return rep
    cols = columns or [n for i, n in enumerate(names) if i and i not in labels]
    if not columns and len(cols) > 6:
        cols = cols[:6]
        rep["plotted"] = f"only {', '.join(cols)}; choose others with `columns`"
    group = postproc.group_column((names, arr, labels))
    png = plotting.table(names, arr, [c for c in cols if names.index(c) not in labels], f"{a.name(d)}: {path}", labels.get(group))
    return [rep, Image(data=png, format="png")]


@tool(READ_ONLY)
def field_stats(
    case: CaseArg,
    field: Annotated[str, Field(description="Field name, e.g. 'U', 'p', 'k', 'alpha.water'.")],
    time: Annotated[str, Field(description="'latest', 'first' or a time directory name.")] = "latest",
    region: Annotated[str | None, Field(description="Region of a multi-region case (default, or 'main mesh': the mesh outside the regions).")] = None,
) -> dict:
    """Min/max/mean of a field (internal and per patch) at a time, read directly from the field files (ASCII or
    binary; decomposed results are combined without reconstructing them)."""
    a = _app()
    d = a.case(case)
    for part in (field, region or ""):
        if "/" in part or part.startswith("."):
            raise FoamError(f"'{part}' is not a field or region name.")
    region = None if region in _MAIN_MESH else region
    procs = fields.processor_dirs(d)
    serial = fields.time_dirs(d)
    hidden = None
    if procs and not fields.PROCESSOR_N.match(procs[0].name):
        t, there, _ = parallel.pick(d, procs, time)
        if there:
            hidden = f"newer results, for time {t}, are only in {procs[0].name}/ (collated files), which cannot be read here: run reconstructPar"
            if parallel.pick_time(serial, time) is None or (time == "latest" and len(serial) < 2):
                raise FoamError(f"{hidden[0].upper()}{hidden[1:]} first.")
        procs = []
    split = fields.time_dirs(procs[0]) if procs else []
    if not serial and not split:
        raise FoamError("No time directories.")
    t, use_split, note = parallel.pick(d, procs, time, f"{region}/{field}" if region else field)
    if t is None:
        raise FoamError(f"No time '{time}'. Available: {_all_times(serial, split)}")
    where = {}
    if use_split:
        found = [(p, q) for p in procs if (q := fields.field_path(p, t, field, region))]
        paths = [q for _, q in found]
        counts = [
            {None: (mesh.mesh_size(p, region) or {}).get("nCells"), **{b["name"]: b["nFaces"] for b in mesh.read_boundary(p, region) or []}}
            for p, _ in found
        ]
        where = {"source": f"{len(procs)} processor directories (not reconstructed)"}
        base = procs[0] / t
    else:
        base = d / t
        one = fields.field_path(d, t, field, region)
        paths, counts = [one] if one else [], None
    if not paths:
        if region and region not in (known := [r for r in parallel.split_regions(d) if r]) and not (base / region).is_dir():
            raise FoamError(f"There is no region '{region}'. " + (f"Regions: {', '.join(known)}." if known else "This case has none."))
        base = base / region if region else base
        avail = sorted(x.name for x in base.iterdir() if x.is_file()) if base.is_dir() else []
        having = [] if region else [r for r in parallel.split_regions(d) if any(fields.field_path(p, t, field, r) for p in (d, *procs[:1]))]
        raise FoamError(f"Field '{field}' not found at time {t}. Available: {avail}" + (f". Regions that have it: {', '.join(having)}" if having else ""))
    stats = fields.field_stats(paths, counts)  # numbers only, so results may be linked to a disk outside the allowed roots
    return {
        "case": a.name(d),
        "time": t,
        "field": field,
        **where,
        **({"note": "; ".join(x for x in (note, hidden) if x)} if note or hidden else {}),
        "file_format": stats.pop("format"),
        "format": "[min, max, mean]; means are arithmetic over cells/faces, not volume/area-weighted",
        **stats,
    }


def _all_times(serial: list[str], split: list[str]) -> list[str]:
    """What to offer when somebody asks for another one: the times of the case and those in processor*/."""
    return _short_list(sorted({*serial, *split}, key=float))


def _short_list(names: list[str], n: int = 12) -> list[str]:
    return names if len(names) <= n else [*names[: n // 2], "...", *names[-n // 2 :]]


_VIEWS = {"auto", "iso", "+x", "-x", "+y", "-y", "+z", "-z"}
_VIEW_NAMES = {"top": "+z", "bottom": "-z", "side": "-y", "x": "+x", "y": "+y", "z": "+z"}
_RENDERS = re.compile(r"_\d{10}(_[0-9a-f]{4})?\.png$")  # what render() calls its pictures

RenderMode = Literal["auto", "slice", "surface", "patches", "mesh", "contour", "streamlines"]
VectorComponent = Literal["Magnitude", "X", "Y", "Z"]
_MAIN_MESH = ("main mesh", "region0")  # the latter is OpenFOAM's name for it
RegionArg = Annotated[str | None, Field(description="Region of a multi-region case, or 'main mesh' for the mesh outside the regions, e.g. the gas around a liquid film (default: all of them, or only the main mesh if it is in use and has the field).")]
OverlayArg = Annotated[list[str] | None, Field(description="Patches or groups to draw in plain grey as well, e.g. the body behind a slice, streamlines or an iso-surface.")]
LogScaleArg = Annotated[bool, Field(description="Logarithmic colour scale, for fields such as k, epsilon, omega or nut.")]
IsoArg = Annotated[float | list[float] | None, Field(description="mode='contour': the value(s) of contour_field to draw.")]


def _check_picture(opts: dict) -> dict:
    """Check render options before ParaView starts: what it says about a wrong one is hard to make sense of."""
    view = opts["view"]
    if isinstance(view, str):
        opts["view"] = view = _VIEW_NAMES.get(view.lower(), view.lower())
        if view not in _VIEWS:
            raise FoamError(f"view must be one of {', '.join(sorted(_VIEWS))}, 'top', 'bottom', 'side' or a direction [dx, dy, dz], not '{view}'.")
    normal = opts["slice_normal"]
    if isinstance(normal, str) and normal.lower() not in ("x", "y", "z"):
        raise FoamError(f"slice_normal must be 'x', 'y', 'z' or a vector [nx, ny, nz], not '{normal}'.")
    for key in ("view", "slice_normal", "slice_origin", "seed_point1", "seed_point2"):
        value = opts.get(key)
        if isinstance(value, list) and (len(value) != 3 or (key in ("view", "slice_normal") and not any(value))):
            raise FoamError(f"{key} needs three numbers{'' if any(value) else ' that are not all zero'}.")
    if opts["range"] is not None and (len(opts["range"]) != 2 or opts["range"][0] == opts["range"][1]):
        raise FoamError("range needs two different numbers: [min, max].")
    if opts["zoom"] is not None and opts["zoom"] <= 0:
        raise FoamError("zoom must be positive.")
    return opts


def _no_mesh(d: Path) -> str:
    """What to do in a case without a mesh."""
    if (d / gpu.MARKER).is_file():
        return "no OpenFOAM mesh, as it was made by gpu_simulate: animate shows its results"
    return f"no mesh yet: run the mesh generator, e.g. blockMesh{' (see Allrun)' if (d / 'Allrun').is_file() else ''}"


def _mesh_file(root: Path) -> Path | None:
    """The points of a mesh in a case or processor directory: the main one, one of a region or one of a time."""
    places = ("constant/polyMesh", "constant/*/polyMesh", "[0-9]*/polyMesh")
    return next((p for g in places for p in root.glob(f"{g}/points*") if p.name in ("points", "points.gz")), None)


def _picture_source(d: Path, time: str | None, decomposed: bool = False, name: str | None = None) -> dict:
    """What ParaView has to open to show a case at a time (None: `decomposed` says where the results are)."""
    procs = fields.processor_dirs(d)
    readable = bool(procs) and fields.PROCESSOR_N.match(procs[0].name) is not None  # ParaView cannot read collated files
    out: dict = {}
    if time is not None:
        serial, split = fields.time_dirs(d), fields.time_dirs(procs[0]) if procs else []
        if not serial and not split and parallel.pick_time(["0"], time):
            time = "latest"  # only a mesh, which ParaView shows as time 0
        t, decomposed, note = parallel.pick(d, procs, time, name)
        if note:
            out["note"] = note
        if t and time == "latest" and t != fields.time_dirs(procs[0] if decomposed else d)[-1]:
            time = t  # later ones are from an earlier run
        if t is None and time not in ("latest", "first"):
            if not serial and not split:
                raise FoamError(f"Nothing has been saved yet, so there is no time {time}. Leave out `time` to draw the mesh.")
            raise FoamError(f"{_app().name(d)} has no results at time {time}. Available: {_all_times(serial, split)}")
        if t is None:
            decomposed = parallel.newer_mesh(d, procs)  # only a mesh so far
        if decomposed and not readable:
            if parallel.pick_time(serial, time) is None:
                raise FoamError(f"Time {t} is only in {procs[0].name}/, which ParaView cannot read. Run reconstructPar first.")
            decomposed = False
            out["warning"] = f"newer results, up to time {t}, are only in {procs[0].name}/: run reconstructPar to see them"
        elif not decomposed and procs and parallel.newer_mesh(d, procs) and not parallel.outdated(d, procs):
            if _mesh_file(d) is None:
                raise FoamError(f"The mesh is only in processor*/, which has no time {t}. Times there: {_short_list(split)}")
            out["warning"] = f"a newer mesh is only in processor*/, which has no time {t}: this is the older mesh of the case"
    root = procs[0] if decomposed else d
    if _mesh_file(root) is None:
        raise FoamError(f"{_app().name(d)} has {_no_mesh(d)}.")
    at = parallel.pick_time(fields.time_dirs(root), time) if time is not None else None
    if at and name and (count := parallel.of_other_mesh(root, at, name)):
        raise FoamError(
            f"{name} at time {at} of {_app().name(d)} cannot be shown: it has values for {count[0]} cells, but the mesh{count[2]} has {count[1]}. "
            + ("The results are not from that mesh." if count[2] else "It was made again after them.")
        )
    regions = [None, *parallel.regions(root, {})]
    empty = {b["name"] for r in regions for b in mesh.read_boundary(root, r) or [] if b.get("type") == "empty"}
    wedge = {b["name"] for r in regions for b in mesh.read_boundary(root, r) or [] if b.get("type") == "wedge"}
    foam_file = d / f"{d.name}.foam"  # ParaView opens a case through an (empty) .foam file
    if not foam_file.exists():
        foam_file.touch()
    if decomposed:
        out["source"] = f"{len(procs)} processor directories (not reconstructed)"
    if time is not None:
        # To tell a field that ParaView cannot read from one that does not exist.
        at = parallel.pick_time(fields.time_dirs(root), time)
        out_files = sorted({p.relative_to(root / at).as_posix().removesuffix(".gz") for r in regions for p in (root / at / (r or "")).glob("*") if p.is_file()}) if at else []
    else:
        out_files = []
    return {"files": out_files, "at": time, "foam_file": str(foam_file), "case_name": _app().name(d), "decomposed": decomposed, "empty_patches": sorted(empty), "wedge_patches": sorted(wedge), "_notes": out}


def _field_place(d: Path, time: str, field: str | None, region: str | None) -> str | None:
    """The path of a field in a time directory, for parallel.pick: in this region, or else in the main mesh or a region that has it."""
    if not field or region in _MAIN_MESH:
        return field
    if region:
        return f"{region}/{field}"
    names = [field, *(f"{r}/{field}" for r in parallel.split_regions(d))]
    sides = [(root, parallel.pick_time(fields.time_dirs(root), time)) for root in (d, *fields.processor_dirs(d)[:1])]
    found = [n for n in names for root, t in sides if t and fields.field_path(root, t, n)]
    if any(fields.field_path(root, place, "cellToRegion") for root, t in sides for place in ("constant", t) if place):
        found = [n for n in found if n != field] or found  # the regions were split from the main mesh, which is then not drawn
    return field if field in found else max(found, key=found.count, default=field)  # rather one that both sides have


@tool(WRITES)  # the picture, under images/
def render(
    case: CaseArg,
    field: Annotated[str | None, Field(description="Field to colour by (e.g. 'U', 'p'). Omit with mode='mesh'.")] = None,
    mode: Annotated[
        RenderMode,
        Field(description="auto: whole domain for 2-D cases, mid-plane slice for 3-D. patches: colour boundary patches "
              "(e.g. pressure on a body). mesh: the grid (with slice_normal, a cut through it). contour: iso-surface (2-D: iso-lines) "
              "of contour_field at iso_value. streamlines: of vector `field` (of U when `field` is a scalar to colour by)."),
    ] = "auto",
    time: Annotated[str, Field(description="'latest', 'first' or a time value.")] = "latest",
    component: Annotated[VectorComponent | None, Field(description="Vector component (default Magnitude).")] = None,
    region: RegionArg = None,
    slice_normal: Annotated[list[float] | str | None, Field(description="Slice normal, e.g. 'y' or [0,1,0].")] = None,
    slice_origin: Annotated[list[float] | None, Field(description="Slice origin (default: domain centre).")] = None,
    patches: Annotated[list[str] | None, Field(description="Patch/group names for mode='patches' or 'mesh'.")] = None,
    overlay_patches: OverlayArg = None,
    view: Annotated[str | list[float], Field(description="Camera: 'auto', 'iso', '+x', '-x', '+y', '-y', '+z', '-z' (camera on that side, looking back), 'top', 'side', or a direction [dx, dy, dz] from the target to the camera, e.g. [-1, -1, 0.8] to look at the upstream side.")] = "auto",
    focus: Annotated[str | None, Field(description="Patch or group to frame (e.g. 'motorBikeGroup', 'wall'); slices pass through it by default.")] = None,
    zoom: Annotated[float | None, Field(description="Zoom factor >1 to magnify (centre of domain).")] = None,
    range: Annotated[list[float] | None, Field(description="[min, max] colour range.")] = None,
    log_scale: LogScaleArg = False,
    colormap: Annotated[str, Field(description="coolwarm, viridis, jet, turbo, inferno, plasma, magma, rainbow, blue-red, grayscale, or the name of any ParaView preset.")] = "coolwarm",
    edges: Annotated[bool, Field(description="Draw mesh edges.")] = False,
    iso_value: IsoArg = None,
    contour_field: Annotated[str | None, Field(description="mode='contour': the scalar field to contour (default: `field`).")] = None,
    seed_point1: Annotated[list[float] | None, Field(description="mode='streamlines': they start on the line between these two points.")] = None,
    seed_point2: list[float] | None = None,
    compare_case: Annotated[str | None, Field(description="Draw this case too, below the first and with the same colour range, in one picture.")] = None,
    compare_time: Annotated[str | None, Field(description="Draw this time too (of compare_case, if given), with the same colour range, in one picture.")] = None,
    width: Annotated[int, Field(ge=100, le=8000)] = 1400,
    height: Annotated[int, Field(ge=100, le=8000)] = 800,
    background: Literal["light", "dark"] = "light",
):
    """Render a picture of the flow or mesh with ParaView (headless) and return it as an image plus metadata."""
    a = _app()
    d = a.case(case)
    opts = _check_picture({
        "field": field, "mode": mode, "component": component, "region": region, "slice_normal": slice_normal, "slice_origin": slice_origin,
        "patches": patches, "overlay_patches": overlay_patches, "view": view, "focus": focus, "zoom": zoom, "range": range,
        "log_scale": log_scale, "colormap": colormap, "edges": edges, "iso_value": iso_value, "contour_field": contour_field,
        "seed_point1": seed_point1, "seed_point2": seed_point2, "width": width, "height": height, "background": background,
    })
    images = case_file(d, "images")
    # Tools run in parallel: two pictures of the same field may be made in the same second.
    stem = f"{field or 'mesh'}_{mode}_{time}".replace("/", "_").replace(" ", "")
    out = images / f"{stem}_{int(_time.time())}_{secrets.token_hex(2)}.png"
    if compare_case or compare_time:
        shots = [(d, time), (a.case(compare_case) if compare_case else d, compare_time or time)]
    else:
        shots = [(d, time)]
    wanted = opts["field"] or opts["contour_field"]
    sources = [_picture_source(c, t, name=_field_place(c, t, wanted, region)) for c, t in shots]
    images.mkdir(exist_ok=True)
    if len(shots) == 1:
        meta = a.paraview.render({**sources[0], **opts, "time": sources[0]["at"], "out": str(out)}) | sources[0]["_notes"]
        (meta.get("color") or {}).pop("exact", None)
    else:
        meta = _side_by_side(shots, sources, opts, out)
    # Keep only the 20 newest renders per case; other pictures in images/ are not ours to delete.
    ours = [p for p in images.glob("*.png") if _RENDERS.search(p.name)]
    for old in sorted(ours, key=lambda p: p.stat().st_mtime, reverse=True)[20:]:
        old.unlink(missing_ok=True)
    meta["image"] = str(out)
    return [meta, Image(path=out)]


def _side_by_side(shots: list[tuple[Path, str]], sources: list[dict], opts: dict, out: Path) -> dict:
    """Render each case and time with one colour range and put the pictures below each other."""
    a = _app()
    parts = [out.with_name(f".{out.stem}_{i}.png") for i in builtins.range(len(shots))]

    def draw(i: int, colours: list[float] | None) -> dict:
        return a.paraview.render({**sources[i], **opts, "time": sources[i]["at"], "out": str(parts[i]), "range": colours})

    a.paraview.resolve()
    try:
        with ThreadPoolExecutor(len(shots)) as pool:
            metas = list(pool.map(lambda i: draw(i, opts["range"]), builtins.range(len(shots))))
            found = [m["color"]["exact"] for m in metas if m.get("color")]
            if opts["range"] is None and found:
                shared = [min(r[0] for r in found), max(r[1] for r in found)]
                if any(r != shared for r in found) and shared[0] < shared[1]:
                    metas = list(pool.map(lambda i: draw(i, shared), builtins.range(len(shots))))
        gpu.stack(parts, out)
    finally:
        for p in parts:
            p.unlink(missing_ok=True)
    for m in metas:
        (m.get("color") or {}).pop("exact", None)
    same = {k: v for k, v in metas[0].items() if k != "image" and all(m.get(k) == v for m in metas[1:])}
    each = [
        {"case": a.name(c), **{k: v for k, v in m.items() if k not in same and k not in ("image", "patches", "fields")}, **s["_notes"]}
        for (c, _), m, s in zip(shots, metas, sources, strict=True)
    ]
    return {**same, "pictures": each}


# ============================================================================ GPU engine & animation

_DIRECTIONS = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}


@tool(DESTRUCTIVE)  # overwrite=true replaces a case
def gpu_simulate(
    name: Annotated[str, Field(description="New GPU case name (directory) in the workspace.")],
    geometry: Annotated[str, Field(description="STL/OBJ of the body: a path inside the workspace or allowed roots, e.g. 'mycase/constant/geometry/car.stl'.")],
    speed: Annotated[float, Field(description="Free-stream speed in m/s.", gt=0)] = 10.0,
    direction: Annotated[str | list[float], Field(description="Wind direction in the geometry's coordinates: '+x', '-y', ... or a vector [dx, dy, dz].")] = "+x",
    fluid: Annotated[str, Field(description="'air', 'water', 'mars' (CO2 atmosphere), or 'custom' with rho and nu.")] = "air",
    rho: Annotated[float | None, Field(description="Density in kg/m3: overrides that of the named fluid; needed for 'custom'.")] = None,
    nu: Annotated[float | None, Field(description="Kinematic viscosity in m2/s: overrides that of the named fluid; needed for 'custom'.")] = None,
    scale: Annotated[float, Field(description="Factor from the geometry's units to metres, e.g. 0.001 for a file in millimetres (geometry_info shows its size).", gt=0)] = 1.0,
    ground: Annotated[bool, Field(description="Put the body on a no-slip ground plane (its lowest point at the floor; +z is up).")] = False,
    view: Annotated[Literal["top", "side"], Field(description="Rendering view: 'top' looks down on the flow, 'side' looks across it.")] = "top",
    resolution: Annotated[int | None, Field(description="Cells across the body's largest dimension. Default: as fine as free GPU memory allows.")] = None,
    flow_throughs: Annotated[float, Field(description="Simulated time in tunnel flow-through times (1.5 gives a developed wake).", gt=0)] = 1.5,
    frames: Annotated[int, Field(description="Number of frames rendered for the videos.", ge=2, le=2000)] = 120,
    fps: Annotated[int, Field(ge=1, le=120)] = 24,
    mode: Annotated[Literal["accurate", "fast"], Field(description="accurate: D3Q27 + KBC (robust). fast: D3Q19 + Smagorinsky LES (about 2x faster).")] = "accurate",
    max_cell_reynolds: Annotated[float, Field(description="Stability cap on u/nu in lattice units. Lower it (e.g. 60) if a run diverges; this lowers the simulated Reynolds number.", gt=0, le=200)] = 100,
    overwrite: bool = False,
    wait_seconds: Annotated[float | None, Field(description="How long to wait before returning (default ~45 s). The run continues as a background job.")] = None,
) -> dict:
    """Transient GPU wind tunnel (XLB lattice Boltzmann) around a body, rendered to frames and MP4 videos.

    Made for fast, unsteady flow visualisation: vortex shedding, wakes, gusts. Forces are indicative only
    (no-slip tunnel walls, simulated Reynolds number capped for stability); use the OpenFOAM tools for
    engineering numbers. forces.csv is in the tunnel's axes: x along the wind, z up. Poll with job_status(job_id); videos and frames land in the case directory and
    animate() makes GIFs or re-encodes. Needs an NVIDIA GPU and the environment made by `openfoam-mcp gpu-setup`.
    """
    a = _app()
    python = a.gpu.python()
    d = a.case(name, must_exist=False)
    src = _resolve_source(geometry)
    if src.suffix.lower() not in (".stl", ".obj") or not src.is_file():
        raise FoamError(f"geometry must be an STL or OBJ file, not {src.name}.")
    props = flowcalc.fluid(fluid, rho, nu)
    vec = _DIRECTIONS.get(direction) if isinstance(direction, str) else list(direction)
    if vec is None or len(vec) != 3:
        raise FoamError("direction must be '+x', '-x', '+y', '-y', '+z', '-z' or [dx, dy, dz].")
    if not any(vec):
        raise FoamError("direction must not be a zero vector.")
    if ground and not any(vec[:2]):
        raise FoamError("ground=true needs a horizontal wind: the ground is the plane below the body, and z points up.")
    size = surface.extent(src, scale)
    shape = src.read_bytes()  # before anything is deleted: the geometry may live in the case being replaced
    if d.exists():
        _remove_for_overwrite(d, name, overwrite)
    d.mkdir(parents=True)
    geo = d / f"geometry{src.suffix.lower()}"
    geo.write_bytes(shape)
    params = {
        "case_dir": str(d), "geometry": str(geo), "speed": speed, "direction": vec, "scale": scale, "ground": ground,
        "view": view, "resolution": resolution, "flow_throughs": flow_throughs, "frames": frames,
        "fps": fps, "mode": mode, "max_cell_reynolds": max_cell_reynolds, "fluid": fluid, **props,
    }
    (d / gpu.MARKER).write_text(json.dumps(params, indent=1))
    runner = FoamEnv(dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false"), "gpu engine")
    job = a.jobs.start(d, a.name(d), "gpu_lbm", [python, str(gpu.WORKER), str(d / gpu.MARKER)], d / "log.gpu", runner)
    job = _wait(job, a.settings.wait_seconds if wait_seconds is None else wait_seconds)
    rep = _job_report(job)
    rep["setup"] = {"fluid": fluid, **props, "speed": speed, "body_size_m": size}
    if not 1e-3 <= max(size) <= 50:
        rep["warning"] = f"The body is {max(size):g} m long. If the geometry is not in metres, set scale (0.001 for millimetres)."
    if (d / "meta.json").is_file():
        meta = json.loads((d / "meta.json").read_text())
        rep["setup"] |= {k: meta.get(k) for k in ("grid", "cells", "dx_m", "steps", "physical_time_s",
                                                  "reynolds_physical", "reynolds_simulated", "blockage_ratio", "note")}
    return rep


@tool(WRITES)
def animate(
    case: CaseArg,
    kind: Annotated[str | None, Field(description="GPU cases: 'vortex' (glowing vorticity, default) or 'slice' (velocity). OpenFOAM cases: the field to render, e.g. 'U' (default) or 'p'.")] = None,
    format: Annotated[Literal["mp4", "gif"], Field(description="mp4 for sharing, gif for chats that do not play video.")] = "mp4",
    fps: Annotated[int, Field(ge=1, le=120)] = 24,
    every: Annotated[int, Field(description="Use every n-th frame (or time directory).", ge=1)] = 1,
    max_frames: Annotated[int, Field(description="OpenFOAM cases: render at most this many time steps, spread evenly over the run.", ge=2, le=1000)] = 60,
    mode: Annotated[RenderMode, Field(description="OpenFOAM cases: render mode, as in render(). contour needs iso_value.")] = "auto",
    region: RegionArg = None,
    slice_normal: Annotated[list[float] | str | None, Field(description="OpenFOAM cases: slice normal, e.g. 'y'.")] = None,
    slice_origin: Annotated[list[float] | None, Field(description="OpenFOAM cases: slice origin.")] = None,
    patches: Annotated[list[str] | None, Field(description="OpenFOAM cases: patches or groups for mode='patches'.")] = None,
    overlay_patches: OverlayArg = None,
    focus: Annotated[str | None, Field(description="OpenFOAM cases: patch or group to frame.")] = None,
    view: Annotated[str | list[float], Field(description="OpenFOAM cases: camera, as in render().")] = "auto",
    zoom: float | None = None,
    component: Annotated[VectorComponent | None, Field(description="OpenFOAM cases: vector component.")] = None,
    range: Annotated[list[float] | None, Field(description="OpenFOAM cases: [min, max] colour range (default: from the whole run).")] = None,
    log_scale: LogScaleArg = False,
    colormap: str = "coolwarm",
    iso_value: IsoArg = None,
    contour_field: str | None = None,
):
    """Turn a run into a video: GPU-case frames, or one render per saved time step of a transient OpenFOAM case.

    Returns the video path plus a 2x2 contact sheet of frames so you can see the motion without playing it.
    """
    a = _app()
    d = a.case(case)
    rep: dict = {"case": a.name(d)}
    if (d / gpu.MARKER).is_file():
        kind = kind or "vortex"
        if kind not in ("vortex", "slice"):
            raise FoamError("GPU cases have kind 'vortex' or 'slice'.")
        frames = sorted((d / "frames").glob(f"{kind}_*.png"))[::every]
        if not frames:
            raise FoamError(f"No '{kind}' frames yet; check job_status.")
    else:
        kind = kind or "U"
        if not re.fullmatch(r"\w[\w.:()-]*", kind):
            raise FoamError(f"'{kind}' is not a field name.")
        times, decomposed, left_out = _saved_times(d)
        root = fields.processor_dirs(d)[0] if decomposed else d
        if times and (float(times[0]) == 0 or not any((root / times[0] / "uniform").glob("time*"))):
            times = times[1:]  # what the run started from, which no solver has written; the time may be a crank angle below 0
        times = times[::every]
        if len(times) < 2:
            raise FoamError("Need at least two saved time steps (lower writeInterval in controlDict for a transient run).")
        notes = [left_out] if left_out else []
        if len(times) > max_frames:
            notes.append(f"{max_frames} of {len(times)} saved time steps, evenly spaced; raise max_frames for more")
            times = [times[round(i * (len(times) - 1) / (max_frames - 1))] for i in builtins.range(max_frames)]
        if notes:
            rep["note"] = "; ".join(notes)
        opts = _check_picture({
            "field": None if mode == "mesh" else kind, "mode": mode, "region": region, "slice_normal": slice_normal, "slice_origin": slice_origin,
            "patches": patches, "overlay_patches": overlay_patches, "focus": focus, "view": view, "zoom": zoom, "component": component,
            "range": range, "log_scale": log_scale, "colormap": colormap, "iso_value": iso_value, "contour_field": contour_field,
            "width": 1400, "height": 800,
        })
        source = _picture_source(d, None, decomposed)
        out_dir = case_file(d, "animation") / kind
        out_dir.parent.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".{kind}-", dir=out_dir.parent))  # the frames of the last video stay until these are ready
        try:
            meta = a.paraview.render(
                {**source, **opts, "sequence": {"times": [float(t) for t in times], "dir": str(work)}}, timeout=300 + 20 * len(times)
            )
            shutil.rmtree(out_dir, ignore_errors=True)
            work.chmod(0o755)
            work.rename(out_dir)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        frames = sorted(out_dir.glob("frame_*.png"))
        rep["times"] = [times[0], times[-1]]
        if meta.get("color"):
            rep["color"] = {k: meta["color"][k] for k in ("component", "range")}
    target = d / f"{kind}.{format}"
    gpu.encode(frames, target, fps)
    rep |= {"video": str(target), "frames": len(frames), "fps": fps, "duration_s": round(len(frames) / fps, 2), "bytes": target.stat().st_size}
    return [rep, Image(data=gpu.contact_sheet(frames), format="png")]


def _saved_times(d: Path) -> tuple[list[str], bool, str | None]:
    """Time directories with results, whether they are the decomposed ones (when those hold more), and what is left out."""
    procs = fields.processor_dirs(d)
    now = parallel.saved(d, procs)
    serial, split = now.serial, now.split
    use_split = bool(procs) and fields.PROCESSOR_N.match(procs[0].name) is not None and parallel.holds_most(d, procs)
    used, other = (split, serial) if use_split else (serial, split)
    missing = [t for t in other if t not in used]
    where, fix = ("the case directory", "") if use_split else ("processor*/", " (run reconstructPar to include them)")
    if missing and not use_split and parallel.outdated(d, procs):
        note = f"times {_short_list(missing, 6)} in processor*/ belong to an earlier run and are left out"
    else:
        note = f"times {_short_list(missing, 6)} are only in {where}{fix}" if missing else None
    return used, use_split, "; ".join(x for x in (note, now.note) if x) or None
