"""Incremental parser for OpenFOAM solver logs, plus a convergence assessment."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .foam import FATAL_END

# The time may carry a unit: "0.01s", or crank angle degrees "-155CAD" in engine cases.
_TIME = re.compile(r"^Time = ([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z]\w*)?$")
# Multi-region solvers put the region in front ("fluid DILUPBiCGStab:  Solving for Ux, ...") or announce it before.
_RESID = re.compile(
    r"^(?:([\w.-]+)\s+)?(?:\w+:\s+)?Solving for ([\w.:]+), Initial residual = ([^,]+), Final residual = ([^,]+), No Iterations \(?(\d+)"
)
_REGION = re.compile(r"^Solving for (?:fluid|solid) region (\S+)")
_COURANT = re.compile(r"^(?:Region: )?(?:([\w.-]+)\s+)?Courant Number mean: (\S+) max: (\S+)")
# The forms of openfoam.com's rhoCentralFoam: "Mean and max Courant Numbers = 0.14 0.19", "Courant Numbers: min = 0, average = 0.14, max = 0.19".
_COURANTS = re.compile(r"^(?:Mean and max Courant Numbers = |Courant Numbers:\s+min = \S+\s+average = )([^\s,]+),?\s+(?:max = )?(\S+)")
_CONT = re.compile(r"^(?:[\w.-]+\s+)?time step continuity errors(?: \([\w.-]+\))?\s*: sum local = ([^,]+), global = ([^,]+), cumulative = (\S+)")
_BOUNDING = re.compile(r"^(?:[\w.-]+\s+)?bounding ([\w.:]+), min: (\S+)")
_PHASE = re.compile(r"^(?:[\w.-]+\s+)?Phase-1 volume fraction = (\S+)\s+Min\(([^)]*)\) = (\S+)\s+Max\([^)]*\) = (\S+)")
_EXEC = re.compile(r"^ExecutionTime = (\S+) s\s+ClockTime = (\S+) s")
_DELTAT = re.compile(r"^deltaT = (\S+)")
_CONVERGED = re.compile(r"^(\w+) solution converged in (\S+) iterations")
_FATAL_START = re.compile(r"--> FOAM FATAL (?:IO )?ERROR")
_FATAL_END = re.compile(FATAL_END)
_RANK = re.compile(r"^\[\d+\] ?")  # parallel runs prefix error output with the rank
_WARNING = re.compile(r"--> FOAM Warning")
# Lines that end a warning even without the blank line that usually follows it.
_AFTER_WARNING = re.compile(r"--> FOAM|^\s*(?:Time = |ExecutionTime|deltaT = |End$)|Solving for |Courant Number|continuity errors")
# The lookahead skips openfoam.com's log header line "trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE)."
_FPE = re.compile(r"Floating point exception(?! trapping)|sigFpe::sigHandler|Segmentation fault|sigSegv::sigHandler")


def _float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return math.nan


@dataclass
class LogData:
    times: list[float] = field(default_factory=list)
    # field -> list of (time_index, initial_residual, final_residual, iterations); first solve per step only.
    residuals: dict[str, list[tuple[int, float, float, int]]] = field(default_factory=dict)
    courant: list[tuple[int, float, float]] = field(default_factory=list)
    continuity: list[tuple[int, float, float, float]] = field(default_factory=list)
    exec_time: list[tuple[int, float, float]] = field(default_factory=list)
    delta_t: list[tuple[int, float]] = field(default_factory=list)
    converged: str | None = None
    ended: bool = False
    fatal: str | None = None
    crash: str | None = None
    # field -> (time_index, initial, final, number of solves) of the last solve in the latest step.
    last_solve: dict[str, tuple[int, float, float, int]] = field(default_factory=dict)
    bounding: dict[str, list[tuple[int, float]]] = field(default_factory=dict)  # field -> (time_index, minimum)
    phase: dict[str, list[tuple[int, float, float, float]]] = field(default_factory=dict)  # (time_index, volume fraction, min, max)
    time_unit: str | None = None
    warnings: int = 0
    warning_samples: list[str] = field(default_factory=list)
    header: dict[str, str] = field(default_factory=dict)
    # parser state
    _seen_this_step: set[str] = field(default_factory=set)
    _fatal_lines: list[str] | None = None
    _fatal_open: bool = False  # `fatal` holds the part of the current message read so far
    _warn_lines: list[str] | None = None
    _region: str | None = None
    # Courant number and time step printed since the last solve: whether they belong to this step or to the next one
    # depends on the solver (icoFoam prints them after "Time =", foamRun and pimpleFoam before it).
    _pending_courant: tuple[float, float] | None = None
    _pending_delta_t: float | None = None

    def _settle(self) -> None:
        idx = len(self.times) - 1
        if self._pending_courant:
            self.courant.append((idx, *self._pending_courant))
            self._pending_courant = None
        if self._pending_delta_t is not None:
            self.delta_t.append((idx, self._pending_delta_t))
            self._pending_delta_t = None

    def feed(self, line: str) -> None:
        line = line.rstrip("\n")
        s = line.strip()
        if self._fatal_lines is not None:
            if _FATAL_END.match(s) or len(self._fatal_lines) > 40:
                self.finish()
                self._fatal_lines, self._fatal_open = None, False
            else:
                self._fatal_lines.append(_RANK.sub("", line).rstrip())
            return
        if self._warn_lines is not None:
            follows = _AFTER_WARNING.search(line)
            if s and not follows and len(self._warn_lines) < 8:
                self._warn_lines.append(line)
                return
            msg = _warning_text(self._warn_lines)[:400]
            if msg not in self.warning_samples and len(self.warning_samples) < 5:
                self.warning_samples.append(msg)
            self._warn_lines = None
            if not follows:
                return
        if m := _TIME.match(s):
            self.times.append(_float(m.group(1)))
            self.time_unit = m.group(2) or self.time_unit
            self._seen_this_step = set()
            self._region = None
            self._settle()
            return
        idx = len(self.times) - 1
        if m := _RESID.match(s):
            self._settle()
            region = m.group(1) or self._region
            fld = f"{region}/{m.group(2)}" if region else m.group(2)
            init, final = _float(m.group(3)), _float(m.group(4))
            previous = self.last_solve.get(fld)
            self.last_solve[fld] = (idx, init, final, previous[3] + 1 if previous and previous[0] == idx else 1)
            if fld not in self._seen_this_step:
                self._seen_this_step.add(fld)
                self.residuals.setdefault(fld, []).append((idx, init, final, int(m.group(5))))
            return
        if m := _REGION.match(s):
            self._region = m.group(1)
            return
        if m := _COURANT.match(s) or _COURANTS.match(s):
            *region, mean, mx = m.groups()
            mean, mx = _float(mean), _float(mx)
            if self._pending_courant is None or not any(region):
                self._pending_courant = (mean, mx)
            elif region != ["Interface"]:  # another region: the largest one limits the time step
                self._pending_courant = max(self._pending_courant, (mean, mx), key=lambda c: c[1])
            return
        if m := _CONT.match(s):
            self.continuity.append((idx, _float(m.group(1)), _float(m.group(2)), _float(m.group(3))))
            return
        if m := _EXEC.match(s):
            self._settle()
            self.exec_time.append((idx, _float(m.group(1)), _float(m.group(2))))
            return
        if m := _DELTAT.match(s):
            self._pending_delta_t = _float(m.group(1))
            return
        if m := _BOUNDING.match(s):
            self.bounding.setdefault(m.group(1), []).append((idx, _float(m.group(2))))
            return
        if m := _PHASE.match(s):
            row = (idx, _float(m.group(1)), _float(m.group(3)), _float(m.group(4)))
            rows = self.phase.setdefault(m.group(2), [])
            if rows and rows[-1][0] == idx:
                rows[-1] = row  # printed once per corrector; the last one counts
            else:
                rows.append(row)
            return
        if m := _CONVERGED.match(s):
            self.converged = s
            return
        if s == "End":
            self.ended = True
            return
        if _FATAL_START.search(s):
            self._fatal_lines = [_RANK.sub("", s)]
            return
        if _WARNING.search(s):
            self.warnings += 1
            self._warn_lines = [s]
            return
        if _FPE.search(s) and not self.crash:
            self.crash = s
            return
        if not self.times and ":" in s and len(self.header) < 20:
            k, _, v = s.partition(":")
            k = k.strip()
            if k in ("Exec", "Case", "nProcs", "Build", "Date", "Time", "Host", "PID"):
                self.header[k] = v.strip()

    def finish(self) -> None:
        """Publish an error message that is still being written; the first one wins when every rank prints it."""
        if self._fatal_lines is not None and (self.fatal is None or self._fatal_open):
            self.fatal, self._fatal_open = "\n".join(self._fatal_lines).strip(), True


class LogCache:
    """Keeps parsed state per log file and only reads newly appended bytes on each call."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[bytes, int, LogData]] = {}
        self._lock = threading.Lock()

    def get(self, path: Path) -> LogData:
        with self._lock:
            return self._get(path)

    def _get(self, path: Path) -> LogData:
        key = str(path)
        head, offset, data = self._entries.get(key, (b"", 0, LogData()))
        with open(path, "rb") as f:
            # Same file, only longer? The start of the log (date, time, PID) identifies the run; the inode does
            # not, because file systems hand a deleted log's inode to the next one.
            if path.stat().st_size < offset or f.read(len(head)) != head:
                head, offset, data = b"", 0, LogData()
            f.seek(offset)
            chunk = f.read()
        # Only consume complete lines; keep a partial trailing line for next time.
        cut = chunk.rfind(b"\n") + 1
        for line in chunk[:cut].decode(errors="replace").splitlines():
            data.feed(line)
        if len(head) == offset < 4096:
            head = (head + chunk[:cut])[:4096]
        self._entries[key] = (head, offset + cut, data)
        data.finish()
        return data


def _warning_text(lines: list[str]) -> str:
    """A warning without the C++ function and source file it starts with: openfoam.com's signatures can be longer than all the rest."""
    lines = [_RANK.sub("", x).strip() for x in lines]
    said = " ".join(x for x in lines if not x.startswith(("From ", "in file ")))
    return said if re.sub(r"--> FOAM Warning\s*:?", "", said).strip() else " ".join(lines)


def _trend(values: list[float]) -> float | None:
    """Change in log10(residual) between the first and last quarter of the window (negative = falling)."""
    vals = [v for v in values if v > 0 and math.isfinite(v)]
    if len(vals) < 8:
        return None
    q = max(2, len(vals) // 4)
    a = sum(math.log10(v) for v in vals[:q]) / q
    b = sum(math.log10(v) for v in vals[-q:]) / q
    return round(b - a, 2)


def _grew(values: list[float], back: int, factor: float) -> bool:
    """Whether the latest value is `factor` times what was usual `back` steps ago."""
    old = sorted(v for v in values[-back - 10 : -back] if math.isfinite(v))
    return bool(old) and values[-1] > factor * max(old[len(old) // 2], 1e-300)


def summarize(data: LogData, end_time: float | None = None, window: int = 200, max_co: float | None = None) -> dict:
    """Condense parsed log data into a compact, decision-friendly report.

    `max_co` is the Courant number up to which the solver itself raises the time step (adjustTimeStep), if it does."""
    out: dict = {"steps": len(data.times)}
    if data.header.get("Exec"):
        out["exec"] = data.header["Exec"]
    if data.times:
        out["time"] = data.times[-1]
        if data.time_unit not in (None, "s"):
            out["time_unit"] = data.time_unit
        if end_time and end_time > 0:
            start = data.times[0]
            span = end_time - start if end_time > start else end_time
            done = data.times[-1] >= end_time * (1 - 1e-9)
            out["progress_pct"] = 100.0 if done else round(100 * (data.times[-1] - start) / span, 1)
    fields = {}
    alarms = []  # worth a look
    critical = []  # enough to call the run diverging
    for fld, rows in data.residuals.items():
        init = [r[1] for r in rows]
        latest = init[-1]
        recent = init[-window:]
        info = {
            "initial": latest,
            "final": rows[-1][2],
            "iters": rows[-1][3],
            "min_initial": min((v for v in init if math.isfinite(v)), default=None),
            "log10_trend": _trend(recent),
        }
        if (last := data.last_solve.get(fld)) and last[3] > 1:
            info["last_corrector"] = {"initial": last[1], "final": last[2], "solves_per_step": last[3]}
        fields[fld] = info
        if not math.isfinite(latest):
            critical.append(f"{fld} residual is {latest}")
        elif min(recent[: max(2, len(recent) // 4)]) < 1e-12:
            pass  # nothing to solve for yet at that time, e.g. a species that had not formed
        elif info["log10_trend"] is not None and info["log10_trend"] > 1.0 and latest > 1e-3:
            # The residuals of a transient run follow the flow and may well rise; those of a steady one should not.
            serious = latest > 0.1 and len(recent) >= 30 and not data.courant
            (critical if serious else alarms).append(f"{fld} residual rose {info['log10_trend']} decades over the last {len(recent)} steps")
    if fields:
        out["residuals"] = fields
    if data.courant:
        _, mean, mx = data.courant[-1]
        out["courant"] = {"mean": mean, "max": mx, "max_seen": max(c[2] for c in data.courant)}
        history = [c[2] for c in data.courant]
        # An adjustable time step makes for maxCo as fast as it may, and overshoots it a little.
        intended = 1.5 * (max_co or 0)
        if not math.isfinite(mx) or (mx > max(5, intended) and _grew(history, 10, 10)):
            critical.append(f"Courant number max is {mx} and rising fast")
        elif mx > max(50, intended):
            alarms.append(f"Courant number max is {mx}")
    if data.continuity:
        _, local, glob, cum = data.continuity[-1]
        out["continuity"] = {"sum_local": local, "global": glob, "cumulative": cum}
        history = [c[1] for c in data.continuity]
        if not math.isfinite(local) or local > 1e6 or (local > 1 and _grew(history, 20, 10)):
            critical.append(f"continuity error sum_local={local} is growing")
        elif local > 1 and len(data.times) > 20:
            alarms.append(f"continuity error sum_local={local} is large")
    if data.delta_t:
        out["deltaT"] = data.delta_t[-1][1]
        if out["deltaT"] < 1e-3 * max(d for _, d in data.delta_t[-window:]):
            alarms.append(f"the time step collapsed to {out['deltaT']:g}, usually a sign of a velocity spike in a bad cell")
    if data.phase:
        out["phase_fraction"] = {}
        for name, rows in data.phase.items():
            _, now, low, high = rows[-1]
            drift = 100 * (now - rows[0][1]) / rows[0][1] if rows[0][1] else None
            out["phase_fraction"][name] = {"volume_fraction": now, "change_pct": round(drift, 3) if drift is not None else None, "min": low, "max": high}
            if low < -0.01 or high > 1.01:
                alarms.append(f"{name} is unbounded: min {low:g}, max {high:g}")
    if data.bounding and data.times:
        since = len(data.times) - 1 - 50
        recent_bounding = {f: rows for f, rows in data.bounding.items() if rows[-1][0] >= since}
        if recent_bounding:
            out["bounding"] = {
                f: {"steps_of_last_50": len({i for i, _ in rows if i >= since}), "latest_min": rows[-1][1]} for f, rows in recent_bounding.items()
            }
    if data.exec_time:
        idx, ex, clock = data.exec_time[-1]
        out["execution_time_s"] = ex
        out["clock_time_s"] = clock
        if len(data.exec_time) > 10:
            i0, e0, _ = data.exec_time[-min(len(data.exec_time), 50)]
            if idx > i0:
                per_step = (ex - e0) / (idx - i0)
                out["seconds_per_step"] = round(per_step, 4)
                if end_time and data.times and len(data.times) > 1:
                    dt_sim = (data.times[-1] - data.times[max(0, len(data.times) - 50)]) / min(49, len(data.times) - 1)
                    if dt_sim > 0:
                        remaining = (end_time - data.times[-1]) / dt_sim * per_step
                        out["eta_s"] = round(max(0.0, remaining))
    if data.warnings:
        out["warnings"] = {"count": data.warnings, "samples": data.warning_samples}

    if data.fatal:
        state = "failed"
        out["error"] = data.fatal
    elif data.crash:
        state = "crashed"
        out["error"] = data.crash
    elif data.converged:
        state = "converged"
        out["converged"] = data.converged
    elif data.ended:
        state = "finished"
    elif critical:
        state = "diverging"
    else:
        state = "in_progress"
    out["state"] = state
    if state != "in_progress":
        out.pop("eta_s", None)
    trends = [f["log10_trend"] for f in fields.values()]
    if state in ("in_progress", "finished") and trends and all(t is not None and abs(t) < 0.1 for t in trends):
        n = min(window, len(data.times))
        out["plateau"] = (
            f"Residuals changed by less than 0.1 decades over the last {n} steps. For a steady case this means "
            "no further convergence: stop early, check force/probe histories for a converged mean, or improve "
            "mesh/numerics; for an unsteady case it is normal."
        )
    if critical or alarms:
        out["alarms"] = critical + alarms
    return out


def series(data: LogData) -> dict[str, tuple[list[float], list[float]]]:
    """Residual histories as (time, initial_residual) per field, for plotting (without solves before the first step)."""
    out = {}
    for fld, rows in data.residuals.items():
        rows = [r for r in rows if r[0] >= 0]
        out[fld] = ([data.times[r[0]] for r in rows], [r[1] for r in rows])
    return out


_SOLVER = re.compile(r"^(?:foam(?:Multi)?Run|(?!potentialFoam)(?!\w+ToFoam)\w+Foam)$")


def is_solver(app: str) -> bool:
    return bool(_SOLVER.match(app))


_END = re.compile(r"^\s*(?:End|Finalising parallel run)\b", re.M)  # foamMultiRun indents it


def has_ended(text: str) -> bool:
    return bool(_END.search(text))


def unfinished(log: Path, shell: str = "") -> tuple[int, str] | None:
    """The process that writes this log and what killed it ('' if nothing says so), if it is a solver that has not come to its end.

    A solver that is killed cannot say so. The shell of the script that started it does (`shell` is its output), and mpirun
    does for its ranks."""
    with open(log, "rb") as f:
        head = f.read(20_000).decode(errors="replace")
    called, pid = re.search(r"^Exec\s*:\s*(\S+)(.*)", head, re.M), re.search(r"^PID\s*:\s*(\d+)", head, re.M)
    if not called or not pid or not is_solver(Path(called.group(1)).name) or "-postProcess" in called.group(2).split():
        return None
    end = tail(log, 200)
    if has_ended(end):
        return None
    said = re.search(rf"line \d+:\s+{pid.group(1)} ([A-Z][a-z]+(?: \w+)*)", shell) or re.search(r"exited on signal \d+ \(([\w ]+)\)", end)
    return int(pid.group(1)), said.group(1) if said else ""


def heeds_stop(log: Path) -> bool:
    """Whether the application that writes this log ends when stopAt is changed in controlDict. Post-processing tools print
    times as well, but only solvers report how long each step took."""
    with open(log, "rb") as f:
        text = f.read(2_000_000)
    called = re.search(rb"^Exec\s*:\s*(.*)", text, re.M)
    if called and b"-postProcess" in called.group(1).split():
        return False
    return bool(called and is_solver(Path(called.group(1).split()[0].decode(errors="replace")).name)) or b"ExecutionTime = " in text


def crash_line(text: str) -> str | None:
    """The line that reports a floating point exception or segmentation fault, if there is one."""
    return next((ln.strip() for ln in text.splitlines() if _FPE.search(ln)), None)


def find_solver_log(case_dir: Path, readable: Callable[[Path], bool] = Path.is_file) -> Path | None:
    """Most recently modified log.* file in the case that looks like a time-stepping solver log.

    Logs of previous runs (kept as `.1`) do not count: a run that has only just started is not the old one. Nor does
    post-processing, which openfoam.com runs as `simpleFoam -postProcess`."""
    logs = sorted(
        (p for p in case_dir.glob("log.*") if p.is_file() and readable(p) and not re.search(r"\.1$", p.name)), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for p in logs:
        try:
            with open(p, "rb") as f:
                head = f.read(200_000)
        except OSError:  # of another user
            continue
        m = re.search(rb"^Exec\s*:\s*(\S+)(.*)", head, re.M)
        app = Path(m.group(1).decode(errors="replace")).name if m else ""
        if app in ("postProcess", "foamPostProcess") or (m and b"-postProcess" in m.group(2).split()):
            continue
        if re.search(rb"^\s*Time = ", head, re.M) and b"Solving for" in head:
            return p
        if _SOLVER.match(app):
            return p  # it has not come to its first step, or failed before
    return None


def tail(path: Path, lines: int = 60, max_bytes: int = 2_000_000) -> str:
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(0, size - max_bytes))
        data = f.read().decode(errors="replace")
    return "\n".join(data.splitlines()[-lines:])
