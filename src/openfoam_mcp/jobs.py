"""Background job management that survives MCP server restarts.

Every job runs detached in its own process group under a small bash wrapper that records
the exit code to disk. Job metadata lives in `<workspace>/.openfoam-mcp/jobs/<id>.json`,
so a restarted server (or a different MCP client) can still see, monitor and stop it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import FoamError

try:
    import fcntl
except ImportError:  # not a Unix
    fcntl = None

if TYPE_CHECKING:
    from .foam import FoamEnv

_WRAPPER = '"$@" > "$OFMCP_LOG" 2>&1 < /dev/null; echo $? > "$OFMCP_RC"'
_REPLACED = ".replaced"
_PATIENCE_S = 30.0  # how long a call waits for another one that is preparing the same case
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class Job:
    id: str
    case: str
    app: str
    argv: list[str]
    log: str
    pid: int
    started: float
    np: int = 1
    proc_start: str | None = None  # /proc start ticks, guards against PID reuse
    finished: float | None = None
    returncode: int | None = None
    stop_requested: str | None = None
    restore: dict = field(default_factory=dict)  # controlDict entries to restore after a graceful stop
    pidfile: str | None = None  # in-container PID, for jobs run through a container backend
    logs: list[str] = field(default_factory=list)  # every log a sequence writes, besides its own
    problem: str | None = None  # a case script that went on after one of its steps failed: which one
    examined: bool = False  # whether that has been looked at

    @classmethod
    def from_json(cls, text: str) -> Job:
        data = json.loads(text)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})  # tolerate newer servers' fields

    @property
    def is_sequence(self) -> bool:
        return self.app == "sequence"

    @property
    def is_script(self) -> bool:
        return self.argv[0] == "bash"

    @property
    def running(self) -> bool:
        return self.returncode is None

    def public(self) -> dict:
        d = {
            "job_id": self.id,
            "case": self.case,
            "app": self.app,
            "command": " ".join(Path(self.argv[0]).name if i == 0 else a for i, a in enumerate(self.argv)),
            "np": self.np,
            "log": Path(self.log).name,
            "state": "running" if self.running else ("succeeded" if self.returncode == 0 else "failed"),
            "elapsed_s": round((self.finished or time.time()) - self.started, 1),
        }
        if self.is_sequence:
            del d["command"]  # only the worker's own command line
        if self.log.endswith(_REPLACED):
            d["log"] = None
            d["log_note"] = "overwritten by later runs"
        if self.returncode is not None:
            d["returncode"] = self.returncode
            if self.returncode == 0 and self.problem:
                d["state"] = "completed_with_errors"
        if self.stop_requested:
            d["stop_requested"] = self.stop_requested
            if not self.running:
                d["state"] = "stopped"
        return d


def _proc_start(pid: int) -> str | None:
    """A process's start time, used as identity to guard against PID reuse; None if not running.

    Linux reads /proc; macOS and other Unixes fall back to `ps`. Each column needs its own -o there: all that follows
    the first `=` is a header, so `stat=,lstart=` would be one column.
    """
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").exists():
        try:
            info = stat.read_text().rsplit(")", 1)[1].split()
            return None if info[0] in "ZX" else info[19]  # a zombie waits for another server to notice its end
        except (OSError, IndexError):
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    state, _, started = out.stdout.strip().partition(" ")
    return None if state.startswith("Z") else started.strip() or None


class JobManager:
    def __init__(self, state_dir: Path):
        self.dir = state_dir / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen] = {}
        self._mutex = threading.RLock()
        self._depth = 0
        self._starting: dict[str, threading.Lock] = {}
        self._editing: dict[str, tuple[threading.RLock, list]] = {}

    @contextmanager
    def _locked(self):
        """Exclusive access to the job records, among the threads of this server and among servers."""
        with self._mutex:
            self._depth += 1
            try:
                if self._depth > 1 or fcntl is None:
                    yield
                    return
                with open(self.dir / ".lock", "w") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX)
                    except OSError:
                        pass  # a file system without locks
                    yield
            finally:
                self._depth -= 1

    @contextmanager
    def starting(self, case_name: str):
        """Held from the first look at a case until a job for it is recorded (or the case is cleaned): decomposing takes
        a while, and two calls at once would both do it. Not to be nested."""
        with self._mutex:
            lock = self._starting.setdefault(case_name, threading.Lock())
        busy = "Another call is preparing or cleaning this case (decomposing it, for example). Try again in a moment."
        if not lock.acquire(timeout=_PATIENCE_S):
            raise FoamError(busy)
        try:
            with self._among_servers(case_name, "lock", busy):
                yield
        finally:
            lock.release()

    @contextmanager
    def editing(self, case_name: str):
        """Held while a dictionary is read, changed and written back as a whole. May be nested."""
        with self._mutex:
            lock, holders = self._editing.setdefault(case_name, (threading.RLock(), []))
        with lock:
            holders.append(1)
            try:
                if len(holders) > 1:
                    yield
                else:
                    with self._among_servers(case_name, "edit.lock", "Another program is editing this case. Try again in a moment."):
                        yield
            finally:
                holders.pop()

    @contextmanager
    def _among_servers(self, case_name: str, kind: str, busy: str):
        with open(self.dir / f"{hashlib.sha1(case_name.encode()).hexdigest()[:16]}.{kind}", "w") as f:
            deadline = time.monotonic() + _PATIENCE_S
            while fcntl is not None:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise FoamError(busy) from None
                    time.sleep(0.1)
                except OSError:
                    break  # a file system without locks
            yield

    # ---- persistence ----------------------------------------------------
    def _path(self, job_id: str) -> Path:
        return self.dir / f"{job_id}.json"

    def steps_file(self, job_id: str) -> Path:
        """What a sequence job runs; its worker reads this file."""
        return self.dir / f"{job_id}.steps"

    def _save(self, job: Job) -> None:
        tmp = self.dir / f"{job.id}.{secrets.token_hex(4)}.tmp"
        tmp.write_text(json.dumps(asdict(job), indent=1))
        os.replace(tmp, self._path(job.id))

    def _reload(self, job: Job) -> None:
        """Take over what others (another tool call, another server) have recorded about the job since it was read."""
        try:
            job.__dict__.update(Job.from_json(self._path(job.id).read_text()).__dict__)
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def update(self, job: Job, **changes) -> Job:
        """Change some fields of a job's record and leave the others as they are on disk."""
        with self._locked():
            self._reload(job)
            job.__dict__.update(changes)
            self._save(job)
        return job

    def take_restore(self, job: Job) -> dict:
        """The controlDict entries still to be restored; handed out once, so that only one caller restores them."""
        with self._locked():
            self._reload(job)
            restore, job.restore = job.restore, {}
            if restore:
                self._save(job)
        return restore

    def rotate_log(self, log: Path) -> None:
        """Keep the previous log of the same name as `<log>.1`, and let the jobs that wrote it know."""
        if not log.exists():
            log.unlink(missing_ok=True)  # a link to nothing, which the new log would be written through
            return
        old, new = str(log), f"{log}.1"
        moved = {new: old + _REPLACED, old: new}
        with self._locked():
            for job in self.all():
                if job.log in moved or any(x in moved for x in job.logs):
                    job.log = moved.get(job.log, job.log)
                    job.logs = [moved.get(x, x) for x in job.logs]
                    self._save(job)
            os.replace(log, new)

    def _load(self, job_id: str) -> Job:
        try:
            if not _JOB_ID.match(job_id):
                raise FileNotFoundError(job_id)
            return Job.from_json(self._path(job_id).read_text())
        except FileNotFoundError:
            raise FoamError(f"No job with id '{job_id}'. Use job_status() to list jobs.") from None
        except (ValueError, TypeError, AttributeError) as e:
            raise FoamError(f"The record of job '{job_id}' is unreadable: {e}") from None

    # ---- lifecycle ------------------------------------------------------
    def new_id(self, app: str) -> str:
        return f"{re.sub(r'[^A-Za-z0-9_-]', '', app.replace('/', '_'))[:24]}-{secrets.token_hex(3)}"

    def pidfile(self, job_id: str, foam: FoamEnv) -> str | None:
        """Where a process inside the container records its PID, so that it can be stopped from outside."""
        return str(self.dir / f"{job_id}.pid") if foam.runner.kind == "container" else None

    def start(
        self, case_dir: Path, case_name: str, app: str, argv: list[str], log: Path, foam: FoamEnv, np: int = 1,
        job_id: str | None = None, on_host: bool = False, logs: list[str] | None = None,
    ) -> Job:
        """Start a detached job. `on_host` runs argv as it is instead of through the OpenFOAM backend."""
        job_id = job_id or self.new_id(app)
        rc_file = self.dir / f"{job_id}.rc"
        pidfile = self.pidfile(job_id, foam)
        wenv = dict(foam.host_env, OFMCP_LOG=str(log), OFMCP_RC=str(rc_file))
        started = time.time()  # before the process exists: everything it writes is newer than this
        proc = subprocess.Popen(
            ["bash", "-c", _WRAPPER, "ofmcp", *(argv if on_host else foam.wrap(argv, case_dir, pidfile))],
            cwd=case_dir,
            env=wenv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._procs[job_id] = proc
        job = Job(
            id=job_id,
            case=case_name,
            app=app,
            argv=argv,
            log=str(log),
            pid=proc.pid,
            started=started,
            np=np,
            proc_start=_proc_start(proc.pid),
            pidfile=pidfile,
            logs=logs or [],
        )
        self._save(job)
        return job

    def refresh(self, job: Job) -> Job:
        if job.returncode is not None:
            return job
        with self._locked():
            self._reload(job)
            return self._refresh(job)

    def _refresh(self, job: Job) -> Job:
        if job.returncode is not None:
            return job
        proc = self._procs.get(job.id)
        if proc is not None:
            proc.poll()  # reap our own children so they do not linger as zombies
        rc_file = self.dir / f"{job.id}.rc"
        alive = _proc_start(job.pid) is not None and _proc_start(job.pid) == job.proc_start
        if rc_file.exists() and rc_file.read_text().strip():
            job.returncode = int(rc_file.read_text().strip())
            job.finished = rc_file.stat().st_mtime  # when it ended, not when somebody first asked
        elif not alive:
            job.returncode = -1  # vanished without recording an exit code (killed, or machine restarted)
            log = Path(job.log)
            just_killed = job.stop_requested is not None or not log.is_file()
            job.finished = time.time() if just_killed else max(job.started, log.stat().st_mtime)
        else:
            return job
        self._procs.pop(job.id, None)
        self._save(job)
        return job

    def get(self, job_id: str) -> Job:
        return self.refresh(self._load(job_id))

    def all(self) -> list[Job]:
        jobs = []
        for p in self.dir.glob("*.json"):
            try:
                jobs.append(self.refresh(Job.from_json(p.read_text())))
            except (ValueError, TypeError, AttributeError, OSError):
                continue
        return sorted(jobs, key=lambda j: j.started, reverse=True)

    def running_for(self, case_name: str) -> list[Job]:
        """Jobs running in a case, or in cases below it."""
        return [j for j in self.all() if j.running and (j.case == case_name or j.case.startswith(case_name + "/"))]

    def pending_restore(self, case_name: str) -> list[Job]:
        """Finished jobs whose controlDict edits (from a graceful stop) were never undone."""
        return [j for j in self.all() if not j.running and j.restore and j.case == case_name]

    def mark_stop(self, job: Job, mode: str, restore: dict | None = None) -> None:
        self.update(job, stop_requested=mode, **({"restore": restore} if restore else {}))

    def kill(self, job: Job, sig: int = signal.SIGTERM, foam: FoamEnv | None = None) -> None:
        if not job.running:
            return
        if job.pidfile and foam is not None:
            deadline = time.monotonic() + 3
            while not Path(job.pidfile).exists() and time.monotonic() < deadline:
                time.sleep(0.05)  # only just started: `docker exec` takes a moment
            foam.runner.kill_job(job.pidfile, signal.Signals(sig).name.removeprefix("SIG"))
        try:
            os.killpg(job.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass  # already gone (macOS reports a group of zombies as EPERM)

    def prune(self, keep: int = 200) -> None:
        jobs = [j for j in self.all() if not j.running]
        for j in jobs[keep:]:
            for suffix in (".json", ".rc", ".pid", ".steps", ".steps.stop"):
                (self.dir / f"{j.id}{suffix}").unlink(missing_ok=True)
