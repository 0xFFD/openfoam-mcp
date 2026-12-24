"""Job records shared by threads, servers and scripts."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from openfoam_mcp import jobs as J
from openfoam_mcp.errors import FoamError
from openfoam_mcp.foam import FoamEnv
from openfoam_mcp.jobs import JobManager


@pytest.fixture
def foam(tmp_path):
    return FoamEnv(dict(os.environ, WM_PROJECT_DIR=str(tmp_path), WM_PROJECT_VERSION="14"))


@pytest.fixture
def start(tmp_path, foam):
    def go(manager, script, log="log.x", case="c"):
        d = tmp_path / case
        d.mkdir(exist_ok=True)
        manager.rotate_log(d / log)
        return manager.start(d, case, "sh", ["sh", "-c", script], d / log, foam)

    return go


def finish(manager, job, timeout=10):
    end = time.monotonic() + timeout
    while (job := manager.get(job.id)).running and time.monotonic() < end:
        time.sleep(0.02)
    assert not job.running
    return job


def test_two_managers_do_not_overwrite_each_other(tmp_path, start):
    """A tool call that waits for a job must not undo what stop_job wrote to its record meanwhile."""
    a, b = JobManager(tmp_path), JobManager(tmp_path)
    waiting = start(a, "sleep 0.4")
    b.mark_stop(b.get(waiting.id), "write", {"stopAt": "endTime"})
    while a.refresh(waiting).running:
        time.sleep(0.02)
    assert waiting.stop_requested == "write" and waiting.public()["state"] == "stopped"
    assert [j.id for j in b.pending_restore("c")] == [waiting.id]
    assert b.take_restore(b.get(waiting.id)) == {"stopAt": "endTime"}
    assert a.take_restore(waiting) == {} and a.pending_restore("c") == []


def test_only_one_server_edits_a_case_at_a_time(tmp_path):
    a, b, order = JobManager(tmp_path), JobManager(tmp_path), []

    def edit():
        with b.editing("c"):
            order.append("b")

    with a.editing("c"), a.editing("c"):  # may be nested
        other = threading.Thread(target=edit)
        other.start()
        with b.editing("another case"):
            time.sleep(0.4)
        order.append("a")
    other.join(5)
    assert order == ["a", "b"]
    with a.editing("c"):
        pass


def test_logs_move_with_their_jobs(tmp_path, start):
    m = JobManager(tmp_path)
    ids = []
    for i in range(3):
        job = start(m, f"echo run {i}")
        finish(m, job)
        ids.append(job.id)
    logs = [m.get(i).log for i in ids]
    assert logs[0].endswith(".replaced") and m.get(ids[0]).public()["log"] is None
    assert Path(logs[1]).read_text() == "run 1\n" and Path(logs[2]).read_text() == "run 2\n"


def test_new_logs_do_not_go_through_links(tmp_path):
    for target in ("missing", "old"):
        (tmp_path / "old").write_text("original")
        log = tmp_path / "log.x"
        log.symlink_to(tmp_path / target)
        JobManager(tmp_path / "state").rotate_log(log)
        log.write_text("new")
        assert not log.is_symlink() and not (tmp_path / "missing").exists() and (tmp_path / "old").read_text() == "original"
        log.unlink()


def test_concurrent_polls(tmp_path, start):
    m = JobManager(tmp_path)
    jobs = [start(m, "sleep 0.1", f"log.{i}") for i in range(6)]
    problems = []

    def poll():
        try:
            while any(j.running for j in m.all()):
                pass
        except Exception as e:
            problems.append(e)

    threads = [threading.Thread(target=poll) for _ in range(4)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert not problems and all(m.get(j.id).returncode == 0 for j in jobs)
    assert not list((tmp_path / "jobs").glob("*.tmp"))


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_a_zombie_has_ended(tmp_path):
    p = subprocess.Popen(["sleep", "30"])
    assert J._proc_start(p.pid)
    p.send_signal(signal.SIGKILL)
    end = time.monotonic() + 5
    while J._proc_start(p.pid) and time.monotonic() < end:
        time.sleep(0.02)
    assert J._proc_start(p.pid) is None  # although nobody has waited for it
    p.wait()


def test_elapsed_time_ends_with_the_job(tmp_path, start):
    m = JobManager(tmp_path)
    job = start(m, "true")
    time.sleep(1)
    assert finish(m, job).public()["elapsed_s"] < 0.8


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "x.json"])
def test_job_ids_are_not_paths(tmp_path, bad):
    with pytest.raises(FoamError, match="No job with id"):
        JobManager(tmp_path).get(bad)


def test_nested_cases_count_as_running(tmp_path, start):
    m = JobManager(tmp_path)
    (tmp_path / "project").mkdir()
    job = start(m, "sleep 5", case="project/sub")
    assert m.running_for("project") and not m.running_for("proj")
    m.kill(job)
    finish(m, job)


def test_sequence_worker_stops_at_the_first_failure(tmp_path):
    import json

    from openfoam_mcp import _sequence

    steps = [{"app": a, "np": 1, "log": str(tmp_path / f"log.{a}"), "argv": ["sh", "-c", c]} for a, c in (("one", "echo 1"), ("two", "exit 3"), ("three", "echo 3"))]
    spec = tmp_path / "s.steps"
    spec.write_text(json.dumps({"cwd": str(tmp_path), "com": False, "steps": steps}))
    p = subprocess.run([sys.executable, _sequence.__file__, str(spec)], capture_output=True, text=True)
    states = [json.loads(ln.split(" ", 1)[1])["state"] for ln in p.stdout.splitlines()]
    assert p.returncode == 3 and states == ["running", "succeeded", "running", "failed"]
    assert (tmp_path / "log.one").read_text() == "1\n" and not (tmp_path / "log.three").exists()
