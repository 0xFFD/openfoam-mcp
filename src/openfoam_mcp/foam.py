"""OpenFOAM installation discovery, environment sourcing and command execution.

Three ways of reaching OpenFOAM are supported, all behind the same `FoamEnv` interface:

* **native** - an `etc/bashrc` on this machine (Linux packages, source builds on Linux/macOS),
  or an already-sourced environment;
* **launcher** - an `openfoam` launcher script that sources the environment itself
  (OpenFOAM.app on macOS via Homebrew, openfoam.com packages' `openfoamXXXX` commands);
* **container** - a Docker/Podman container with the workspace bind-mounted at the same path,
  the usual route for openfoam.org releases on macOS (and handy on any OS).
"""

from __future__ import annotations

import difflib
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from . import dictparse
from .errors import FoamError

_BASHRC_GLOBS = [
    "/opt/openfoam*/etc/bashrc",  # openfoam.org Debian/Ubuntu packages
    "/opt/OpenFOAM-*/etc/bashrc",
    "/opt/OpenFOAM/OpenFOAM-*/etc/bashrc",
    "/usr/lib/openfoam/openfoam*/etc/bashrc",  # openfoam.com (ESI) packages
    "/usr/share/openfoam/etc/bashrc",
    "~/OpenFOAM/OpenFOAM-*/etc/bashrc",  # source builds (Linux and macOS)
    "~/openfoam/OpenFOAM-*/etc/bashrc",
]

_LAUNCHER_GLOBS = [
    "/opt/homebrew/bin/openfoam",  # OpenFOAM.app via Homebrew (Apple silicon)
    "/usr/local/bin/openfoam",
    "/Applications/OpenFOAM*.app/Contents/Resources/etc/openfoam",
    "~/Applications/OpenFOAM*.app/Contents/Resources/etc/openfoam",
    "/usr/bin/openfoam[0-9]*",  # openfoam.com Linux packages
]

# Directories GUI-launched MCP clients often leave off PATH (notably on macOS).
_EXTRA_PATH = ["/opt/homebrew/bin", "/usr/local/bin", "/Applications/Docker.app/Contents/Resources/bin", "/usr/bin", "/bin"]

_SCRIPT_NAME = re.compile(r"^All[A-Za-z0-9_.-]*$")

# Helper scripts in OpenFOAM's bin directories that `run` must not expose: they would turn it into a general
# shell, bypass --no-scripts, write outside the case, or wait forever for a display or keyboard.
_BLOCKED_APPS = {
    **dict.fromkeys(("foamExec", "foamJob", "foamSolverSweeps", "mpirunDebug", "foamCleanPath"), "it runs arbitrary commands"),
    "foamCreateVideo": "it runs arbitrary commands; use animate",
    **dict.fromkeys(("foamRunTutorials", "foamCleanTutorials", "foamTestTutorial"), "it runs case scripts; use run(app='Allrun')"),
    **dict.fromkeys(("foamCloneCase", "foamCopySettings", "foamNewCase"), "it writes outside the case; use create_case"),
    **dict.fromkeys(("paraFoam", "paraFoamServer", "foamMonitor"), "it needs a display; use render or solver_progress(plot=true)"),
}
# What makes the shell run part of an argument that a helper script passes to `eval`, or `sed` one that it pastes into a
# substitution (`s#NAME#<name>#g`).
_SHELL_CHARS = re.compile(r"[;|&`<>#\n\r]|\$\(")
# The shell function restore0Dir of openfoam.com's Allrun scripts, which keep the initial fields in 0.orig.
RESTORE = "restore0Dir"
_RESTORE_SH = """
[ -d 0.orig ] || { echo "No 0.orig/ to restore."; exit 1; }
case "${1:-}" in
    ("") set -- 0;;
    (-processor) set -- processor*/;;
    (-all) set -- 0 processor*/;;
    (*) echo "Usage: restore0Dir [-processor | -all]"; exit 1;;
esac
for d in "$@"; do
    [ "$d" = 0 ] || [ -d "$d" ] || { echo "The case is not decomposed."; exit 1; }
    [ ! -L "${d%/}" ] || [ "$d" = 0 ] || { echo "${d%/} is a link: nothing was restored, as that would replace files behind it."; exit 1; }
done
for d in "$@"; do
    [ "$d" = 0 ] || d="${d}0"
    echo "Restoring $d/ from 0.orig/"
    rm -rf -- "$d" && cp -rL 0.orig "$d" || exit 1
done
"""

# Run with -I: a json.py in the current directory, the client's project, must not be imported.
_ENV_DUMP = "import json, os; print('OFMCP_ENV' + json.dumps(dict(os.environ)))"

# Shell prologue: source the OpenFOAM bashrc given as $1, leaving the remaining arguments in "$@" for what follows.
# The bashrc must not see them. Both flavours record them in FOAM_SETTINGS and `eval "export ..."` each `name=value`
# one; openfoam.com's etc/config.sh/setup also sources each one that is a file, so the bashrc's own path makes it
# source itself until bash segfaults and a case's Allrun would run during setup. The helper variables are not exported.
_SOURCE_RC = '_ofmcp_rc=$1; shift; _ofmcp_argv=("$@"); set --; source "$_ofmcp_rc" >/dev/null 2>&1; set -- "${_ofmcp_argv[@]}"; '


def _version_key(path: str) -> tuple:
    nums = re.findall(r"\d+", path)
    return tuple(int(n) for n in nums) if nums else (0,)


def _expand(patterns: list[str]) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        found.extend(glob.glob(os.path.expanduser(pattern)))
    return sorted(set(found), key=_version_key, reverse=True)  # newest version first


def find_bashrc() -> list[str]:
    return _expand(_BASHRC_GLOBS)


def find_launchers() -> list[str]:
    found = _expand(_LAUNCHER_GLOBS)
    on_path = shutil.which("openfoam")
    if on_path and on_path not in found:
        found.insert(0, on_path)
    return [f for f in found if os.access(f, os.X_OK)]


def which(name: str, path: str | None = None) -> str | None:
    search = os.pathsep.join(filter(None, [path or os.environ.get("PATH", ""), *_EXTRA_PATH]))
    return shutil.which(name, path=search)


def _physical_cores() -> int:
    """Physical cores on this machine: Open MPI offers one slot per core, not one per hardware thread."""
    try:
        info = Path("/proc/cpuinfo").read_text()
        cores = set(zip(re.findall(r"^physical id\s*:\s*(\d+)", info, re.M), re.findall(r"^core id\s*:\s*(\d+)", info, re.M), strict=False))
        if cores:
            return len(cores)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def _parse_env_dump(text: str, origin: str) -> dict[str, str]:
    for line in text.splitlines():
        if line.startswith("OFMCP_ENV"):
            env = json.loads(line[len("OFMCP_ENV") :])
            if "WM_PROJECT_DIR" not in env:
                break
            return env
    raise FoamError(f"{origin} did not produce an OpenFOAM environment (WM_PROJECT_DIR unset).")


def source_bashrc(bashrc: str) -> dict[str, str]:
    """Environment produced by sourcing an OpenFOAM bashrc (portable: no GNU `env -0` needed)."""
    proc = subprocess.run(
        ["bash", "-c", _SOURCE_RC + 'exec "$1" -I -c "$2"', "_", bashrc, sys.executable, _ENV_DUMP],
        capture_output=True, text=True, timeout=120,
    )
    return _parse_env_dump(proc.stdout, f"Sourcing {bashrc}")


def launcher_env(launcher: str) -> dict[str, str]:
    """Environment from an openfoam.com-style launcher: `openfoam -c '<commands>'`."""
    cmd = f"exec {shlex.quote(sys.executable)} -I -c {shlex.quote(_ENV_DUMP)}"
    try:
        proc = subprocess.run([launcher, "-c", cmd], capture_output=True, text=True, timeout=300)
    except OSError as e:
        raise FoamError(f"Cannot run launcher {launcher}: {e}") from e
    return _parse_env_dump(proc.stdout, f"Launcher {launcher}")


@dataclass
class Completed:
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return (self.stdout + ("\n" + self.stderr if self.stderr.strip() else "")).strip()


# ============================================================================ runners


class LocalRunner:
    """OpenFOAM processes run directly on this machine with the sourced environment."""

    kind = "native"

    def __init__(self, env: dict[str, str]):
        self.env = env

    @property
    def host_env(self) -> dict[str, str]:
        return self.env

    def wrap(self, argv: list[str], cwd: Path, pidfile: str | None = None) -> list[str]:
        return argv

    def list_apps(self, dirs: list[str]) -> dict[str, str]:
        apps: dict[str, str] = {}
        for d in reversed([Path(x) for x in dirs if x and Path(x).is_dir()]):  # earlier dirs override later ones
            for p in d.iterdir():
                if p.is_file() and os.access(p, os.X_OK):
                    apps[p.name] = str(p)
        return apps

    def which(self, name: str) -> str | None:
        return which(name, self.env.get("PATH"))

    def is_script(self, path: str) -> bool:
        with open(path, "rb") as f:
            return f.read(2) == b"#!"

    def read(self, path: str) -> str:
        return Path(path).read_text(errors="replace")

    def is_root(self) -> bool:
        return hasattr(os, "geteuid") and os.geteuid() == 0

    def kill_job(self, pidfile: str | None, sig: str) -> None:
        """Nothing extra: killing the local process group is enough."""

    def describe(self) -> dict:
        return {"backend": self.kind}


class ContainerRunner:
    """OpenFOAM processes run inside a long-lived Docker/Podman container via `exec`.

    The workspace (and any extra roots) are bind-mounted at identical paths, so every path the
    server hands to OpenFOAM is valid on both sides and file tools work on the host unchanged.
    """

    kind = "container"
    _PID = '[ -n "$1" ] && echo $$ > "$1"; shift; '  # args: pidfile or "", then the rest
    # Without a known environment. The PID comes first, so that a job can be stopped while the bashrc still runs.
    _EXEC = _PID + _SOURCE_RC + 'exec "$@"'

    def __init__(self, cli: str, container: str, bashrc: str, image: str | None = None):
        self.cli = cli
        self.container = container
        self.bashrc = bashrc
        self.image = image
        self.env: dict[str, str] = {}
        self._exports: list[str] = []  # `-e NAME=value` for all that the bashrc sets; sourcing it takes over a second

    @property
    def host_env(self) -> dict[str, str]:
        return dict(os.environ)

    def wrap(self, argv: list[str], cwd: Path, pidfile: str | None = None) -> list[str]:
        known = bool(self._exports)
        return [self.cli, "exec", "-i", *self._exports, "-w", str(cwd), self.container, "bash", "-c",
                self._PID + 'exec "$@"' if known else self._EXEC, "ofmcp", pidfile or "", *([] if known else [self.bashrc]), *argv]

    def exec_sh(self, script: str, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
        return subprocess.run([self.cli, "exec", self.container, "bash", "-c", script, "ofmcp", *args],
                              capture_output=True, text=True, errors="replace", timeout=timeout)

    def load_env(self) -> dict[str, str]:
        p = self.exec_sh("env -0; printf '\\1\\0'; " + _SOURCE_RC + "env -0", self.bashrc)
        plain, env = (
            dict(item.strip("\n").split("=", 1) for item in part.split("\0") if "=" in item)
            for part in (p.stdout.split("\1\0", 1) + [""])[:2]
        )
        if "WM_PROJECT_DIR" not in env:
            raise FoamError(f"Sourcing {self.bashrc} inside container '{self.container}' failed: {p.stderr[-500:]}")
        self.env = env
        self._exports = [
            x for k, v in env.items() if plain.get(k) != v and k not in ("_", "PWD", "OLDPWD", "SHLVL") for x in ("-e", f"{k}={v}")
        ]
        return env

    def list_apps(self, dirs: list[str]) -> dict[str, str]:
        p = self.exec_sh('for d in "$@"; do [ -d "$d" ] && find "$d" -maxdepth 1 -type f -perm -u+x; done', *dirs)
        apps: dict[str, str] = {}
        for line in p.stdout.splitlines():  # in the order of `dirs`: the user's own builds come first
            if line.strip():
                apps.setdefault(Path(line).name, line.strip())
        return apps

    def which(self, name: str) -> str | None:
        p = subprocess.run(self.wrap(["bash", "-c", 'command -v "$1"', "ofmcp", name], Path("/")),
                           capture_output=True, text=True, errors="replace", timeout=120)
        return p.stdout.strip() or None

    def is_script(self, path: str) -> bool:
        return self.exec_sh('head -c 2 "$1"', path).stdout == "#!"

    def read(self, path: str) -> str:
        return self.exec_sh('cat "$1"', path).stdout

    def is_root(self) -> bool:
        return self.exec_sh("id -u").stdout.strip() == "0"

    def kill_job(self, pidfile: str | None, sig: str) -> None:
        """Signal the process (group) inside the container; killing the host `exec` client is not enough."""
        if pidfile:
            self.exec_sh(self._KILL_TREE, pidfile, sig, timeout=30)

    # Signal a process and all its descendants, found via /proc (no procps needed in the image).
    _KILL_TREE = r"""
p=$(cat "$1" 2>/dev/null) || exit 0
kids() {
  for s in /proc/[0-9]*/stat; do
    read -r line < "$s" 2>/dev/null || continue
    rest=${line##*) }; set -- $rest
    [ "$2" = "$P" ] && echo "${s//[^0-9]/}"
  done
}
all=$p; frontier=$p
while [ -n "$frontier" ]; do
  next=""
  for P in $frontier; do next="$next $(kids)"; done
  frontier=$(echo $next); all="$all $frontier"
done
kill -"$2" $all 2>/dev/null; true
"""

    def mirror(self, src: str, cache_root: Path) -> Path:
        """Copy a directory out of the container once (used for the tutorials tree)."""
        key = hashlib.sha1(f"{self.container}|{self.image}|{src}".encode()).hexdigest()[:12]
        dest = cache_root / key
        if not dest.is_dir():
            tmp = cache_root / f".{key}.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            cache_root.mkdir(parents=True, exist_ok=True)
            p = subprocess.run([self.cli, "cp", f"{self.container}:{src}", str(tmp)], capture_output=True, text=True)
            if p.returncode != 0:
                raise FoamError(f"Could not copy {src} out of the container: {p.stderr.strip()}")
            os.replace(tmp, dest)
        return dest

    def describe(self) -> dict:
        return {"backend": self.kind, "cli": self.cli, "container": self.container, "image": self.image}


def container_name(image: str, mounts: list[Path]) -> str:
    digest = hashlib.sha1("|".join([image, *map(str, mounts)]).encode()).hexdigest()[:10]
    return f"openfoam-mcp-{digest}"


def start_container(cli: str, container: str | None, image: str | None, mounts: list[Path]) -> tuple[str, str | None]:
    """Make sure a usable container is running. Returns (container name, image)."""
    name = container or container_name(image or "", mounts)
    state = subprocess.run([cli, "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True)
    if state.returncode != 0:
        if not image:
            raise FoamError(f"Container '{name}' does not exist.")
        args = [cli, "run", "-d", "--name", name, "--init", "--entrypoint", "sleep", "-e", "HOME=/tmp"]
        if Path(cli).name.startswith("podman"):
            args.append("--userns=keep-id")
        elif hasattr(os, "getuid"):
            args += ["-u", f"{os.getuid()}:{os.getgid()}"]  # results stay owned by the host user
        for m in mounts:
            m.mkdir(parents=True, exist_ok=True)
            args += ["-v", f"{m}:{m}"]
        p = subprocess.run([*args, image, "infinity"], capture_output=True, text=True, timeout=1800)
        if p.returncode != 0:
            raise FoamError(f"Could not start a container from {image}: {p.stderr.strip()[-800:]}")
    elif state.stdout.strip() != "true":
        p = subprocess.run([cli, "start", name], capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise FoamError(f"Could not start container '{name}': {p.stderr.strip()}")
    return name, image


# ============================================================================ environment


@dataclass
class FoamEnv:
    env: dict[str, str]
    origin: str | None = None  # bashrc / launcher / container used
    runner: LocalRunner | ContainerRunner | None = None
    _apps: dict[str, str] | None = field(default=None, repr=False)
    _parallel: dict[str, bool] = field(default_factory=dict, repr=False)
    _digits: list[str] | None = field(default=None, repr=False)
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "openfoam-mcp")

    def __post_init__(self):
        if self.runner is None:
            self.runner = LocalRunner(self.env)

    @classmethod
    def detect(
        cls,
        bashrc: str | None = None,
        launcher: str | None = None,
        container: str | None = None,
        image: str | None = None,
        container_cli: str | None = None,
        mounts: list[Path] | None = None,
    ) -> FoamEnv:
        if container or image:
            return cls._from_container(container, image, container_cli, mounts or [])
        if launcher:
            return cls(launcher_env(os.path.expanduser(launcher)), f"launcher {launcher}")
        if bashrc:
            return cls(source_bashrc(os.path.expanduser(bashrc)), bashrc)
        if os.environ.get("WM_PROJECT_DIR") and os.environ.get("FOAM_APPBIN"):
            return cls(dict(os.environ), "inherited environment")
        if candidates := find_bashrc():
            return cls(source_bashrc(candidates[0]), candidates[0])
        errors = []
        for cand in find_launchers():
            try:
                return cls(launcher_env(cand), f"launcher {cand}")
            except FoamError as e:
                errors.append(str(e))
        raise FoamError(_not_found_hint() + (f" ({'; '.join(errors)})" if errors else ""))

    @classmethod
    def _from_container(cls, container, image, cli, mounts) -> FoamEnv:
        cli = cli or which("docker") or which("podman")
        if not cli:
            raise FoamError("Container mode needs docker or podman on PATH (or pass --container-cli).")
        name, image = start_container(cli, container, image, mounts)
        probe = ContainerRunner(cli, name, "", image)
        listed = probe.exec_sh(
            "for f in " + " ".join(_BASHRC_GLOBS).replace("~", "$HOME") + '; do [ -f "$f" ] && echo "$f"; done; true'
        ).stdout.split()
        if not listed:
            raise FoamError(f"No OpenFOAM etc/bashrc found inside container '{name}'.")
        runner = ContainerRunner(cli, name, sorted(listed, key=_version_key, reverse=True)[0], image)
        env = runner.load_env()
        for m in mounts:  # the design relies on identical paths on both sides
            m.mkdir(parents=True, exist_ok=True)
            marker = m / f".ofmcp-mount-{os.getpid()}"
            marker.write_text("x")
            try:
                ok = runner.exec_sh('[ -f "$1" ]', str(marker)).returncode == 0
            finally:
                marker.unlink(missing_ok=True)
            if not ok:
                raise FoamError(f"Container '{name}' must bind-mount {m} at the same path (-v {m}:{m}).")
        return cls(env, f"container {name}", runner)

    # ---- identity -------------------------------------------------------
    @property
    def version(self) -> str:
        return self.env.get("WM_PROJECT_VERSION", "?")

    @property
    def project_dir(self) -> Path:
        return Path(self.env["WM_PROJECT_DIR"])

    @property
    def bashrc(self) -> str | None:
        return self.origin

    @cached_property
    def flavor(self) -> str:
        """'org' for openfoam.org (Foundation) builds, 'com' for openfoam.com (ESI) builds."""
        if self.version.startswith("v"):
            return "com"
        if re.fullmatch(r"\d{1,2}|dev", self.version):  # FOAM_API may be left over from a shell with openfoam.com set up
            return "org"
        return "com" if self.env.get("FOAM_API") else "org"

    @cached_property
    def major(self) -> int | None:
        m = re.match(r"v?(\d+)", self.version)
        return int(m.group(1)) if m else None

    @property
    def uses_foam_run(self) -> bool:
        """openfoam.org >= 11 runs modular solvers through foamRun (`solver` entry in controlDict)."""
        return self.flavor == "org" and (self.major or 0) >= 11

    @property
    def post_process_app(self) -> str:
        return "foamPostProcess" if self.flavor == "org" and (self.major or 0) >= 9 else "postProcess"

    @cached_property
    def tutorials(self) -> Path:
        src = self.env.get("FOAM_TUTORIALS", str(self.project_dir / "tutorials"))
        if isinstance(self.runner, ContainerRunner):
            return self.runner.mirror(src, self.cache_dir / "tutorials")
        return Path(src)

    @property
    def host_env(self) -> dict[str, str]:
        return self.runner.host_env

    # ---- applications ---------------------------------------------------
    @property
    def app_dirs(self) -> list[str]:
        keys = ("FOAM_USER_APPBIN", "FOAM_SITE_APPBIN", "FOAM_APPBIN")
        return [*(self.env[k] for k in keys if self.env.get(k)), str(self.project_dir / "bin")]

    @property
    def apps(self) -> dict[str, str]:
        if self._apps is None:
            self._apps = {k: v for k, v in self.runner.list_apps(self.app_dirs).items() if k not in _BLOCKED_APPS}
        return self._apps

    def resolve_app(self, name: str, case_dir: Path | None = None, allow_scripts: bool = True) -> list[str]:
        """Map an application name to an argv prefix, enforcing the allow-list.

        Allowed: OpenFOAM applications and scripts from the installation's bin directories, and
        case-local `All*` scripts (Allrun, Allclean, ...) when scripts are enabled.
        """
        name = name.strip()
        if name == RESTORE:
            return ["bash", "-c", _RESTORE_SH, RESTORE]
        script = name.removeprefix("./")
        if case_dir is not None and _SCRIPT_NAME.match(script) and (case_dir / script).is_file():
            if not allow_scripts:
                raise FoamError("Running case scripts is disabled on this server (--no-scripts).")
            return ["bash", str(case_dir / script)]
        if name in _BLOCKED_APPS:
            raise FoamError(f"'{name}' is not available through this server: {_BLOCKED_APPS[name]}.")
        if "/" in name or name not in self.apps:
            close = [a for a in self.apps if len(name) >= 4 and name.lower() in a.lower()] or difflib.get_close_matches(name, self.apps, cutoff=0.7)
            hint = f" Similar: {', '.join(close[:10])}." if close else " foam_reference('apps') lists the applications."
            raise FoamError(f"'{name}' is not an OpenFOAM application or case script.{hint}")
        return [self.apps[name]]

    def check_args(self, exe: str, args: list[str]) -> None:
        """Refuse arguments that a helper script of OpenFOAM could take for commands. Programs get theirs verbatim."""
        name = Path(exe).name
        if name == "foamInfo" and {"-b", "-browser"} & {*args}:
            raise FoamError("foamInfo -browser is not available through this server: it runs arbitrary commands.")
        bad = next((m for x in args if (m := _SHELL_CHARS.search(x))), None)
        if bad and self.runner.is_script(exe):
            # Replacements for applications of earlier versions: `exec env foamRun -solver incompressibleFluid "$@"`
            program = re.search(r'^(?:exec env )?(foam\w+(?: -solver \w+)?) "\$@"$', self.runner.read(exe), re.M)
            raise FoamError(
                f"{name} is a shell script and might run what follows {bad.group(0)!r} in an argument as a command; leave that out"
                + (f", or use the program that it starts: {program[1]}." if program else ".")
            )

    def dictionary(self, args: list[str], cwd: Path) -> Completed:
        """Run foamDictionary without expanding directives and macros, unless `-expand` asks for it.

        openfoam.com builds expand by default, so that setting one entry would replace every `#include`, `#calc`
        and `$macro` in the file by its current value. Their own `-expand` ignores `-entry`."""
        args = [*args, *self._all_digits(cwd)]
        editing = bool({"-set", "-add", "-remove"} & {*args})
        if "-entry" in args:
            at = args.index("-entry") + 1
            args[at] = self._entry_path(args[at], writes="-remove" not in args and editing)
        path = cwd / args[0]
        text = file_text(path) if editing or self.flavor == "com" else b""
        if editing:
            self.check_edit(args[0], text)
        if self.flavor != "com":
            return self.run_app("foamDictionary", args, cwd)
        # Unexpanded, both branches of an #if are read as plain entries, and one overwrites the other.
        if "-expand" in args or has_if_blocks(text):
            return self.run_app("foamDictionary", [a for a in args if a != "-expand"], cwd)
        if editing:
            if value := next((i + 1 for i, a in enumerate(args) if a in ("-set", "-add")), None):
                args[value] = dictparse.unexpanded(f"x {args[value]}")[2:]
                if has_if_blocks(args[value].encode()):
                    raise FoamError("openfoam.com's foamDictionary cannot write a value with #if in it. Edit the file with read_file and write_file.")
            if b"\0" not in text and len(text) < 1_000_000:  # no input that somebody wrote by hand is larger
                ready = dictparse.unexpanded(text.decode(errors="surrogateescape")).encode(errors="surrogateescape")
                if ready != text:
                    path.write_bytes(ready)
        res = self.run_app("foamDictionary", [*args, "-disableFunctionEntries"], cwd)
        if editing and path.is_file():
            after = path.read_bytes()
            fixed = _as_written(after) if res.returncode == 0 else text
            if fixed != after:
                path.write_bytes(fixed)
        return Completed(res.returncode, _as_written(res.stdout.encode()).decode(), res.stderr)

    def check_edit(self, name: str, text: bytes) -> None:
        """Refuse to edit a dictionary that foamDictionary would damage."""
        problem = None
        if re.search(rb"^[^/\n]*#codeDict\b", text, re.M):
            problem = "has a #codeDict block; foamDictionary would delete what follows it"
        elif self.flavor == "com" and has_if_blocks(text):
            problem = "has #if blocks, which openfoam.com's foamDictionary would destroy"
        elif self.flavor == "com" and b"\0" not in text and (keyword := dictparse.order_matters(text.decode(errors="replace"))):
            problem = f"defines '{keyword}' more than once; openfoam.com's foamDictionary would merge that into one entry and so change others"
        if problem:
            raise FoamError(f"{name} {problem}. Edit it with read_file and write_file.")

    def _all_digits(self, cwd: Path) -> list[str]:
        """foamDictionary's option that keeps it from rounding all numbers of a file to 6 digits. The two lines name it
        differently and old versions have none, so it is looked up once. (With 17 digits 0.1 becomes 0.10000000000000001.)"""
        if self._digits is None:
            text = self.run_app("foamDictionary", ["-help"], cwd).output
            if "-entry" not in text:
                return []  # that was no answer
            option = re.search(r"^\s*(-writePrecision|-precision)\b", text, re.M)
            exact = self.env.get("WM_PRECISION_OPTION") != "SP"  # numbers in single precision only have 6 digits
            self._digits = [option.group(1), "15"] if option and exact else []
        return self._digits

    def _entry_path(self, entry: str, writes: bool) -> str:
        """Entry path in the notation of foamDictionary. It finds patterns such as "(U|k)" by their text without the quotes;
        only the keyword that is written needs them."""
        *parents, name = split_entry(entry) or [entry]
        path = "/".join([*(p.replace('"', "") for p in parents), name if writes else name.replace('"', "")])
        # openfoam.com takes the dots of `rho.air` and "a.*" for separators unless there is a slash; openfoam.org wants none.
        return f"/{path}" if self.flavor == "com" else path

    def supports_parallel(self, name: str) -> bool:
        """False for applications that reject -parallel (blockMesh, surfaceFeatures, decomposePar, ...)."""
        if name == RESTORE:
            return False
        if name not in self._parallel:
            text = self.run_app(name, ["-help"], Path("/")).output  # a directory that every container has
            # Applications list their options, -case among them; wrapper scripts may print anything.
            self._parallel[name] = "-parallel" in text or "-case" not in text
        return self._parallel[name]

    @cached_property
    def mpirun(self) -> str | None:
        return self.runner.which("mpirun")

    @cached_property
    def _open_mpi(self) -> bool:
        return "open mpi" in self.run([self.mpirun, "--version"]).output.lower()

    def mpi_command(self, np: int) -> list[str]:
        """`mpirun -np N`, with the Open MPI options needed for this machine."""
        if not self.mpirun:
            raise FoamError("mpirun not found; install OpenMPI to run in parallel.")
        cmd = [self.mpirun, "-np", str(np)]
        if self._open_mpi:
            if self.runner.kind == "container" or np > _physical_cores():
                cmd.append("--oversubscribe")
            if not any(os.environ.get(v) for v in ("OMPI_MCA_hwloc_base_binding_policy", "PRTE_MCA_hwloc_default_binding_policy")):
                cmd += ["--bind-to", "none"]  # or else every small job is pinned to the same first cores
            if self.runner.is_root():
                cmd.append("--allow-run-as-root")  # Open MPI refuses to start as root otherwise
        return cmd

    # ---- execution ------------------------------------------------------
    def wrap(self, argv: list[str], cwd: Path, pidfile: str | None = None) -> list[str]:
        return self.runner.wrap(argv, cwd, pidfile)

    def run(self, argv: list[str], cwd: Path | None = None, timeout: float = 120) -> Completed:
        cwd = cwd or Path.cwd()
        try:
            p = subprocess.run(
                self.wrap(argv, cwd), cwd=cwd, env=self.host_env,
                capture_output=True, text=True, errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise FoamError(f"{Path(argv[0]).name} timed out after {timeout:.0f}s") from e
        except FileNotFoundError as e:
            raise FoamError(f"Command not found: {argv[0]}") from e
        return Completed(p.returncode, p.stdout, p.stderr)

    def run_app(self, app: str, args: list[str], cwd: Path, timeout: float = 120) -> Completed:
        return self.run([*self.resolve_app(app), *args], cwd=cwd, timeout=timeout)


def _not_found_hint() -> str:
    if sys.platform == "darwin":
        return (
            "OpenFOAM not found. On macOS either install the native OpenFOAM.app "
            "(`brew install gerlero/openfoam/openfoam`, openfoam.com builds) or run OpenFOAM in Docker "
            "(e.g. --container-image opencfd/openfoam-default, or an openfoam.org image). "
            "Source builds are found under ~/OpenFOAM; otherwise pass --bashrc or --launcher."
        )
    return (
        "OpenFOAM not found. Install it (openfoam.org: Ubuntu packages under /opt/openfoamNN; "
        "openfoam.com: packages under /usr/lib/openfoam), source its etc/bashrc before starting the server, "
        "or pass --bashrc /path/to/etc/bashrc, --launcher, or --container-image."
    )


def file_text(path: Path) -> bytes:
    """What OpenFOAM reads for a dictionary. openfoam.org takes X.orig where X is absent; there is nothing if both are."""
    path = next((p for p in (path, path.with_name(f"{path.name}.orig")) if p.is_file()), None)
    return path.read_bytes() if path else b""


_NO_DIRECTIVES = re.compile(rb'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/|#\{.*?#\}', re.S)  # strings, comments and code


def has_if_blocks(text: bytes) -> bool:
    return b"#if" in text and bool(re.search(rb"(?:^|[;{}])\s*#if(?:eq)?\b", _NO_DIRECTIVES.sub(b"", text), re.M))


def _as_written(text: bytes) -> bytes:
    """Undo how openfoam.com's foamDictionary writes what it has not expanded: `$macro;` as `"$macro" ;`, and a directive in
    a new value as `#includeFuncfunctions1 "#includeFunc yPlus";`."""
    text = re.sub(rb'^([ \t]*)"(\$[^"\n]+)"[ \t]*;', rb"\1\2;", text, flags=re.M)
    return re.sub(rb'^([ \t]*)#\w[^\s"]*[ \t]+"(#(?:\\.|[^"\\])*)";', lambda m: m[1] + re.sub(rb"\\(.)", rb"\1", m[2]), text, flags=re.M)


def split_entry(entry: str) -> list[str]:
    """The keywords in an entry path. Those in quotes are regular expressions, and may contain a slash."""
    return re.findall(r'(?:"[^"]*"|[^/])+', entry)


# The line that closes a fatal error message.
FATAL_END = r"\s*(?:\[\d+\]\s*)?FOAM (?:parallel run )?(?:exiting|aborting)"


def strip_banner(text: str) -> str:
    """Remove the OpenFOAM header banner and the `// * * *` separator from tool output."""
    lines = text.strip().splitlines()
    for i, line in enumerate(lines[:-1]):  # one that closes a dictionary is no header
        if line.startswith("// * * *"):
            return "\n".join(lines[i + 1 :]).strip()
    return "\n".join(lines)


def fatal_error(text: str) -> str | None:
    """Extract the `--> FOAM FATAL ERROR` block from OpenFOAM output, if any.

    Parallel runs prefix every line with the rank (`[1] `) and end with "FOAM parallel run exiting"."""
    m = re.search(rf"--> FOAM FATAL (?:IO )?ERROR.*?(?=\n{FATAL_END}|\Z)", text, re.S)
    if not m:
        return None
    lines = [re.sub(r"^\[\d+\] ?", "", ln).rstrip() for ln in m.group(0).splitlines()]
    return "\n".join(lines[:60]).strip()
