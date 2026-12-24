"""Register the server with MCP clients (Claude Code, Codex, Gemini CLI, Cursor, VS Code, ...).

When run inside WSL, clients installed on the Windows side are configured too, launching the
server through `wsl.exe -d <distro> --exec ...`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import tomlkit

NAME = "openfoam"


# ---------------------------------------------------------------- environment


def in_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def windows_dirs() -> dict[str, Path] | None:
    """USERPROFILE and APPDATA of the Windows user, as WSL paths."""
    if not in_wsl() or not shutil.which("cmd.exe"):
        return None
    try:
        # /u: UTF-16 output, since the console code page cannot express every user name.
        out = subprocess.run(
            ["cmd.exe", "/u", "/c", "echo %USERPROFILE%& echo %APPDATA%"], capture_output=True, timeout=20, cwd="/mnt/c",
        ).stdout.decode("utf-16-le").splitlines()
        prof, appdata = out[0].strip(), out[1].strip()
        conv = lambda w: Path(subprocess.run(["wslpath", "-u", w], capture_output=True, text=True).stdout.strip())  # noqa: E731
        return {"home": conv(prof), "appdata": conv(appdata)}
    except (OSError, IndexError, UnicodeError, subprocess.TimeoutExpired):
        return None


@dataclass
class Launch:
    command: str
    args: list[str]

    @property
    def argv(self) -> list[str]:
        return [self.command, *self.args]


def launch(server_args: list[str], windows: bool) -> Launch:
    # Clients start servers in the open project's directory, from which `python -m` would import modules first.
    script = Path(sys.executable).with_name("openfoam-mcp")
    argv = [str(script)] if os.access(script, os.X_OK) else [sys.executable, "-m", "openfoam_mcp"]
    argv += ["serve", *server_args]
    if windows:
        argv = ["wsl.exe", "-d", os.environ.get("WSL_DISTRO_NAME") or "Ubuntu", "--exec", *argv]
    return Launch(argv[0], argv[1:])


# ---------------------------------------------------------------- clients


@dataclass
class Target:
    key: str
    label: str
    path: Path
    marker: Path  # existence means the client is installed
    fmt: str  # mcpServers | claude-code | vscode | opencode | codex
    windows: bool

    def describe(self) -> str:
        side = "Windows" if self.windows else ("WSL" if in_wsl() else "local")
        return f"{self.label} [{side}] {self.path}"


def targets() -> list[Target]:
    out: list[Target] = []
    homes: list[tuple[Path, Path | None, bool]] = []
    home = Path.home()
    linux_appdata = home / ".config"
    if sys.platform == "darwin":
        linux_appdata = home / "Library" / "Application Support"
    homes.append((home, linux_appdata, False))
    if w := windows_dirs():
        homes.append((w["home"], w["appdata"], True))
    for h, appdata, win in homes:
        codex_home = Path(os.environ["CODEX_HOME"]) if os.environ.get("CODEX_HOME") and not win else h / ".codex"
        out += [
            Target("claude-code", "Claude Code", h / ".claude.json", h / ".claude", "claude-code", win),
            Target("codex", "Codex CLI", codex_home / "config.toml", codex_home, "codex", win),
            Target("gemini", "Gemini CLI", h / ".gemini" / "settings.json", h / ".gemini", "mcpServers", win),
            Target("cursor", "Cursor", h / ".cursor" / "mcp.json", h / ".cursor", "mcpServers", win),
            Target("windsurf", "Windsurf", h / ".codeium" / "windsurf" / "mcp_config.json", h / ".codeium" / "windsurf", "mcpServers", win),
            Target("opencode", "opencode", h / ".config" / "opencode" / "opencode.json", h / ".config" / "opencode", "opencode", win),
        ]
        if appdata:
            out += [
                Target("claude-desktop", "Claude Desktop", appdata / "Claude" / "claude_desktop_config.json", appdata / "Claude", "mcpServers", win),
                Target("vscode", "VS Code", appdata / "Code" / "User" / "mcp.json", appdata / "Code" / "User", "vscode", win),
            ]
    return out


def entry_for(fmt: str, spec: Launch) -> dict:
    if fmt == "claude-code":
        return {"type": "stdio", "command": spec.command, "args": spec.args, "env": {}}
    if fmt == "vscode":
        return {"type": "stdio", "command": spec.command, "args": spec.args}
    if fmt == "opencode":
        return {"type": "local", "command": spec.argv, "enabled": True}
    if fmt == "gemini":
        return {"command": spec.command, "args": spec.args, "timeout": 600000}
    if fmt == "codex":
        return {"command": spec.command, "args": spec.args, "startup_timeout_sec": 30, "tool_timeout_sec": 600}
    return {"command": spec.command, "args": spec.args}


def _section(t: Target) -> str:
    return {"vscode": "servers", "opencode": "mcp", "codex": "mcp_servers"}.get(t.fmt, "mcpServers")


# How the server is started or reached, for which there is a new way. `command` and `url` in one entry would contradict each other.
_REPLACED = {
    "command", "args", "type", "url", "httpUrl", "serverUrl", "headers", "http_headers", "env_http_headers", "bearer_token",
    "bearer_token_env_var", "oauth", "oauth_resource",
}


def _new_entry(t: Target, spec: Launch, old: dict | None = None) -> dict:
    return {**entry_for("gemini" if t.key == "gemini" else t.fmt, spec), **_settings(old)}


def _settings(entry: dict | None) -> dict:
    """What the user has set in an entry: environment, disabled tools, approvals, timeouts, ..."""
    return {k: v for k, v in (entry or {}).items() if k not in _REPLACED and v not in ({}, None)}


def _options(entry: dict | None) -> list[str]:
    """The options with which an entry starts the server."""
    parts = [(entry or {}).get(k) for k in ("command", "args")]
    argv = [str(x) for part in parts for x in (part if isinstance(part, list) else [part]) if x is not None]
    at = next((i for i, x in enumerate(argv) if x == "serve"), None)
    if at is None:  # `serve` may be left out
        at = next((i for i, x in enumerate(argv) if re.search(r"(^|[/\\])openfoam[-_]mcp(\.exe)?$", x)), len(argv))
    first = next((i for i in range(at, len(argv)) if argv[i].startswith("--")), len(argv))
    return argv[first:]


def snippet(t: Target, spec: Launch, old: dict | None = None) -> str:
    entry = _new_entry(t, spec, old)
    text = tomlkit.dumps if t.fmt == "codex" else lambda d: json.dumps(d, indent=2)
    return text({_section(t): {NAME: entry}})


# ---------------------------------------------------------------- writing


def _write_private(path: Path, data: bytes, like: Path) -> None:
    """Write a file with the permissions of `like`: client configs often hold API keys and are mode 0600."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    try:
        os.chmod(path, like.stat().st_mode & 0o777 if like.exists() else 0o600)
    except OSError:
        pass  # Windows drives mounted in WSL have no POSIX permissions


def _backup(path: Path) -> None:
    path = path.resolve()
    bak = path.with_name(path.name + ".bak-openfoam-mcp")
    if path.exists() and not bak.exists():
        _write_private(bak, path.read_bytes(), path)


def _atomic_write(path: Path, text: str) -> None:
    path = path.resolve()  # keep a symlink (dotfiles managers) and update the file it points to
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-openfoam-mcp")
    _write_private(tmp, text.encode("utf-8"), path)
    os.replace(tmp, path)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""  # Windows editors may add a BOM


def _load_json(path: Path) -> dict:
    text = _read(path)
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not plain JSON ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def _entry(t: Target) -> dict | None:
    """The entry of this server in a client's config, None if there is none."""
    data = tomlkit.parse(_read(t.path)).unwrap() if t.fmt == "codex" else _load_json(t.path)
    section = data.get(_section(t))
    entry = section.get(NAME) if isinstance(section, dict) else None
    return entry if entry is None or isinstance(entry, dict) else {}


# [mcp_servers.openfoam] and its sub-tables
_CODEX_HEADER = re.compile(rf"""\s*\[\s*(["']?)mcp_servers\1\s*\.\s*(["']?){NAME}\2\s*[.\]]""")


def _parse_toml(text: str) -> dict | None:
    """The content of a TOML text, None if it is not valid."""
    try:
        return tomlkit.parse(text).unwrap()
    except tomlkit.exceptions.TOMLKitError:
        return None


def _comments_below(table: str) -> str:
    """The blank and comment lines at the end of a table: they belong to what follows it."""
    lines = table.splitlines(keepends=True)
    n = len(lines)
    while n and lines[n - 1].strip()[:1] in ("", "#"):
        n -= 1
    return "".join(lines[n:])


def _codex_edit(text: str, new: str) -> str:
    """A Codex config with our entry replaced by `new`, or removed if that is empty, and the rest as it was.

    Works on lines: assigning to a tomlkit document loses neighbouring tables, keys and comments in some layouts.
    """
    kept, ours, at = "", "", None
    for line in text.splitlines(keepends=True):
        mine = bool(_CODEX_HEADER.match(line))
        # The text before a header is valid; a line that looks like one may be part of a multi-line value.
        if (mine or ours) and line.lstrip().startswith("[") and _parse_toml(kept + ours) is not None:
            kept, ours = kept + _comments_below(ours), ""
            if mine:
                at, ours = len(kept) if at is None else at, line
                continue
        if ours:
            ours += line
        else:
            kept += line
    kept += _comments_below(ours)
    doc = tomlkit.parse(kept)
    if NAME in doc.get("mcp_servers", {}):  # written with dotted keys or as an inline table
        del doc["mcp_servers"][NAME]
        kept, at = tomlkit.dumps(doc), None
    at = len(kept) if at is None else at
    edited = "\n\n".join(filter(None, (kept[:at].rstrip("\n"), new.strip("\n"), kept[at:].strip("\n"))))
    edited += "\n" if edited else ""

    def others(content: dict | None) -> dict | None:
        if content and isinstance(servers := content.get("mcp_servers"), dict):
            servers.pop(NAME, None)
            if not servers:
                del content["mcp_servers"]
        return content

    if others(_parse_toml(edited)) != others(_parse_toml(text)):
        raise ValueError("its layout does not allow this change without touching other settings")
    return edited


def _claude_cli(win: bool) -> list[str] | None:
    if win:
        return ["cmd.exe", "/c", "claude"] if shutil.which("cmd.exe") else None
    exe = shutil.which("claude")
    return [exe] if exe else None


def apply(t: Target, spec: Launch, remove: bool = False) -> str:
    entry = _entry(t)
    if t.fmt == "claude-code":
        cli = _claude_cli(t.windows)
        if cli and (remove or not _settings(entry)):  # `claude mcp add` would drop them
            if entry is not None or not remove:
                _backup(t.path)
            kw = {"capture_output": True, "text": True, "timeout": 60}
            if t.windows:
                kw["cwd"] = "/mnt/c"
            r = subprocess.run([*cli, "mcp", "remove", "--scope", "user", NAME], **kw)
            if remove and r.returncode == 0:
                return "removed (claude mcp remove)"
            if not remove:
                r = subprocess.run([*cli, "mcp", "add", "--scope", "user", NAME, "--", *spec.argv], **kw)
                if r.returncode == 0:
                    return "added (claude mcp add --scope user)"
        # Fall back to editing ~/.claude.json directly.
    if remove and entry is None:
        return "not present"
    if t.fmt == "codex":
        text = _codex_edit(_read(t.path), "" if remove else snippet(t, spec, entry))
        _backup(t.path)
        _atomic_write(t.path, text)
        return "removed" if remove else "written"

    data = _load_json(t.path)
    key = _section(t)
    section = data.get(key) or {}
    if not isinstance(section, dict):
        raise ValueError(f'"{key}" in {t.path} is not an object')
    data[key] = section
    if remove:
        del section[NAME]
    else:
        section[NAME] = _new_entry(t, spec, entry)
    if t.fmt == "opencode":
        data.setdefault("$schema", "https://opencode.ai/config.json")
    _backup(t.path)
    _atomic_write(t.path, json.dumps(data, indent=2) + "\n")
    return "removed" if remove else "written"


def run_install(clients: list[str] | None, server_args: list[str], dry_run: bool, remove: bool, all_clients: bool) -> int:
    found = targets()
    if clients:
        unknown = set(clients) - {t.key for t in found}
        if unknown:
            print(f"Unknown client(s): {', '.join(sorted(unknown))}. Known: {', '.join(sorted({t.key for t in found}))}")
            return 2
        chosen = [t for t in found if t.key in clients and (t.marker.exists() or t.path.exists() or all_clients)]
        # A client named explicitly but not detected anywhere is still configured on the native side.
        for c in clients:
            if not any(t.key == c for t in chosen):
                chosen += [t for t in found if t.key == c and not t.windows][:1]
    else:
        chosen = [t for t in found if t.marker.exists() or t.path.exists()]
    if not chosen:
        print("No MCP clients detected. Use --client <name> to configure one explicitly, or `openfoam-mcp config`.")
        return 1
    rc = 0
    for t in chosen:
        spec, old, note = launch(server_args, t.windows), None, ""
        try:
            old = _entry(t)
            before = [] if remove else _options(old)
            if before and not server_args:
                spec = launch(before, t.windows)
                note = f"; the options it had are kept: {shlex.join(before)} (`openfoam-mcp uninstall` first drops them)"
            elif not set(before) <= set(server_args):
                note = f"; the options it had are replaced: {shlex.join(before)}"
            if dry_run and not remove:
                print(f"\n# {t.describe()}{note}\n{snippet(t, spec, old)}")
            elif dry_run:
                print(f"- {t.describe()}: {'not present' if old is None else 'would remove ' + NAME}")
            else:
                print(f"{'-' if remove else '+'} {t.describe()}: {apply(t, spec, remove)}{note}")
        except Exception as e:  # one unusual config must not keep the other clients from being set up
            rc = 1
            print(f"! {t.describe()}: {e}; " + (f"remove {NAME!r} by hand" if remove else f"add this by hand:\n{snippet(t, spec, old)}"))
    if not dry_run and not remove:
        print("\nRestart the client(s) to load the 'openfoam' server.")
    return rc


def print_config(client: str | None, windows: bool, server_args: list[str]) -> None:
    spec = launch(server_args, windows)
    seen = set()
    for t in targets():
        if (client and t.key != client) or t.key in seen:
            continue
        seen.add(t.key)
        print(f"# {t.label}  ({t.path.name})\n{snippet(t, spec)}\n")
