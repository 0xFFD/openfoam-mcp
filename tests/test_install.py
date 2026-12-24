"""Client configuration writers, exercised against a fake home directory."""

import json
import sys

import pytest
import tomlkit

from openfoam_mcp import cli, install


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(install, "windows_dirs", lambda: None)
    monkeypatch.setattr(install, "_claude_cli", lambda win: None)
    return tmp_path


def _targets(home):
    return {t.key: t for t in install.targets()}


def test_codex_preserves_existing_config(home):
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text('model = "x"\n\n[mcp_servers.other]\ncommand = "foo"\n')
    t = _targets(home)["codex"]
    spec = install.launch(["--workspace", "/w"], windows=False)
    install.apply(t, spec)
    doc = tomlkit.parse(cfg.read_text())
    assert doc["model"] == "x"
    assert doc["mcp_servers"]["other"]["command"] == "foo"
    entry = doc["mcp_servers"]["openfoam"]
    assert entry["args"][-2:] == ["--workspace", "/w"]
    assert entry["tool_timeout_sec"] == 600
    assert (cfg.parent / "config.toml.bak-openfoam-mcp").exists()
    install.apply(t, spec, remove=True)
    assert "openfoam" not in tomlkit.parse(cfg.read_text())["mcp_servers"]


def test_codex_scattered_server_tables(home):
    """Real configs often interleave [mcp_servers.*] with other tables."""
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text(
        '[mcp_servers.a]\ncommand = "a"\n\n[projects."c:\\\\x"]\ntrust_level = "trusted"\n\n'
        '[mcp_servers.b]\ncommand = "b"\n'
    )
    t = _targets(home)["codex"]
    install.apply(t, install.launch([], windows=False))
    install.apply(t, install.launch(["--no-scripts"], windows=False))  # re-install replaces the entry
    doc = tomlkit.parse(cfg.read_text())
    assert {"a", "b", "openfoam"} <= set(doc["mcp_servers"])
    assert doc["mcp_servers"]["openfoam"]["args"][-1] == "--no-scripts"
    assert doc["projects"]["c:\\x"]["trust_level"] == "trusted"
    install.apply(t, install.launch([], windows=False), remove=True)
    assert "openfoam" not in tomlkit.parse(cfg.read_text())["mcp_servers"]


OURS = '[mcp_servers.openfoam]\ncommand = "old"\nargs = [\n  "x",\n]\n'
CODEX = {
    "sub-table apart": OURS + '\n[tools]\nweb = true\n\n[mcp_servers.openfoam.env]\nA = "1"\n\n[mcp_servers.prod]\ncommand = "p"\n[mcp_servers.prod.env]\nT = "t"\n',
    "dotted keys": 'mcp_servers.prod.command = "p"\nmcp_servers.openfoam.command = "old"\nmodel = "x"\n',
    "in one section": '[mcp_servers]\nopenfoam = {command = "old"}\nprod = {command = "p"}\n\n[t]\na = 1\n',
    "comments": "# first\n" + OURS + '\n# about prod\n[mcp_servers.prod]\ncommand = "p"  # why\n# last\n',
    "comment at the end": '[mcp_servers.prod]\ncommand = "p"\n\n' + OURS + "# last\n",
    "quoted": '["mcp_servers" . \'openfoam\']\ncommand = "old"\n[[hooks]]\na = 1\n[[hooks]]\na = 2\n',
    "similar names": 'text = """\n[mcp_servers.openfoam]\n"""\n\n[mcp_servers.openfoam2]\ncommand = "p"\n',
}


@pytest.mark.parametrize("text", CODEX.values(), ids=CODEX.keys())
def test_codex_keeps_everything_else(home, text):
    """tomlkit's own assignment loses servers, keys and comments beside the entry in such layouts."""

    def others():
        doc = tomlkit.parse(cfg.read_text()).unwrap()
        servers = doc.pop("mcp_servers", {})
        entry = servers.pop("openfoam", None)
        return (doc, servers), entry, [line for line in cfg.read_text().splitlines() if "#" in line]

    t = _targets(home)["codex"]
    cfg = t.path
    cfg.parent.mkdir()
    cfg.write_text(text)
    settings, old, comments = others()
    spec = install.Launch("new", ["serve"])
    assert install.apply(t, spec) == "written"
    after = others()
    assert after[0] == settings and after[2] == comments and after[1]["command"] == "new"
    assert after[1].get("env") == (old or {}).get("env")
    written = cfg.read_text()
    install.apply(t, spec)
    assert cfg.read_text() == written
    assert install.apply(t, spec, remove=True) == "removed"
    assert others() == (settings, None, comments)
    assert install.apply(t, spec, remove=True) == "not present"


def test_codex_layout_that_cannot_be_extended(home, capsys):
    cfg = _targets(home)["codex"].path
    cfg.parent.mkdir()
    cfg.write_text('mcp_servers = {prod = {command = "p"}}\n')
    assert install.run_install(["codex"], [], dry_run=False, remove=False, all_clients=False) == 1
    assert "add this by hand:\n[mcp_servers.openfoam]" in capsys.readouterr().out
    assert cfg.read_text() == 'mcp_servers = {prod = {command = "p"}}\n'


@pytest.mark.parametrize(
    "key,section",
    [("cursor", "mcpServers"), ("gemini", "mcpServers"), ("claude-code", "mcpServers"), ("vscode", "servers"), ("opencode", "mcp")],
)
def test_json_clients(home, key, section):
    t = _targets(home)[key]
    t.path.parent.mkdir(parents=True, exist_ok=True)
    t.path.write_text(json.dumps({section: {"keep": {"command": "x"}}, "other": 1}))
    install.apply(t, install.launch([], windows=False))
    data = json.loads(t.path.read_text())
    assert data["other"] == 1 and "keep" in data[section]
    entry = data[section]["openfoam"]
    argv = entry["command"] if key == "opencode" else [entry["command"], *entry["args"]]
    assert argv == install.launch([], windows=False).argv


@pytest.mark.parametrize("script", [True, False])
def test_launch_command(tmp_path, monkeypatch, script):
    """`python -m` imports modules from the client's project first, so it is only used where the script is elsewhere."""
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-22.04")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    if script:
        (tmp_path / "openfoam-mcp").write_text("#!/bin/sh\n")
        (tmp_path / "openfoam-mcp").chmod(0o755)
    command = [str(tmp_path / "openfoam-mcp")] if script else [str(tmp_path / "python"), "-m", "openfoam_mcp"]
    command += ["serve", "--workspace", "/w"]
    assert install.launch(["--workspace", "/w"], windows=False).argv == command
    assert install.launch(["--workspace", "/w"], windows=True).argv == ["wsl.exe", "-d", "Ubuntu-22.04", "--exec", *command]


def test_paths_in_client_configs_are_absolute(home, monkeypatch):
    monkeypatch.chdir(home)
    options = ["--launcher", "./of/openfoam", "--container-cli", "tools/docker", "--gpu-python", "v/python", "--container-image", "opencfd/openfoam-default"]
    assert cli.main(["install", "--client", "cursor", *options]) == 0
    args = json.loads(_targets(home)["cursor"].path.read_text())["mcpServers"]["openfoam"]["args"]
    given = dict(zip(args[-8::2], args[-7::2], strict=True))
    assert given == {
        "--launcher": f"{home}/of/openfoam", "--container-cli": f"{home}/tools/docker", "--gpu-python": f"{home}/v/python",
        "--container-image": "opencfd/openfoam-default",
    }
    assert cli.main(["install", "--client", "cursor", "--launcher", "openfoam", "--container-cli", "podman"]) == 0
    args = json.loads(_targets(home)["cursor"].path.read_text())["mcpServers"]["openfoam"]["args"]
    assert args[-4:] == ["--launcher", "openfoam", "--container-cli", "podman"]


def test_uninstall_preview(home, capsys):
    targets = _targets(home)
    for key, servers in (("cursor", {"other": {}}), ("gemini", {"openfoam": {}})):
        targets[key].path.parent.mkdir(parents=True)
        targets[key].path.write_text(json.dumps({"mcpServers": servers}))
    assert install.run_install(None, [], dry_run=True, remove=True, all_clients=False) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[0].endswith("settings.json: would remove openfoam") and out[1].endswith("mcp.json: not present")
    assert "openfoam" in targets["gemini"].path.read_text()


def test_environment_of_the_entry_is_kept(home):
    for key, name in (("cursor", "env"), ("claude-code", "env"), ("opencode", "environment")):
        t = _targets(home)[key]
        t.path.parent.mkdir(parents=True, exist_ok=True)
        section = "mcp" if key == "opencode" else "mcpServers"
        t.path.write_text(json.dumps({section: {"openfoam": {"command": "old", name: {"A": "1"}}}}))
        install.apply(t, install.Launch("new", []))
        entry = json.loads(t.path.read_text())[section]["openfoam"]
        assert entry[name] == {"A": "1"} and "new" in entry["command"]


SETTINGS = {
    "cursor": {"disabled": True, "disabledTools": ["run"], "env": {"A": "1"}},
    "gemini": {"excludeTools": ["delete_case"], "trust": False, "timeout": 30000},
    "claude-code": {"timeout": 1234, "alwaysLoad": True},
    "opencode": {"enabled": False},
    "codex": {"enabled": False, "disabled_tools": ["delete_case"], "tool_timeout_sec": 3000, "tools": {"run": {"approval_mode": "prompt"}}, "env": {"A": "1"}},
}


def _put(t, entry):
    t.path.parent.mkdir(parents=True, exist_ok=True)
    t.path.write_text((tomlkit.dumps if t.fmt == "codex" else json.dumps)({install._section(t): {"openfoam": entry}}))


@pytest.mark.parametrize("key", SETTINGS)
def test_settings_of_the_entry_are_kept(home, monkeypatch, key):
    """Installing again must not give back a tool that the user has disabled, or switch on the server."""
    monkeypatch.setattr(install, "_claude_cli", lambda win: ["false"])  # it would write a new entry
    t = _targets(home)[key]
    _put(t, {"command": "old", "args": [], "url": "http://localhost/mcp", "headers": {"x": "y"}, **SETTINGS[key]})
    assert install.apply(t, install.Launch("new", ["serve"])) == "written"
    entry = install._entry(t)
    assert SETTINGS[key].items() <= entry.items() and "new" in entry["command"] and not {"url", "headers"} & entry.keys()


@pytest.mark.parametrize(
    "key,command,args",
    [
        ("cursor", "/v/python", ["-m", "openfoam_mcp", "serve"]), ("codex", "wsl.exe", ["-d", "U", "--exec", "/v/openfoam-mcp", "serve"]),
        ("opencode", ["/v/openfoam-mcp"], None), ("gemini", "uvx", ["--from", "git+https://x/openfoam-mcp", "openfoam-mcp"]),
    ],
)
def test_server_options_are_kept_unless_others_are_given(home, capsys, key, command, args):
    old = ["--no-scripts", "--root", "/my data"]
    t = _targets(home)[key]
    _put(t, {"command": [*command, *old]} if args is None else {"command": command, "args": [*args, *old]})
    new = ["--root", "/x"]
    for given, now, said in (([], old, "are kept: --no-scripts --root '/my data'"), (new, new, "are replaced: --no-scripts"), (new, new, None)):
        for dry_run in (True, False):
            assert install.run_install([key], given, dry_run, remove=False, all_clients=False) == 0
            out = capsys.readouterr().out
            assert said in out if said else "the options it had" not in out
        entry = install._entry(t)
        assert [*(entry["command"] if args is None else entry["args"])][-len(now) - 1 :] == ["serve", *now]


def test_backup_before_the_claude_cli_edits_the_config(home, monkeypatch):
    t = _targets(home)["claude-code"]
    backup = t.path.with_name(t.path.name + ".bak-openfoam-mcp")
    monkeypatch.setattr(install, "_claude_cli", lambda win: ["true"])
    t.path.write_text('{"mcpServers": {}}')
    install.apply(t, install.Launch("new", []), remove=True)
    assert not backup.exists()
    install.apply(t, install.Launch("new", []))
    assert backup.read_text() == '{"mcpServers": {}}'


def test_jsonc_is_not_clobbered(home):
    t = _targets(home)["vscode"]
    t.path.parent.mkdir(parents=True, exist_ok=True)
    t.path.write_text('{ // comment\n "servers": {} }')
    with pytest.raises(ValueError):
        install.apply(t, install.launch([], windows=False))
    assert "// comment" in t.path.read_text()


def test_private_config_stays_private(home):
    t = _targets(home)["cursor"]
    t.path.parent.mkdir(parents=True)
    t.path.write_text('{"mcpServers": {"x": {"env": {"KEY": "secret"}}}}')
    t.path.chmod(0o600)
    install.apply(t, install.launch([], windows=False))
    for p in (t.path, t.path.with_name(t.path.name + ".bak-openfoam-mcp")):
        assert p.stat().st_mode & 0o777 == 0o600


def test_symlinked_config_is_updated_in_place(home):
    t = _targets(home)["cursor"]
    t.path.parent.mkdir(parents=True)
    real = home / "dotfiles.json"
    real.write_text("{}")
    t.path.symlink_to(real)
    install.apply(t, install.launch([], windows=False))
    assert t.path.is_symlink() and "openfoam" in json.loads(real.read_text())["mcpServers"]


def test_byte_order_mark_and_null_section(home):
    t = _targets(home)["vscode"]
    t.path.parent.mkdir(parents=True)
    t.path.write_bytes(b"\xef\xbb\xbf" + b'{"servers": null}')
    install.apply(t, install.launch([], windows=False))
    assert "openfoam" in json.loads(t.path.read_text())["servers"]


def test_one_bad_config_does_not_stop_the_others(home, capsys):
    targets = _targets(home)
    for key, text in (("cursor", "[1, 2]"), ("gemini", "{}")):
        targets[key].path.parent.mkdir(parents=True)
        targets[key].path.write_text(text)
    assert install.run_install(None, [], dry_run=False, remove=False, all_clients=False) == 1
    assert "does not hold a JSON object" in capsys.readouterr().out
    assert targets["cursor"].path.read_text() == "[1, 2]" and "openfoam" in targets["gemini"].path.read_text()


def test_failed_removal_falls_back_to_the_file(home, monkeypatch):
    t = _targets(home)["claude-code"]
    t.path.write_text(json.dumps({"mcpServers": {"openfoam": {"command": "x"}}}))
    monkeypatch.setattr(install, "_claude_cli", lambda win: ["false"])
    assert install.apply(t, install.launch([], windows=False), remove=True) == "removed"
    assert json.loads(t.path.read_text())["mcpServers"] == {}
