# Contributing

Thanks for helping! Bug reports from real setups (macOS, Docker/Podman, openfoam.com builds,
clusters) are especially valuable — please include the output of `openfoam-mcp doctor`.

## Development setup

```bash
git clone https://github.com/0xFFD/openfoam-mcp && cd openfoam-mcp
uv sync                     # creates .venv with dev dependencies
uv run pytest               # unit tests everywhere; integration tests when OpenFOAM is installed
uv run ruff check src tests
```

`tests/test_workflows.py` runs real cases and is meant to pass on both OpenFOAM lines. Choose another installation than the
one that is found with `OPENFOAM_MCP_TEST_BASHRC`:

```bash
OPENFOAM_MCP_TEST_BASHRC=/usr/lib/openfoam/openfoam2512/etc/bashrc uv run pytest tests/test_workflows.py
```

CI has neither OpenFOAM nor ParaView and runs Python 3.10 and 3.13 on Linux and macOS, so whatever can be tested with made-up
files should have a unit test as well.

Run the server against a scratch workspace while developing:

```bash
uv run openfoam-mcp serve --workspace /tmp/ofmcp-dev
npx @modelcontextprotocol/inspector uv run openfoam-mcp serve --workspace /tmp/ofmcp-dev
```

## Guidelines

- Keep tools general-purpose: prefer improving a primitive over adding a scenario-specific tool.
- Tool output is read by language models: keep it compact, structured and actionable
  (verdicts and advice beat raw dumps).
- Never shell out with user-controlled strings; applications go through `FoamEnv.resolve_app`
  and paths through `paths.resolve_case` / `paths.case_file`.
- Add a test for every parser change, ideally using real OpenFOAM output in `tests/data/`.
- Integration tests must skip cleanly when OpenFOAM is not installed.
- openfoam.org and openfoam.com differ in many details (names of programs and files, order of entries, what a program does
  without an option). Check a change on both, or say in the pull request which one you could not try.
- Never delete or overwrite the only copy of a mesh or of results. Refuse, and let the message say how to go on.
- Describe what users will notice in `CHANGELOG.md` under "Unreleased".
