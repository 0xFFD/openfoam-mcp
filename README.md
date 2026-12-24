# openfoam-mcp

**An MCP server that lets AI coding agents drive [OpenFOAM](https://openfoam.org) end to end** — clone a tutorial, edit dictionaries, mesh, run solvers in the background, watch convergence, and *look* at the flow — from Claude Code, Codex CLI, Gemini CLI, Cursor, VS Code, Windsurf, Claude Desktop or opencode.

The motorBike tutorial, driven entirely through the server's tools: `create_case → import_file (geometry) → run surfaceFeatures / blockMesh → run snappyHexMesh np=6 → check_mesh → run foamRun np=6 → solver_progress → read_postprocessing (forceCoeffs) → render`.

| Surface pressure (`mode="patches"`) | Wake slice (`focus="motorBikeGroup"`) |
|---|---|
| ![surface pressure](https://raw.githubusercontent.com/0xFFD/openfoam-mcp/main/docs/images/motorbike-surface-pressure.png) | ![velocity slice](https://raw.githubusercontent.com/0xFFD/openfoam-mcp/main/docs/images/motorbike-velocity-slice.png) |
| **Drag/lift history** (`read_postprocessing(plot=True)`): Cd = 0.4007 ± 0.0003 over the last 10 % | **pitzDaily recirculation** (`mode="streamlines"`) |
| ![force coefficients](https://raw.githubusercontent.com/0xFFD/openfoam-mcp/main/docs/images/motorbike-force-coefficients.png) | ![streamlines](https://raw.githubusercontent.com/0xFFD/openfoam-mcp/main/docs/images/pitzdaily-streamlines.png) |

## Why another OpenFOAM MCP?

Existing servers wrap a handful of hard-coded scenarios. This one exposes **general, composable primitives** and lets the model do the engineering, with guard-rails that make long-running CFD practical from a chat:

| | openfoam-mcp |
|---|---|
| Works with any case | Clone any of the ~260 tutorials (or your own case) and edit it; no canned geometries |
| OpenFOAM versions | openfoam.org 11+ (`foamRun`, modular solvers) **and** openfoam.com/ESI (`simpleFoam`…); on Linux, macOS, WSL or in Docker |
| Long runs | Detached jobs that **survive client/server restarts**; live progress, ETA, graceful *write-and-stop* |
| Convergence intelligence | Incremental log parsing: residual trends, Courant, continuity, *converged / diverging / failed / crashed* verdicts, plateau detection, ETA, extracted FOAM FATAL ERROR blocks |
| Sees the flow | Headless ParaView renders (slices, patches, streamlines, iso-surfaces such as Q-criterion, mesh) framed on any patch, two cases or times side by side on one colour scale, plus residual/force plots — returned as **images** |
| Catches mistakes early | `validate_case` checks boundary conditions against the mesh, missing fields, solvers and schemes in a second, before a run fails; `geometry_info` finds millimetre/metre mix-ups and leaks in an STL; `flow_calculator` turns speed and size into y+, layer and inlet turbulence values |
| Safe edits | Dictionary edits go through OpenFOAM's own `foamDictionary`, without rounding the other numbers in the file; edits during a run reach the solver as one change (works around `fileModificationSkew`) |
| Parallel | `np=N` decomposes automatically (respecting the case's `decomposeParDict`), then meshing, solving, `checkMesh` and post-processing run under MPI. Edits of the case are passed on to the subdomains, and before a new decomposition would throw away results that exist only there, nothing is started and you are told how to keep them |
| Results | Field statistics straight from ASCII **or binary** field files; postProcessing tables with text and vector columns |
| Discoverability | `foam_reference` lists valid BCs, models, function objects, solvers via `foamToC`; `list_tutorials(contains=…)` finds working examples of any keyword |
| Every client | `openfoam-mcp install` configures Claude Code, Codex, Gemini CLI, Cursor, VS Code, Windsurf, Claude Desktop and opencode — including **Windows clients talking to OpenFOAM in WSL** |
| Token-frugal | Compact JSON, elided field lists, sampled tables, grouped outputs; 32 tools |

## Install

Requirements: Python ≥ 3.10 and OpenFOAM reachable in one of the ways below. Optional: ParaView with Python for images, OpenMPI for parallel runs.

```bash
uv tool install git+https://github.com/0xFFD/openfoam-mcp     # or: pipx install git+https://…
openfoam-mcp doctor        # checks OpenFOAM, MPI, ParaView, workspace
openfoam-mcp install       # registers the server with every MCP client it finds
```

To upgrade, run `uv tool upgrade openfoam-mcp` (or `pipx upgrade openfoam-mcp`), then `openfoam-mcp install` again, and restart your clients. [CHANGELOG.md](https://github.com/0xFFD/openfoam-mcp/blob/main/CHANGELOG.md) lists what behaves differently.

### Platforms

The server runs on the machine (or VM) that can launch OpenFOAM, and finds it automatically:

| Platform | How OpenFOAM is reached | Notes |
|---|---|---|
| **Linux** (native) | `etc/bashrc` of distro packages (`/opt/openfoamNN`, `/usr/lib/openfoam/openfoamNNNN`) or source builds (`~/OpenFOAM/OpenFOAM-*`), or an already-sourced shell | ParaView: `sudo apt install paraview python3-paraview` or a Kitware tarball in `/opt`; add `xvfb` on headless servers |
| **macOS** (native) | [OpenFOAM.app](https://github.com/gerlero/openfoam-app) (`brew install gerlero/openfoam/openfoam`, openfoam.com builds) through its `openfoam` launcher, or source builds | ParaView: the official `ParaView-*.app` is picked up automatically |
| **macOS / any OS** (container) | `--container-image IMAGE` starts a Docker/Podman container with the workspace bind-mounted at the same path; `--container NAME` reuses one | The way to run openfoam.org releases on a Mac. Tutorials are mirrored to `~/.cache/openfoam-mcp` once; ParaView runs on the host |
| **Windows** | Install inside WSL2; `install` configures Windows-side clients to launch it through `wsl.exe` | Native Windows OpenFOAM builds are not supported |

```bash
# macOS with OpenFOAM.app
brew install gerlero/openfoam/openfoam && openfoam-mcp doctor

# any OS with Docker (example images: opencfd/openfoam-default for openfoam.com,
# or an openfoam.org image); bake the choice into every client config:
openfoam-mcp install --container-image opencfd/openfoam-default
```

`install` detects clients on the Linux side **and**, when run in WSL, on the Windows side (launching the server via `wsl.exe -d <distro> --exec …`). Restrict it with `--client codex,claude-code`, preview with `--dry-run`, undo with `openfoam-mcp uninstall` (`--dry-run` works there too). Every modified config gets a one-time `.bak-openfoam-mcp` backup. Running `install` again updates the entry and keeps what you have set in it, server options such as `--no-scripts` included. If you give any server option, though, all the earlier ones are replaced, so repeat those you want to keep (`install` prints what it has dropped).

<details>
<summary>Manual configuration</summary>

`openfoam-mcp config` prints a snippet for each client (`--windows` for Windows clients using WSL). Examples:

**Codex CLI** — `~/.codex/config.toml`
```toml
[mcp_servers.openfoam]
command = "wsl.exe"   # or the path of openfoam-mcp when Codex runs inside Linux
args = ["-d", "Ubuntu-22.04", "--exec", "/home/me/.local/share/uv/tools/openfoam-mcp/bin/openfoam-mcp", "serve"]
startup_timeout_sec = 30
tool_timeout_sec = 600
```

**Claude Code**
```bash
claude mcp add --scope user openfoam -- wsl.exe -d Ubuntu-22.04 --exec /home/me/.local/share/uv/tools/openfoam-mcp/bin/openfoam-mcp serve
```

**Cursor / Gemini CLI / Windsurf / Claude Desktop** — `mcpServers` JSON
```json
{ "mcpServers": { "openfoam": { "command": "wsl.exe", "args": ["-d", "Ubuntu-22.04", "--exec", "/home/me/…/openfoam-mcp", "serve"] } } }
```
</details>

## Tools

| Area | Tools |
|---|---|
| Environment | `foam_info`, `foam_reference` (BCs, models, function objects, solvers, app help) |
| Preparation | `geometry_info` (size, units, leaks, frontal area, suggested wind tunnel), `flow_calculator` (Reynolds number, first cell height, boundary layers, inlet turbulence, time step) |
| Cases | `list_tutorials`, `create_case`, `list_cases`, `case_summary`, `validate_case` (mistakes that would stop the solver), `compare_cases` (which settings differ), `clean_case`, `delete_case` |
| Files & dictionaries | `list_files`, `read_file`, `write_file`, `import_file` (geometry, resources), `get_dict`, `set_dict` (entry paths with slashes, e.g. `SIMPLE/consistent`) |
| Running | `run` (any OpenFOAM app or `Allrun`, `np` for MPI), `run_sequence` (several applications as one job that stops at the first failure), `job_status`, `stop_job`, `read_log`, `solver_progress` (+ residual plot) |
| Mesh | `check_mesh` (structured stats, failed checks, advice, every region) |
| Results | `post_process`, `list_postprocessing`, `read_postprocessing` (+ plot), `field_stats`, `render` |
| Videos & GPU | `animate` (MP4/GIF from any transient run), `gpu_simulate` (GPU wind tunnel on any STL, see below) |

Typical loop the agent follows: `list_tutorials → create_case → case_summary → set_dict → run blockMesh/snappyHexMesh → check_mesh → validate_case → run solver → solver_progress → render / post_process`.

### `render` modes
`auto` (whole 2-D domain, mid-plane slice in 3-D) · `slice` · `surface` · `patches` (e.g. pressure on a body) · `mesh` · `contour` (iso-surface, e.g. Q-criterion after `post_process("Q")`) · `streamlines` — with camera presets, `focus` on a patch or group, zoom, component, colour range, logarithmic scale and colormap.

- Results that were computed in parallel are read from the `processor*` directories when those are newer; there is no need to reconstruct first, except for collated files (`processorsN/`), which need `reconstructPar`. A `note` says when results of an earlier run lie around.
- `compare_case` / `compare_time` draw two pictures one above the other with the same view and colour range.
- `overlay_patches` draws a body or walls in plain grey as well, behind slices, streamlines and iso-surfaces; `region` picks one region of a conjugate heat transfer case, or `main mesh`.
- ParaView 5.10 and older cannot read the hand-written `0/` files of openfoam.org 14 (named units such as `[velocity]`); times the solver has written are fine.

### Parallel runs

`run(..., np=N)` keeps the case and its `processor*` directories in step, on both OpenFOAM lines:

- An edited initial field, a new mesh or another `np` leads to a new decomposition, or to one of the fields only. OpenFOAM itself would go on with the old copy without a word.
- If that would lose results, or a mesh that a solver is to use, and these exist only in `processor*`, nothing is started or deleted, and the message names the commands that keep them. The same holds for `clean_case`, which deletes such data only with `discard_processor_data=true`.
- Two things do replace what is in `processor*`: a mesher that is run again with the same `np` on a new base mesh (`blockMesh`, then `snappyHexMesh` once more), as it is about to make that mesh anew, and `decomposePar` with `-force`, which is carried out as given.
- `reconstructPar` is refused where it would write values into the wrong cells, for example after the case has got another mesh.
- `validate_case` and `run` warn about initial fields that were written before a mesh made in parallel was put together, as that numbers the cells anew.

What was changed last is partly judged by the times of the files. Copy cases with `create_case` or `cp -a`; a plain `cp -r` loses these times. If the clock is set back during a run, as WSL2 may do by a second or two, a warning or refusal can come once too often; trying again helps.

### GPU wind tunnel (optional)

`gpu_simulate` runs a transient lattice Boltzmann simulation ([XLB](https://github.com/Autodesk/XLB), Apache-2.0) on an NVIDIA GPU around any STL/OBJ, renders every frame on the GPU (a glowing vorticity "smoke" view and a velocity slice) and encodes MP4 videos. It is built for what OpenFOAM on a CPU is slow at: watching unsteady wakes and vortex shedding, in minutes.

```bash
openfoam-mcp gpu-setup      # one-time: dedicated env with XLB, JAX (CUDA 12) and NVIDIA Warp
```

Then ask your agent something like *"put drone.stl in a 15 m/s wind on the GPU and make a video"*. The grid is sized automatically to the free GPU memory (about 18 M cells on a 6 GB card), and `animate` turns frames into MP4 or GIF.

Honest limits:
- **Forces are indicative.** The force *calculation* is verified: on the same simulation it agrees within 2-3 % with an independent control-volume momentum balance. The simulated *flow* is the approximation: the tunnel walls are no-slip (XLB 0.3.1's far-field conditions were not stable), so blockage raises drag (every run reports its `blockage_ratio`), and thin parts such as rotor blades become blunter on the grid. For NASA's Ingenuity the GPU run gave about 21 N of drag where OpenFOAM gave 4.8 N.
- **The simulated Reynolds number is capped.** Stability needs a cell Reynolds number of about 100 or less, so a drone at Re 10^5-10^6 is simulated at Re of a few thousand to ten thousand (reported as `reynolds_simulated` next to `reynolds_physical`). Wakes look right qualitatively; use the OpenFOAM tools for engineering numbers.
- NVIDIA only (CUDA on Linux or WSL2). `gpu-setup` pins Warp 1.8.1 and JAX 0.10.2: newer Warp versions silently mis-voxelize STL bodies with XLB 0.3.1.
- The stability cap (`max_cell_reynolds`, default 100) comes from tests on spheres, boxes and Ingenuity; lower it if a run diverges.
- `mode="fast"` (D3Q19 + Smagorinsky) is about 2x faster. The GPU tests run the default mode only, with wind along `+x` and, with `ground=True`, along `-y`. `animate` loads a time-dependent OpenFOAM case into ParaView once and draws all frames with one colour range.

### Tested with

- OpenFOAM 14 (openfoam.org) on Ubuntu 22.04 / WSL2: pitzDaily (2-D, serial and parallel), motorBike (3-D, `snappyHexMesh` and solver on 6 MPI ranks, 355 k cells), damBreak with a fixed and an adaptive mesh, and multi-region heat transfer.
- OpenFOAM v2512 (openfoam.com) on Ubuntu 22.04 / WSL2: pitzDaily, damBreak with a fixed and an adaptive mesh, multi-region heat transfer, a wall film and a parallel snappyHexMesh case.
- The workflow tests (`tests/test_workflows.py`) run on both. `validate_case` was also run on the 825 cases among the tutorials of the two.
- ParaView 5.10.
- Clients: Claude Code (agent session through `wsl.exe`) and Codex CLI (configuration and health check).
- GPU engine: NVIDIA RTX 2060 (6 GB) under WSL2: sphere, floor-mounted bar with wind from -y, and Ingenuity (18.9 M cells, 18 min).
- Python 3.10 and 3.13.
- Not yet verified on real hardware: macOS (OpenFOAM.app), Docker/Podman — reports welcome.

## Configuration

| Flag | Env var | Default |
|---|---|---|
| `--workspace DIR` | `OPENFOAM_MCP_WORKSPACE` | `~/openfoam-mcp/cases` |
| `--root DIR` (repeatable) | `OPENFOAM_MCP_ROOTS` | — extra directories tools may access |
| `--bashrc FILE` | `OPENFOAM_MCP_BASHRC` | auto-detected (`/opt/openfoam*`, `/usr/lib/openfoam/*`, `~/OpenFOAM/*`) |
| `--launcher EXE` | `OPENFOAM_MCP_LAUNCHER` | auto-detected (`openfoam` from Homebrew / OpenFOAM.app, `/usr/bin/openfoamNNNN`) |
| `--container-image IMAGE` | `OPENFOAM_MCP_CONTAINER_IMAGE` | — run OpenFOAM in a container started from IMAGE |
| `--container NAME` | `OPENFOAM_MCP_CONTAINER` | — use an existing container (must mount the workspace at the same path) |
| `--container-cli EXE` | `OPENFOAM_MCP_CONTAINER_CLI` | `docker`, else `podman` |
| `--paraview-python EXE` | `OPENFOAM_MCP_PARAVIEW_PYTHON` | auto-detected (`pvpython`, system `python3`) |
| `--gpu-python EXE` | `OPENFOAM_MCP_GPU_PYTHON` | the `gpu-setup` environment, else the server's Python |
| `--no-scripts` | `OPENFOAM_MCP_NO_SCRIPTS` | scripts allowed |
| `--wait-seconds N` | `OPENFOAM_MCP_WAIT_SECONDS` | 45 — how long `run`, `run_sequence` and `gpu_simulate` wait before returning a job id (`check_mesh` and `post_process` wait 120 s unless the call gives `wait_seconds`) |
| `serve --transport http --port 8765` | | stdio |

## Safety model

- File access is confined to the workspace (plus `--root` directories); `..` and absolute-path escapes are rejected.
- `run` only executes OpenFOAM applications from the installation's bin directories, or case-local `All*` scripts. There is no general shell tool: wrappers that would start any program (`foamExec`, `foamJob`, …) are refused, and so are arguments from which OpenFOAM's helper scripts could run a shell command.
- Links inside a case are never followed when something is deleted, and a case that holds other cases is not overwritten or deleted. The tools that show or write files (`read_file`, `list_files`, `write_file`, `import_file`, `read_log`, `read_postprocessing`, `case_summary`, `validate_case`, `compare_cases`, …) do not follow links that lead out of the workspace and the `--root` directories. `field_stats`, the pictures and the list of a mesh's patches do, so meshes and results may lie on another disk, and so does OpenFOAM itself.
- **This is not a sandbox.** Case scripts can run anything, and so can OpenFOAM itself: `#codeStream`, `#calc` and coded boundary conditions compile and run C++ from a dictionary. `--no-scripts` only stops the scripts, not code in dictionaries. Review cases from untrusted sources, and run the server under a dedicated user or container if you need isolation.
- Tools carry MCP annotations so clients can auto-approve reads (`readOnlyHint`) and confirm deletions. `get_dict` is among the reads, but with `expand=true` it runs the `#calc` and `#codeStream` code of the file, unless the server was started with `--no-scripts`. `destructiveHint` marks the tools that delete whole cases, results or runs (`clean_case`, `delete_case`, `create_case` and `gpu_simulate` because of `overwrite`, `stop_job`). Editing files and running applications is not marked.
- Arguments a tool does not know are an error instead of being ignored.

## Development

```bash
git clone https://github.com/0xFFD/openfoam-mcp && cd openfoam-mcp
uv sync
uv run pytest            # unit tests run anywhere; integration tests run when OpenFOAM is found
OPENFOAM_MCP_TEST_BASHRC=/usr/lib/openfoam/openfoam2512/etc/bashrc uv run pytest tests/test_workflows.py   # with another installation
uv run ruff check src tests
uv run openfoam-mcp serve --workspace /tmp/ws   # or point an MCP inspector at it
```

CI runs the unit tests on Linux and macOS. Container mode is tested with a stand-in `docker` executable (see `tests/test_backends.py`) that runs the real pitzDaily case through the container code path; reports from real Docker/Podman and OpenFOAM.app setups are very welcome.

Project layout: `server.py` (tool definitions) · `foam.py` (installation discovery; native, launcher and container runners; app allow-list) · `jobs.py` (persistent background jobs) · `logs.py` (incremental solver-log parser and convergence verdicts) · `mesh.py` · `fields.py` · `postproc.py` · `dictparse.py` (fast read-only dictionary parser) · `parallel.py` (keeps a case and its `processor*` directories in step) · `validate.py`, `compare.py`, `geometry.py`, `flowcalc.py` (one tool each) · `_sequence.py` (worker of `run_sequence`) · `render.py` + `_pv_render.py` (ParaView) · `gpu.py` + `_gpu_lbm.py` (GPU engine, video encoding) · `install.py` (client configuration).

[![M8ven Verified](https://m8ven.ai/badge/mcp/0xffd/openfoam-mcp?variant=verified)](https://m8ven.ai/mcp/0xffd/openfoam-mcp?s=readme)

## License

MIT. OpenFOAM is a registered trademark of OpenCFD Ltd; this project is not affiliated with or endorsed by OpenCFD or the OpenFOAM Foundation.
