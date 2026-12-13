# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-13

### Added
- `gpu_simulate`: transient GPU wind tunnel (XLB lattice Boltzmann on NVIDIA GPUs) around any STL/OBJ,
  with on-GPU rendering of a vorticity "smoke" view and a velocity slice, MP4 videos, indicative forces,
  and automatic grid sizing to free GPU memory. The force calculation agrees within 2-3 % with an
  independent control-volume momentum balance on the same simulation; the forces themselves are indicative
  (no-slip tunnel walls, capped simulated Reynolds number).
- `animate`: MP4/GIF from GPU-case frames or from every saved time step of a transient OpenFOAM case,
  returned with a contact sheet so agents can see the motion.
- `openfoam-mcp gpu-setup`: builds the GPU environment with versions validated together (XLB 0.3.1,
  Warp 1.8.1, JAX CUDA 12); `doctor` and `foam_info` report GPU status.
- `render(view=[dx, dy, dz])` places the camera along any direction, e.g. to look at the upstream side.

### Fixed
- OpenFOAM's `etc/bashrc` is now sourced without positional arguments. It used to see the server's own
  arguments, which openfoam.com's `etc/config.sh/setup` evaluates as settings and files to source: the bashrc's
  own path among them made it source itself until bash crashed, so auto-detection and `--bashrc` failed with
  "WM_PROJECT_DIR unset" (exit 139). In container mode a command's own arguments no longer reach the bashrc
  either ([#1](https://github.com/0xFFD/openfoam-mcp/issues/1)).
- Successful openfoam.com runs are no longer reported as `crashed`: the log header line "trapFpe: Floating point
  exception trapping enabled (FOAM_SIGFPE)." was taken for a floating point exception ([#1](https://github.com/0xFFD/openfoam-mcp/issues/1)).
- `clean_case` no longer deletes `processor*` directories that hold a mesh or results that were never
  reconstructed (e.g. after parallel `snappyHexMesh`); pass `discard_processor_data=true` to override.
- Job reports warn when an application only prints a "superseded" or "deprecated" notice and exits
  successfully (e.g. `reconstructParMesh` in openfoam.org 12+), instead of reporting plain success.

## [0.1.0] - 2026-10-06

First public release.

### Added
- 24 MCP tools covering the whole CFD loop: tutorials and case management, dictionary
  reading/editing through `foamDictionary`, meshing and `checkMesh` analysis, background solver
  jobs, convergence monitoring, post-processing, field statistics and ParaView rendering.
- Persistent background jobs that survive client/server restarts, with graceful
  write-and-stop and live edits made visible to running solvers.
- Incremental solver-log parser with converged / diverging / failed / crashed verdicts.
- Automatic decomposition and MPI execution for `np > 1`.
- Support for openfoam.org (11+, `foamRun`) and openfoam.com (ESI) installations.
- Backends: native Linux and macOS installations, openfoam.com launchers (e.g. OpenFOAM.app on
  macOS) and Docker/Podman containers.
- `openfoam-mcp install` for Claude Code, Codex CLI, Gemini CLI, Cursor, VS Code, Windsurf,
  Claude Desktop and opencode, including Windows clients reaching OpenFOAM in WSL.
- `openfoam-mcp doctor` environment diagnostics.
- `import_file` for geometry (STL/OBJ) and `$FOAM_TUTORIALS/resources`, including Windows paths under WSL.
- Rendering `focus` on a patch or group; Q-criterion and other iso-surfaces.
- Field statistics from binary as well as ASCII field files.
- Steady-state plateau detection in convergence reports.
- Parallel `checkMesh` and post-processing on decomposed cases; `-copyZero` decomposition before
  parallel meshing; automatic fallback to scotch when a simple/hierarchical split does not match `np`.

[Unreleased]: https://github.com/0xFFD/openfoam-mcp/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/0xFFD/openfoam-mcp/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/0xFFD/openfoam-mcp/releases/tag/v0.1.0
