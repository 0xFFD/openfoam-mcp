# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-24

Five new tools, parallel runs that do not lose or ignore data, and many corrections on both OpenFOAM lines.

Upgrading from 0.2.0:
- Run `openfoam-mcp install` again and restart your clients: the server is registered with a safer command now.
- Misspelt or unknown arguments are errors, and entry paths of `get_dict` and `set_dict` have slashes (`SIMPLE/consistent`).
- Some calls are refused that used to go through and lose data or give wrong results; the message says how to go on.
- `foamExec`, `foamJob` and similar wrappers, the option `-case`, and arguments with paths outside the allowed directories are
  refused.
- `OPENFOAM_MCP_NO_SCRIPTS=0` (also `false`, `no`, `off`) allows case scripts now; any value used to forbid them. Use `1` to
  forbid them.
- Clients that approve tools by their hints may ask for `check_mesh`, `render`, `create_case` and `gpu_simulate` now.

### Added
- `validate_case`: checks a case and all its regions before a run: boundary conditions against the mesh (missing patches,
  `empty` and `wedge` rules, wall functions on patches that are no walls, `fixedValue` without a value), missing fields,
  properties files, solver and scheme entries, missing semicolons and braces in fields, `controlDict`, `fvSchemes`,
  `fvSolution` and the properties files, fields left from another mesh, an unset reference pressure, leftovers of an earlier
  stop request. It uses the mesh in `processor*` if that is the newer one; mistakes in fields that the solver does not read
  are warnings.
- `run_sequence`: several applications as one background job with a log and a result per step; it stops at the first failure.
- `geometry_info`: size, likely unit mistakes, open edges, normals, volume, frontal areas and parts of an STL/OBJ, with a
  suggested wind tunnel domain.
- `flow_calculator`: Reynolds number, first cell height for a target y+, layers, inlet turbulence, time step.
- `compare_cases`: the dictionary entries in which two cases differ; numbers that are only written differently are equal.
- `render` and `animate`: `region` for multi-region cases (or `main mesh`), `overlay_patches`, `log_scale`, several
  `iso_value`s; parallel results are drawn without reconstruction, two-dimensional cases along any axis. `render` also has
  `compare_case`/`compare_time`.
- `run(app="restore0Dir")` works on both OpenFOAM lines; `check_mesh` covers all regions of a case.
- `read_postprocessing` takes the name of a function object, also of one in a region, joins the tables of restarts, filters
  rows with `where`, and reads CSV, `fieldMinMax`, nested vectors and openfoam.com's force tables.
- Job reports list the steps of `Allrun` scripts and tell an application that ended with errors in its log from a clean run.
- `field_stats` on decomposed cases.

### Changed
- Parallel runs keep the case and its `processor*` directories in step; edits after the first decomposition used to be
  ignored without a word. Before a run with `np`, edited initial or restart fields are decomposed again and other results in
  `processor*` stay. A new mesh or another `np` leads to a new decomposition if everything has been reconstructed. If
  something would be lost, or a running job uses the directories, nothing is started and the message says how to keep the
  data. `run_sequence` decides this when a parallel step comes up. Files are compared by content, in all subdomains and with
  what they include, so copies of a case and files that were only touched do not count as changed. Zones made on either side
  are taken into account too, and a decomposition of the fields that was interrupted is finished by the next parallel run.
  Fields that a mesher has left behind without the patches it made are passed on again.
- Before `reconstructPar` writes over fields that were edited in the case, and in the advice to run it, the server names them
  and, where it can, gives options that leave them alone (`-newTimes`, `-fields`).
- `reconstructPar` is refused when the case has got another mesh since it was decomposed: openfoam.com's stops with an error,
  openfoam.org's wrote wrong values without one. The message says how to keep the parallel results.
- A `numberOfSubdomains` that was edited after the decomposition is set back to the number of `processor*` directories when a
  program would stop because of it; a note says so.
- `clean_case` compares every field, also those of regions, particle clouds and the initial time, before it deletes
  `processor*` directories.
- `clean_case` also deletes the first time directory if a run has written it and the initial fields are in `0.orig`.
- `set_dict` is all or nothing: if one entry cannot be set or removed, the file stays as it was. Names of entries with a blank
  in them are refused; `endTime b` used to destroy the entry `endTime` and be reported as done.
- All regions of a multi-region case are decomposed and reconstructed, films and pyrolysis regions included, and so is the
  mesh beside them when a mesher or `checkMesh` needs it.
- Fields that do not fit the mesh, because it was made again after them, are refused before anything is divided.
- Clients are registered with the `openfoam-mcp` command instead of `python -m openfoam_mcp`, which could load modules from
  the directory it is started in. Run `openfoam-mcp install` again to get this; it keeps the options and settings you have.
- openfoam.com: `set_dict` refuses files whose meaning it would change because a variable is defined twice, and `get_dict`
  without `expand` those it could only read by running the code in them.
- `read_postprocessing`: a rerun replaces the older data from its first time on, and `warning` names what was left out.
- Helper scripts of OpenFOAM get no arguments with shell characters; `foamCleanPath`, `foamCreateVideo` and
  `foamInfo -browser` are not available.
- Arguments a tool does not know are now an error. They used to be dropped silently, so that a misspelt argument
  looked like a successful edit.
- `read_postprocessing` groups its `stats` by field or patch when the table has a row for each, and says which columns are
  plotted if these are not all.
- Entry paths have slashes on both OpenFOAM lines. With dots (`SIMPLE.consistent`) they are refused, and the message gives the
  right path: openfoam.org added an entry of that name, which no solver reads. Names that have a dot, such as `rho.air`, are
  unaffected.
- `decompose_method` `simple` or `hierarchical` without a fitting `n` is refused, with the entry to add; `decomposePar` used to
  stop at it.
- `post_process` for a time that does not exist is refused with a list of those that do. OpenFOAM took the nearest one.
- `list_postprocessing` lists tables before other files and says what it left out when there are more than 100.
- `create_case` from a case leaves videos behind that `animate` has made there.
- More errors say what to do next: unknown applications, topics, regions and times, a directory given to `read_file`, a case
  without a mesh. The note about results in `processor*` names the commands that merge them.
- `run` refuses to start a second solver in a case that has one running, and a solver whose fields are still in `0.orig`.
- Wrappers that would run any program (`foamExec`, `foamJob`, ...) are no longer accepted as applications.
- Arguments that lead a program out of its case are refused: `-case`, `-roots`, `-hostRoots`, and paths outside the workspace,
  the `--root` directories and the OpenFOAM installation. Use the `case` parameter, or start the server with `--root`.
- In containers the OpenFOAM environment is read once instead of before each command (over a second each).
- `create_case` and `gpu_simulate` carry `destructiveHint` now, because of `overwrite`, and `check_mesh` and `render` are no
  longer marked read-only, as they write a log or a picture.

### Fixed
- Results could be lost: `clean_case` could delete processor meshes that were refined in parallel right after the
  decomposition, `create_case(overwrite=true)` could delete other cases inside the target, and `animate` accepted a path
  as `kind`.
- openfoam.org: a case with an adaptive mesh can be decomposed again at a restart time, and results of a second run can be
  reconstructed: the message says what has to go first. A mesh made again in a time directory is noticed.
- `refineMesh` and `snappyHexMesh` without `-overwrite` put their mesh into a time directory. With openfoam.com, parallel runs
  went on with the mesh from before, and `reconstructPar` filled the new cells with zeros. `reconstructPar` is refused now, and
  so is a parallel run if the new mesh is at a later time than its results.
- A mesh that was made in parallel and put together (`reconstructParMesh`, `reconstructPar -constant`) has its cells in another
  order. Fields of the case that were still in the old one were taken for reconstructed, and `clean_case` could delete the
  only right ones, in `processor*`. `validate_case`, and runs that start from such fields or write them anew, warn about them.
- Pictures of fields that do not fit the mesh, because it was made again after them, failed with a misleading reason.
- `solver_progress` skips logs that cannot be read, for example of another user, instead of failing.
- `processor*` directories are kept while a file of the case's own mesh is incomplete, as after a `reconstructParMesh` that was
  stopped: `clean_case` deleted what was then the only good mesh.
- openfoam.com: `simple` and `hierarchical` were replaced by `scotch` although the entry that `decomposePar` reads had a fitting
  `n`, if there was another `n` at the top level of `decomposeParDict`.
- Links that lead out of a case are no longer followed when files are deleted or written, and files outside the allowed roots
  are not shown through them (`field_stats` and the list of patches still read results and meshes that are linked to another
  disk). Deleting or overwriting a case by the name of a link to it is refused.
- Parallel runs: two calls at once decomposed the same case twice; fields that a mesher had copied to `processor*`
  undivided made the solver stop; parallel `snappyHexMesh` on openfoam.org failed for want of a `distributor`, and solvers
  stopped at one that was made for another `np`; a misspelt `decompose_method` stayed in `decomposeParDict`, where it made the
  next run fail as well.
- `set_dict` with several entries on a running case: the solver took only the first ones, and could stop with an error when it
  read the file half written. All entries now take effect at once.
- openfoam.org: `set_dict` with an entry such as `#includeFunc yPlus` replaced another function object. It adds the line now.
- `stop_job` waited for applications that do not look at `stopAt`, and called them "stopped cleanly".
- A solver that is killed inside an `Allrun` script is reported as stopped, and the job as `completed_with_errors`.
- openfoam.org: cases that only have a `system/controlDict.orig` are found, and can be read, edited and stopped.
- openfoam.org: after an edit with `set_dict` the server lost everything after an `#include`, `#includeEtc` or `#includeFunc`
  (patches in `case_summary`, the end time); it now also warns when OpenFOAM uses another definition of the edited entry.
- `set_dict` refuses a value that goes on after its end (`100; deltaT 0.1`): `foamDictionary` kept the first part and
  dropped the rest, and the edit was reported as done. It also says when openfoam.org 14 ignores `functions` in
  `controlDict` because the case has a `system/functions`.
- openfoam.com: entries with a dot in the name (`rho.air`) and entries inside a top-level pattern can be set and removed.
- The time left was given as 0 when `endTime` comes from an included file; it is left out now.
- `case_summary` showed the background mesh while the one that parallel `snappyHexMesh` made was only in `processor*`.
- `read_postprocessing` put values under the wrong name when a function object had skipped a field it did not find.
- An error that the server did not expect reached the client as "Error executing tool" and nothing else, for example for a
  folder without write permission. It gives the reason now.
- `create_case` with a misspelt tutorial says that there is no such tutorial instead of "Case not found".
- `post_process` in a case whose solver is running did not say that files the solver has written meanwhile may be among those
  it lists.
- `animate` left out the time steps before time 0, such as the negative crank angles of engine cases.
- Jobs: records written by two processes at once overwrote each other, a finished job could stay "running", restarting
  moved a log away from the job it belonged to.
- Logs: openfoam.com warnings hid the time steps after them, times with units, regions, coupled residuals,
  `Initial residual = nan`, the Courant numbers of `rhoCentralFoam`. A solver that was killed is "stopped" everywhere, and an
  adjustable time step that climbs to `maxCo` is not "diverging".
- Dictionaries: names with brackets such as `div(phi,U)`; edits on openfoam.com expanded macros and dropped `#if` blocks;
  every edit rounded all numbers in the file to 6 digits; quoted patterns such as `"(U|k)"` could not be set or removed;
  edits of an `#if` branch that is not in effect now come with a warning.
- `field_stats` shows as many digits as the range needs, and names the regions that have a field when the main mesh does not.
- Renders: colours at the first time step, missing times drawn as another time, fields that exist at some times only,
  file names that collided when several pictures were made at once, streamlines of wedge cases that missed the axis, bodies
  cut off in perspective views, colour ranges and bars whose ends read the same for narrow ranges, such as an absolute
  pressure that varies by a few Pa. The colour range of a video covers all its frames.
- OpenFOAM 14 cannot use a case whose path contains "processor"; that is now said before the case is made.
- GPU wind tunnel: bodies were rolled for wind that was not along x; `scale` for geometry in millimetres.
- `install` keeps the permissions of client configs, follows symlinks, accepts a byte order mark, and goes on with the
  other clients when one config is broken. In Codex' config comments and other servers stay. Of our own entry it keeps what
  you have set (disabled tools, approvals, timeouts, `env`) and, unless new ones are given, server options such as
  `--no-scripts` and `--root`; these used to be dropped without a word.
- `uninstall --dry-run` says what it would remove.
- macOS, and cases on a Windows drive in WSL: particle data computed in parallel counted as not reconstructed for ever, as the
  disk also finds `lagrangian` under the name `Lagrangian`, so that `clean_case` and a new decomposition were refused. Only the
  first `v0.3.0` tag had this; it was replaced on the same day.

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

[Unreleased]: https://github.com/0xFFD/openfoam-mcp/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/0xFFD/openfoam-mcp/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/0xFFD/openfoam-mcp/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/0xFFD/openfoam-mcp/releases/tag/v0.1.0
