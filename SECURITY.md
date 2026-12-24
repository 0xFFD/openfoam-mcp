# Security policy

## Model

openfoam-mcp lets an AI agent operate OpenFOAM on your machine. It confines file access to the
workspace and explicitly allowed roots and only runs OpenFOAM applications or case `All*` scripts,
but it is **not a sandbox**: case scripts and OpenFOAM features such as `#codeStream` and coded
boundary conditions execute arbitrary code by design.

Programs that would start any other program (`foamExec`, `foamJob`, ...) are refused, and the server does not write or delete
files through links that lead out of a case. Version 0.2.0 and older ran such programs, even with `--no-scripts`. Their
`write_file` and `set_dict` refused links that lead out of a case, but `import_file` and `clean_case(keep_mesh=false)` followed
them, and `delete_case` with the name of a link deleted the case it leads to. Please upgrade.

Recommendations:

- Review cases from untrusted sources before running anything in them, including `blockMesh` or `checkMesh`: a dictionary
  can hold code that OpenFOAM compiles and runs. `get_dict(expand=true)`, and on openfoam.org `set_dict` in files with `#if`
  blocks or repeated entries, can run it too, unless `--no-scripts` is set. Apart from that, `--no-scripts` stops `All*`
  scripts, not such code. To look at a file, use `read_file`. OpenFOAM also follows links in a case, wherever they lead.
- Use the container backend (`--container-image`) or a dedicated user account for isolation.
- Keep the workspace separate from personal data; do not add broad `--root` directories.

## Reporting a vulnerability

Please report security issues privately via GitHub's "Report a vulnerability" (Security
Advisories) on the repository rather than in public issues. Include steps to reproduce and the
affected version. We aim to respond within a week.
