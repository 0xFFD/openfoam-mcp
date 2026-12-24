"""Pre-flight checks of a case: the mistakes that make a solver stop in its first seconds, found without running it.

Every error mirrors something OpenFOAM itself enforces when it starts; what may be harmless is a warning. When a file uses
directives this fast parser does not expand (#include, macros), checks that depend on the missing part are skipped
rather than guessed.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import dictparse, fields, logs, mesh, parallel

# Patch types that force the type of the patch field.
_CONSTRAINTS = {
    "empty", "wedge", "symmetry", "symmetryPlane", "cyclic", "cyclicAMI", "cyclicACMI", "cyclicSlip", "cyclicPeriodicAMI",
    "nonConformalCyclic", "nonConformalError", "nonConformalProcessorCyclic", "processor", "processorCyclic", "internal",
}
# Constraint types whose patch field may legitimately be of another type (e.g. jump conditions on cyclics).
_LOOSE = {t for t in _CONSTRAINTS if t.lower().startswith(("cyclic", "nonconformal", "processor", "internal"))}
_TURBULENCE = {
    "k": {"k", "epsilon", "omega", "nut"},
    "kEpsilon": {"k", "epsilon", "nut"}, "realizableKE": {"k", "epsilon", "nut"}, "RNGkEpsilon": {"k", "epsilon", "nut"},
    "LaunderSharmaKE": {"k", "epsilon", "nut"}, "buoyantKEpsilon": {"k", "epsilon", "nut"}, "LamBremhorstKE": {"k", "epsilon", "nut"},
    "kOmega": {"k", "omega", "nut"}, "kOmega2006": {"k", "omega", "nut"}, "kOmegaSST": {"k", "omega", "nut"},
    "kOmegaSSTSAS": {"k", "omega", "nut"}, "kOmegaSSTDES": {"k", "omega", "nut"}, "kOmegaSSTLM": {"k", "omega", "nut", "gammaInt", "ReThetat"},
    "SpalartAllmaras": {"nuTilda", "nut"}, "SpalartAllmarasDES": {"nuTilda", "nut"}, "SpalartAllmarasDDES": {"nuTilda", "nut"},
    "SpalartAllmarasIDDES": {"nuTilda", "nut"}, "kEqn": {"k", "nut"}, "dynamicKEqn": {"k", "nut"}, "WALE": {"nut"}, "Smagorinsky": {"nut"},
}
_TURBULENCE_FILES = (["momentumTransport", "turbulenceProperties"], ["turbulenceProperties"])  # openfoam.org, openfoam.com
# Fields that solvers read, but for those that _unread() excludes. Cases often carry others (left over, or for a function object).
_READ = {"U", "p", "p_rgh", "T", "k", "epsilon", "omega", "nut", "nuTilda", "alphat"}
# Solvers with a pressure equation and a run-time selected turbulence model; for others neither is certain.
_PRESSURE_BASED = {
    "incompressibleFluid", "incompressibleDenseParticleFluid", "incompressibleDriftFlux", "incompressibleVoF", "incompressibleMultiphaseVoF",
    "compressibleVoF", "compressibleMultiphaseVoF", "fluid", "isothermalFluid", "multicomponentFluid", "XiFluid",
    "simpleFoam", "pimpleFoam", "pisoFoam", "SRFSimpleFoam", "SRFPimpleFoam", "porousSimpleFoam", "overSimpleFoam", "overPimpleDyMFoam",
    "interFoam", "interIsoFoam", "interMixingFoam", "compressibleInterFoam", "multiphaseInterFoam", "rhoSimpleFoam", "rhoPimpleFoam",
    "rhoPorousSimpleFoam", "buoyantSimpleFoam", "buoyantPimpleFoam", "buoyantBoussinesqSimpleFoam", "buoyantBoussinesqPimpleFoam",
    "buoyantFoam", "reactingFoam", "rhoReactingFoam", "fireFoam", "cavitatingFoam",
}
# Those among them whose pressure needs a reference value when no boundary condition fixes it.
_CONSTANT_DENSITY = {
    s for s in _PRESSURE_BASED
    if s.startswith(("incompressible", "SRF", "over", "inter", "buoyantBoussinesq")) or s in ("simpleFoam", "pimpleFoam", "pisoFoam", "porousSimpleFoam", "multiphaseInterFoam")
}
# Two phases: they solve for p_rgh and convect U with rhoPhi instead of phi.
_TWO_PHASE = {s for s in _PRESSURE_BASED if re.search("VoF|[iI]nter|DriftFlux", s)}
# Those that always solve for p_rgh (and do not read p when the density is constant), and those that do if the case has it.
_P_RGH = _TWO_PHASE | {s for s in _PRESSURE_BASED if s.startswith(("buoyant", "fireFoam"))}
_P_RGH_IF_ANY = {"fluid", "isothermalFluid", "multicomponentFluid", "XiFluid"}
_ENERGY = {
    s for s in _PRESSURE_BASED
    if s.startswith(("compressible", "rho", "buoyant", "react", "fire")) or s in ("fluid", "isothermalFluid", "multicomponentFluid", "XiFluid")
}
# Energy equations for h or e, which take the turbulent part of the conductivity from alphat; the others solve for T, or for none.
_ENTHALPY = {s for s in _ENERGY - _TWO_PHASE - {"XiFluid", "isothermalFluid"} if "Boussinesq" not in s}
# The term of the viscous stress that openfoam.com looks up in divSchemes, for the eddy viscosity models of _TURBULENCE.
_STRESS = {
    **dict.fromkeys(("simpleFoam", "pisoFoam", "pimpleFoam"), "div((nuEff*dev2(T(grad(U)))))"),
    **dict.fromkeys(("rhoSimpleFoam", "rhoPimpleFoam", "buoyantSimpleFoam", "buoyantPimpleFoam"), "div(((rho*nuEff)*dev2(T(grad(U)))))"),
}
_OFF = ("no", "off", "false")
_NOT_READ = (".orig", ".gz", ".template", ".bak", ".old", ".save")
# The velocity, where it is not U; its name depends on the case with a dense particle phase.
_VELOCITY = {"SRFSimpleFoam": "Urel", "SRFPimpleFoam": "Urel", "incompressibleDenseParticleFluid": None}
_NO_REFERENCE = {"zeroGradient", "fixedFluxPressure", "fixedFluxExtrapolatedPressure", "slip", *_CONSTRAINTS}


def _keys(d) -> list[str]:
    return [k for k in d if not k.startswith("#")] if isinstance(d, dict) else []


def _directives(d) -> list[str]:
    return [k for k in d if k.startswith("#")] if isinstance(d, dict) else []


def _open(d) -> bool:
    """Whether a dictionary holds entries this parser cannot see (includes and macros)."""
    return isinstance(d, dict) and any(k.startswith(("#include", "$", "#if", "#calc", "#code")) for k in d)


def _is(v, *words: str) -> bool:
    return dictparse.first_word(v) in words


def _file(path: Path, org: bool) -> Path | None:
    """What OpenFOAM reads under this name: also `X.gz` and, on openfoam.org, `X.orig`."""
    return next((p for s in ("", ".gz", *([".orig"] if org else [])) if (p := path.with_name(path.name + s)).is_file()), None)


def _number(v) -> float | None:
    try:
        return float(dictparse.first_word(v) or "")
    except ValueError:
        return None


class _Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checked: list[str] = []
        self.skipped: list[str] = []


def _unread(solver: str | None, turbulence: set[str] | None) -> set[str]:
    """Fields among _READ that this solver, with the fields its turbulence model needs, is known not to open."""
    out = {"k", "epsilon", "omega", "nut", "nuTilda"} - turbulence if turbulence is not None else set()
    if solver in _CONSTANT_DENSITY - _ENERGY:
        out |= {"T", "alphat"}
    if solver in ("XiFluid", "compressibleVoF", "compressibleMultiphaseVoF") or (solver in _ENTHALPY and turbulence == set()):
        out.add("alphat")
    if solver in _PRESSURE_BASED - _P_RGH - _P_RGH_IF_ANY:
        out.add("p_rgh")
    if solver in _P_RGH & _CONSTANT_DENSITY:
        out.add("p")
    return out


def _reads(case: Path, sub: str, solver: str | None, line: str | None) -> set[str]:
    """Fields that are read at the start, but for those of the phases."""
    return _READ - _unread(solver, _turbulence(case, sub, line)[2]) | _transported(case, line == "org")


def is_read(case: Path, file: str, control: dict, line: str | None) -> bool:
    """Whether a field, given by its path in the time directory, is read at the start, as far as that is known."""
    region, name = Path(file).parent.as_posix().strip("."), Path(file).name
    solvers = control.get("regionSolvers") if isinstance(control.get("regionSolvers"), dict) else {}
    solver = dictparse.first_word(solvers.get(region)) if region else dictparse.first_word(control.get("solver")) or dictparse.first_word(control.get("application"))
    return name in _reads(case, f"{region}/" if region else "", solver, line) or (name.startswith("alpha") and name != "alphat")


def _transported(case: Path, org: bool) -> set[str]:
    """Fields that function objects solve for. They are read at the start, as those of the solver are."""
    out = set()
    for name in ("controlDict", "functions", "scalarTransport"):  # the last one by #include or #includeFunc
        d = dictparse.read(p) if (p := _file(case / "system" / name, org)) else {}
        for key, spec in [*d.items(), *(d["functions"].items() if isinstance(d.get("functions"), dict) else ())]:
            if isinstance(spec, dict):
                kind = dictparse.first_word(spec.get("type")) or ""
                if kind.lower().endswith(("scalartransport", "energytransport")) and not _is(spec.get("enabled"), *_OFF):
                    out.add(dictparse.first_word(spec.get("field")) or ("T" if kind == "energyTransport" else "s"))
            elif key == "field":
                out.add(dictparse.first_word(spec))
            elif m := re.match(r"#includeFunc\s+\w*[sS]calarTransport\b(?:\((?:.*\bfield\s*=)?\s*([\w.:]+)\s*[,)])?", key):
                out.add(m[1] or "s")
    return out


def _unfinished(before: str, last: str) -> bool:
    """Whether the last of these two tokens ends an entry that needs a semicolon: `value $x`, but not `$x` in place of a keyword."""
    return last not in ("{", "}", ";") and last[0] not in "\0#" and (last[0] != "$" or (before not in ("{", "}", ";") and before[0] not in "\0#$"))


def _check_syntax(r: _Report, rel: str, path: Path, wrong: list[str], line: str | None) -> None:
    """Slips that this module's parser reads over, but not OpenFOAM."""
    text = path.read_bytes() if path.suffix != ".gz" and path.stat().st_size < 1_000_000 else b""
    if re.search(rb"format\s+binary", text[:4000]):
        return
    words = text.decode(errors="replace")
    scan = [*dictparse._scan(words)]
    tokens = [t for t, _, _ in scan]
    dictionary = []  # for each open brace; others belong to `${name}`, `${{ ... }}`, `#eval{ ... }` or equal values in a list, `4{0}`
    for before, last, t in zip([";", ";", *tokens], [";", *tokens], tokens, strict=False):
        if t == "{":
            dictionary.append(last[0] != "#" and last[-1] != "$" and not last.isdigit() and all(dictionary[-1:]))
        elif t == "}" and dictionary and dictionary.pop() and _unfinished(before, last):
            wrong.append(f"{rel}: a semicolon is missing after '{last}', before a closing brace.")
            return
    if found := _run_on(words, scan):
        # openfoam.com stops at most of these; openfoam.org may drop the next entry without a word.
        r.warnings.append(f"{rel}: a semicolon is probably missing after '{found[1]}' in line {found[2]}: the entry '{found[0]}' goes on in the next line.")
    if len(tokens) > 1 and _unfinished(*tokens[-2:]):
        wrong.append(f"{rel}: a semicolon is missing after '{tokens[-1]}', at the end of the file.")
    if (n := tokens.count("{") - tokens.count("}")) and line:
        # openfoam.org takes the end of the file for missing ones.
        (wrong if line == "com" else r.warnings).append(f"{rel}: {abs(n)} closing brace{'s' * (abs(n) > 1)} {'missing' if n > 0 else 'too many'}.")


def _run_on(text: str, scan: list[tuple[str, int, int]]) -> tuple[str, str, int] | None:
    """An entry that takes in the next one, as its semicolon is missing: its keyword, its last word and the line of that. Values
    may have several lines, but these are indented further than that of the keyword."""

    def indent(at: int) -> int:
        line = text[text.rfind("\n", 0, at) + 1 :][:200]
        return len(line) - len(line.lstrip())

    keyword, words, brackets = None, 0, 0  # of the entry; `words` counts the keyword too, `brackets` are those open in the value
    for i, (token, start, _) in enumerate(scan):
        if token[0] == "\0" and keyword is None:
            continue
        if words > 1 and not brackets and keyword[0][0] not in "($#\0" and re.match(r'[A-Za-z"]', token):
            last, after = scan[i - 1], scan[i + 1][0] if i + 1 < len(scan) else ";"
            if indent(start) <= indent(keyword[1]) and after not in (";", "}") and last[0][0] != "\0" and "\n" in text[last[2] : start]:
                return keyword[0], last[0], text.count("\n", 0, last[1]) + 1
        if not brackets and (token in (";", "}") or (token == "{" and words < 2)):
            keyword, words = None, 0
            continue
        brackets += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(token, 0)
        keyword, words = keyword or scan[i], words + 1
    return None


def _check_field(r: _Report, rel: str, d: dict, patches: list[dict], wrong: list[str]) -> None:
    bf = d.get("boundaryField")
    if not isinstance(bf, dict):
        if not _open(d):
            r.errors.append(f"{rel}: no boundaryField.")
        return
    keys = _keys(bf)
    unseen = _open(bf)
    constrained = any("setConstraintTypes" in k for k in _directives(bf))
    for p in patches:
        name, kind = p["name"], str(p["type"])
        key = mesh.match(name, keys, mesh.groups(p))
        if key is None or key[0] == '"':
            # Constraint types come from their group in setConstraintTypes, and `empty` needs no entry at all;
            # both take precedence over quoted patterns.
            if kind == "empty" or (constrained and kind in _CONSTRAINTS):
                continue
        if key is None:
            if kind.startswith(("processor", "nonConformal")):
                continue
            if unseen:
                r.skipped.append(f"{rel}: no visible entry for patch '{name}' (it may come from an #include or macro)")
            else:
                wrong.append(f"{rel}: patch '{name}' has no boundaryField entry (\"Cannot find patchField entry for {name}\").")
            continue
        spec = bf[key]
        if not isinstance(spec, dict) or _open(spec):
            continue
        ftype = dictparse.first_word(spec.get("type"))
        if ftype is None:
            wrong.append(f"{rel}: the entry for patch '{name}' has no type.")
        elif len(words := str(spec["type"]).split()) > 1:
            wrong.append(f"{rel}: the type of patch '{name}' reads '{' '.join(words[:4])}': a semicolon is missing after '{ftype}'.")
        elif dictparse.first_word(spec.get("patchType")) == kind:
            continue  # declared to be compatible
        elif kind in _CONSTRAINTS - _LOOSE and ftype != kind and not ftype.startswith("$"):
            wrong.append(f"{rel}: patch '{name}' is of type {kind}, so its patch field must be '{kind}', not '{ftype}'.")
        elif ftype in _CONSTRAINTS - _LOOSE and ftype != kind:
            wrong.append(f"{rel}: '{ftype}' on patch '{name}', which is of type '{kind}' in the mesh. Fix the patch type in blockMeshDict or constant/polyMesh/boundary.")
        elif ftype == "fixedValue" and "value" not in spec:
            wrong.append(f"{rel}: the fixedValue condition of patch '{name}' has no value.")
        elif "WallFunction" in ftype and kind not in ("wall", "mappedWall") and not kind.endswith("Wall"):
            # Not all of them insist on a wall: kqRWallFunction, for one, is a zeroGradient condition.
            (wrong if ftype.startswith(("nut", "epsilon", "omega")) else r.warnings).append(f"{rel}: wall function '{ftype}' on patch '{name}', whose type is '{kind}', not wall.")
    unused = [
        k for k in keys
        if k[0] not in "\"$" and k != "defaultFaces" and not any(k == p["name"] or k in mesh.groups(p) for p in patches)
    ]
    if unused:
        r.warnings.append(f"{rel}: entries for patches that are not in the mesh: {', '.join(unused[:8])} (typo, or left over from another geometry).")


def _turbulence(case: Path, region: str, line: str | None) -> tuple[Path | None, str | None, set[str] | None, bool]:
    """The file that selects the turbulence model, the model, the fields it needs (None: not known) and whether they are solved for."""
    folder = case / f"constant/{region}"
    path = next((p for n in _TURBULENCE_FILES[line == "com"] if (p := _file(folder / n, line == "org"))), None)
    d = dictparse.read(path) if path else {}
    kind = dictparse.first_word(d.get("simulationType"))
    if kind == "laminar":
        return path, None, set(), False
    sub = d.get(kind) if kind in ("RAS", "LES") else None
    if not isinstance(sub, dict):
        return path, None, None, False
    model = dictparse.first_word(sub.get("model") or sub.get(f"{kind}Model"))
    on = not _is(sub.get("turbulence"), *_OFF)  # if not, the fields are still read
    return path, model, _TURBULENCE.get(model or ""), on


def _check_solution(
    r: _Report, case: Path, region: str, solver: str, turbulence: set[str], names: set[str], p_specs: dict[str, list[str]], org: bool
) -> None:
    """`turbulence`: the fields that the turbulence model solves for."""
    sol, sch = (dictparse.read(p) if (p := _file(case / f"system/{region}{n}", org)) else None for n in ("fvSolution", "fvSchemes"))
    for name, d in (("fvSolution", sol), ("fvSchemes", sch)):
        if d is None:
            r.errors.append(f"system/{region}{name} is missing.")
    velocity = _VELOCITY.get(solver, "U")
    controls = [sol[k] for k in ("SIMPLE", "PIMPLE", "PISO") if isinstance(sol.get(k), dict)] if sol else []
    extra = _file(case / f"constant/{region}additionalControls", org)
    if any(
        _is(c.get("frozenFlow"), "yes", "on", "true") or _is(c.get("flow"), *_OFF) or _is(c.get("solvePrimaryRegion"), *_OFF)
        for c in (*controls, dictparse.read(extra) if extra else {})
    ):
        return  # only the phases, the temperature or a film are solved for
    ddt = sch.get("ddtSchemes") if sch else None
    transient = isinstance(ddt, dict) and not _is(ddt.get("default"), None, "none", "steadyState") and not solver.lower().endswith("simplefoam")
    if sol is not None:
        solvers = sol.get("solvers")
        if org and not _open(sol) and not {"SIMPLE", "PIMPLE"} & sol.keys():
            r.errors.append(f"system/{region}fvSolution: no {'PIMPLE' if transient else 'SIMPLE'} dictionary.")
        if isinstance(solvers, dict) and not _open(solvers) and not _open(sol):
            keys = _keys(solvers)
            solved, missing = set(turbulence), []
            # Implicit porosity replaces the momentum predictor.
            if velocity and "orous" not in solver and not any(_open(c) or _is(c.get("momentumPredictor"), *_OFF) for c in controls):
                solved.add(velocity)
            if solver in _ENTHALPY and not any(_open(c) or _is(c.get("thermophysics"), *_OFF) for c in controls):
                energy = next((f for f in ("h", "e", "ha", "ea") if mesh.match(f, keys) or mesh.match(f"{f}Final", keys)), None)
                solved.add(energy) if energy else missing.append("h or e")
            # Elsewhere a p_rgh in the case does not mean that the solver uses it.
            pressures = ["p_rgh"] if solver in _P_RGH or (solver in _P_RGH_IF_ANY and "p_rgh" in names) else ["p", "p_rgh"]
            pressure = next((f for f in pressures if mesh.match(f, keys) or mesh.match(f"{f}Final", keys)), pressures[0])
            # The last corrector of a time step uses the entries that end in Final. It is the only one for the turbulence, for
            # all but the pressure if nOuterCorrectors is 1, and for the pressure too if it is solved for once.
            final: set[str] = set()
            if transient and {"PIMPLE", "PISO"} & sol.keys():
                final = {pressure} if solver == "pisoFoam" else solved | {pressure}
            outer, inner, more = (max((_number(c.get(f"n{n}Correctors")) or 0 for c in controls), default=0) for n in ("Outer", "", "NonOrthogonal"))
            first = (solved - final) | (solved - turbulence if outer > 1 else set())
            if pressure not in final or outer > 1 or inner > 1 or more > 0:
                first.add(pressure)
            phases = sorted(n for n in names if n.startswith("alpha") and n != "alphat")
            wanted = sorted(first) + [f"{f}Final" for f in sorted(final)]
            missing += [f for f in wanted if mesh.match(f, keys) is None]
            if solver in _TWO_PHASE and phases and not any(mesh.match(f, keys) for f in (*phases, "alpha", "alphas")):
                missing.append(phases[0])
            if missing:
                r.errors.append(f"system/{region}fvSolution: no solver entry for {', '.join(missing)}.")
            r.checked.append(f"linear solvers for {', '.join(wanted)}")
        elif solvers is None and not _open(sol):
            r.errors.append(f"system/{region}fvSolution: no solvers dictionary.")
        control = controls[0] if controls else None
        for name, types in p_specs.items():
            # Only when every condition is one that cannot fix the level of the pressure.
            if types and all(t in _NO_REFERENCE for t in types) and control is not None and not _open(control):
                if not any(k.endswith(("RefCell", "RefPoint")) for k in control):
                    r.warnings.append(
                        f"No boundary condition fixes the level of {name}, so {name}RefCell and {name}RefValue are needed in"
                        f" the SIMPLE/PIMPLE/PISO dictionary of system/{region}fvSolution."
                    )
    if sch is not None and not _open(sch):
        r.checked.append("discretisation schemes that every solver needs")
        # Only the turbulence equations of openfoam.com's steady solvers have a time derivative.
        steady = solver.lower().endswith("simplefoam") and not turbulence
        if missing := [k for k in ("ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes") if k not in sch and not (steady and k == "ddtSchemes")]:
            r.errors.append(f"system/{region}fvSchemes: no {', '.join(missing)}.")
        div = sch.get("divSchemes")
        if isinstance(div, dict) and not _open(div) and _is(div.get("default"), None, "none"):
            convected = [f for f in ("k", "epsilon", "omega", "nuTilda") if f in turbulence]
            if velocity == "U" and solver not in _TWO_PHASE | {"cavitatingFoam"}:
                convected.insert(0, "U")
            for f in convected:
                if not any(mesh.match(f"div({flux},{f})", _keys(div)) for flux in ("phi", "rhoPhi")):
                    flux = "rhoPhi" if solver in _TWO_PHASE else "phi"
                    r.errors.append(f"system/{region}fvSchemes: divSchemes has no entry for div({flux},{f}) and no default.")
            if not org and turbulence and (stress := _STRESS.get(solver)) and not mesh.match(stress, _keys(div)):
                r.errors.append(f"system/{region}fvSchemes: divSchemes has no entry for {stress} and no default.")


def _solver_named(control: dict) -> bool:
    """Whether the case is for a solver, as far as controlDict tells; some only make a mesh."""
    return bool(control.get("solver") or control.get("regionSolvers")) or logs.is_solver(dictparse.first_word(control.get("application")) or "")


def _check_control(r: _Report, case: Path, line: str | None) -> dict:
    path = _file(case / "system" / "controlDict", line == "org")
    if path is None:
        r.errors.append("system/controlDict is missing.")
        return {}
    c = dictparse.read(path)
    _check_syntax(r, f"system/{path.name}", path, r.errors, line)
    r.checked.append("run control")
    unseen = _open(c)
    if not unseen and not (c.get("solver") or c.get("regionSolvers")):
        if line == "org" and _is(c.get("application"), None, "foamRun"):
            r.warnings.append("system/controlDict has no `solver` entry, without which foamRun stops unless it is started with -solver.")
        elif not c.get("application"):
            r.warnings.append("system/controlDict has neither `solver` nor `application`.")
    wrong = r.errors if _solver_named(c) else r.warnings  # a mesh generator has no use for the time control
    stop = dictparse.first_word(c.get("stopAt"))
    if stop in ("writeNow", "noWriteNow"):
        wrong.append(f"system/controlDict: stopAt is '{stop}', so the next run ends almost immediately; set it to endTime.")
    dt, end, start = _number(c.get("deltaT")), _number(c.get("endTime")), _number(c.get("startTime"))
    if dt is not None and dt <= 0:
        wrong.append("system/controlDict: deltaT must be positive.")
    if dt is None and "deltaT" not in c and not unseen:
        wrong.append("system/controlDict: deltaT is missing.")
    if stop in (None, "endTime") and "endTime" not in c and not unseen:
        wrong.append("system/controlDict: endTime is missing.")
    begin = start
    if dictparse.first_word(c.get("startFrom")) == "latestTime":
        times = fields.time_dirs(case)
        begin = float(times[-1]) if times else start
    elif _is(c.get("startFrom"), "startTime") and start:
        roots = [case, *fields.processor_dirs(case)[:1]]
        if not any(abs(float(t) - start) <= 1e-6 * abs(start) for root in roots for t in fields.time_dirs(root)):
            r.warnings.append(f"system/controlDict: the run is to start from time {start:g}, but there is no such time directory.")
    if stop in (None, "endTime") and end is not None and begin is not None and end <= begin:
        r.warnings.append(f"system/controlDict: endTime {end:g} is not beyond the start time {begin:g}; the solver has nothing to do.")
    interval, control = _number(c.get("writeInterval")), dictparse.first_word(c.get("writeControl"))
    if interval and dt and end is not None and begin is not None and end > begin:
        writes = (end - begin) / (interval * dt if control == "timeStep" else interval) if control != "clockTime" and control != "cpuTime" else 0
        purge = _number(c.get("purgeWrite")) or 0
        if writes < 1 - 1e-6:
            r.warnings.append("system/controlDict: writeInterval is longer than the run, so no results would be written.")
        elif writes > 1000 and not purge:
            r.warnings.append(f"system/controlDict: this run writes about {writes:.0f} time directories; raise writeInterval or set purgeWrite.")
    return c


def _check_surfaces(r: _Report, case: Path) -> None:
    path = case / "system" / "snappyHexMeshDict"
    if not path.is_file():
        return
    geo = dictparse.read(path).get("geometry")
    if not isinstance(geo, dict):
        return
    r.checked.append("surfaces of snappyHexMeshDict")
    folders = [case / "constant" / n for n in ("geometry", "triSurface")]
    for key, spec in geo.items():
        if not isinstance(spec, dict):
            continue
        kind = dictparse.first_word(spec.get("type")) or ""
        if "triSurface" not in kind and "distributedTriSurface" not in kind:
            continue
        quoted = re.match(r'"((?:\\.|[^"\\])*)"(.*)', str(spec.get("file")), re.S)
        if quoted and quoted[2]:
            r.errors.append(f"system/snappyHexMeshDict: a semicolon is missing after 'file \"{quoted[1]}\"' of surface '{key}'.")
        name = quoted[1] if quoted else (dictparse.first_word(spec.get("file")) or key).strip('"')
        if re.search(r"\s", name):
            r.errors.append(f"system/snappyHexMeshDict: the name of surface '{name}' has a blank in it, which OpenFOAM does not accept: rename the file.")
            continue
        if "$" in name or any((d / n).is_file() for d in folders for n in (name, f"{name}.gz", name.removesuffix(".gz"))):
            continue
        r.warnings.append(f"system/snappyHexMeshDict: surface '{name}' is not in constant/geometry or constant/triSurface (use import_file, unless Allrun copies it).")


def _check_region(
    r: _Report, case: Path, start: str, region: str | None, solver: str | None, line: str | None, patches: list[dict] | None, where: str
) -> bool:
    """Check the fields and numerics of a region (None: of a case without regions). False if it is not known what its solver needs.

    `patches` are those of the mesh that `where` describes."""
    sub = f"{region}/" if region else ""
    at = f"{start}/{region}" if region else start
    org = line == "org"
    selected, model, turbulent, on = _turbulence(case, sub, line)
    read = _reads(case, sub, solver, line)
    numerics = [p for n in ("fvSchemes", "fvSolution") if (p := _file(case / f"system/{sub}{n}", org))]
    # There may be one per phase, as in physicalProperties.water.
    named = [p for g in ("*Properties*", "*Transport*", "g") for p in sorted((case / f"constant/{sub}").glob(g)) if p.is_file()]
    models = [p for p in named if re.fullmatch(r"g|\w*(Properties|Transport)(\.\w+)*", p.name) and p.suffix.lower() not in _NOT_READ]
    for p in numerics + models:
        _check_syntax(r, p.relative_to(case).as_posix(), p, r.errors, line)
    names: set[str] = set()
    parsed: dict[str, tuple[str, dict]] = {}
    for f in sorted((case / at).iterdir()) if (case / at).is_dir() else []:
        name = f.name.removesuffix(".gz")
        if org and name.endswith(".orig") and not _file(f.with_name(name.removesuffix(".orig")), org=False):
            name = name.removesuffix(".orig")
        if not f.is_file() or name.startswith(".") or name.endswith(".orig"):
            continue
        names.add(name)
        if f.suffix != ".gz":
            d = dictparse.read(f)
            head = d.get("FoamFile")
            if isinstance(head, dict) and "internalField" in head:
                (r.errors if name in read else r.warnings).append(f"{at}/{f.name}: the closing brace of FoamFile is missing.")
            if "boundaryField" in d or "internalField" in d:
                parsed[name] = f.name, d
                _check_syntax(r, f"{at}/{f.name}", f, r.errors if name in read else r.warnings, line)
    if patches is not None and parsed:
        r.checked.append(f"boundary conditions of {len(parsed)} fields on {len(patches)} patches" + (f" in region {region}" if region else "") + where)
        for name, (file, d) in parsed.items():
            _check_field(r, f"{at}/{file}", d, patches, r.errors if name in read else r.warnings)
    if solver not in _PRESSURE_BASED:
        return False
    velocity = _VELOCITY.get(solver, "U")
    need = {velocity} - {None} | ({"p_rgh"} if solver in _P_RGH else set()) | (set() if solver in _P_RGH & _CONSTANT_DENSITY else {"p"})
    need |= ({"T"} if solver in _ENERGY - {"XiFluid"} else set()) | ({"alphat"} if solver in _ENTHALPY and turbulent else set())
    if missing := sorted(need - names):
        r.errors.append(f"{solver} needs {', '.join(f'{at}/{m}' for m in missing)} (missing).")
    if solver in _TWO_PHASE and not any(n.startswith("alpha") and n != "alphat" for n in names):
        r.errors.append(f"{solver} needs the volume fraction {at}/alpha.<phase> (missing).")
    p_specs: dict[str, list[str]] = {}
    for name in ("p_rgh", "p"):
        bf = parsed[name][1].get("boundaryField") if name in parsed else None
        if not p_specs and solver in _CONSTANT_DENSITY and isinstance(bf, dict) and not _open(bf) and not any(_open(v) for v in bf.values()):
            p_specs[name] = [dictparse.first_word(v.get("type")) or "?" for v in bf.values() if isinstance(v, dict)]
    properties = "transportProperties|thermophysicalProperties|thermodynamicProperties" + ("" if line == "com" else "|physicalProperties|phaseProperties")
    if not any(re.match(properties, p.name) for p in (case / f"constant/{sub}").glob("*Properties*")):
        r.errors.append(f"constant/{sub}{'transportProperties or thermophysicalProperties' if line == 'com' else 'physicalProperties'} is missing.")
    if (solver in _P_RGH or (solver in _P_RGH_IF_ANY and "p_rgh" in names)) and not _file(case / f"constant/{sub}g", org):
        r.errors.append(f"constant/{sub}g (gravity) is missing.")
    known = _TURBULENCE_FILES[line == "com"]
    if selected is None and not any(any((case / f"constant/{sub}").glob(f"{n}.*")) for n in known):  # there may be one per phase
        r.errors.append(f"constant/{sub}{known[0]} is missing.")
    if turbulent:
        r.checked.append(f"fields required by {model}")
        if missing := sorted(turbulent - names):
            r.errors.append(f"constant/{sub}{selected.name} selects {model}, which needs {', '.join(f'{at}/{m}' for m in missing)} (missing).")
    _check_solution(r, case, sub, solver, turbulent - {"nut"} if turbulent and on else set(), names, p_specs, org)
    return True


def split_mesh(case: Path, procs: list[Path]) -> str | None:
    """Where in processor*/ the mesh is that a run would use, 'constant' or a time, if it was made in parallel and the case lacks it."""
    start = parallel.start_time(case, times) if procs and (times := fields.time_dirs(procs[0])) else None
    # snappyHexMesh writes its mesh to a new time directory unless it gets -overwrite.
    for t in reversed(times if start else []):
        made = next((p for g in ("polyMesh", "*/polyMesh") for p in (procs[0] / t).glob(f"{g}/boundary")), None)
        if made and float(t) <= float(start):
            older = [p for at in ("constant", t) for p in (case / at).glob("**/polyMesh/boundary")]
            return t if all(p.stat().st_mtime < made.stat().st_mtime for p in older) else None
    return "constant" if parallel.newer_mesh(case, procs) else None


def sources(case: Path, regions: list[str] = ()) -> list[str]:
    """The dictionaries and fields that `validate` may read, by their paths in the case."""
    wanted = {
        "system": r"(controlDict|functions|scalarTransport|fvSchemes|fvSolution|snappyHexMeshDict)(\.\w+)*",
        "constant": r"g|additionalControls.*|.*(Properties|Transport).*",
        **dict.fromkeys(("0", "0.orig", *fields.time_dirs(case)[:1]), r"[^.].*"),
    }
    folders = [(case / name / region, names) for name, names in wanted.items() for region in ("", *regions)]
    return [p.relative_to(case).as_posix() for d, names in folders if d.is_dir() for p in sorted(d.iterdir()) if re.fullmatch(names, p.name) and p.is_file()]


def validate(case: Path, line: str | None = None, regions: list[str] = ()) -> dict:
    """`line` is the OpenFOAM in use, 'org' or 'com' (None if there is none); `regions` are the regions of the case."""
    r = _Report()
    control = _check_control(r, case, line)
    solver = dictparse.first_word(control.get("solver")) or dictparse.first_word(control.get("application"))
    _check_surfaces(r, case)
    procs = fields.processor_dirs(case)
    split = split_mesh(case, procs)
    where = f" of the {mesh.describe_split(fields.subdomains(procs), split)}" if split else ""
    if split and split != "constant" and solver in _PRESSURE_BASED and not any((procs[0] / split).glob("U*")):
        r.warnings.append(
            f"The run starts from time {split}, where processor*/ holds a mesh but no U. snappyHexMesh needs -overwrite to put its mesh in constant/."
        )
    start = next((n for n in ("0", "0.orig") if (case / n).is_dir()), None)
    if start is None and (times := fields.time_dirs(case)):
        start = times[0]
    if start is None:
        if procs and fields.time_dirs(procs[0]):
            r.skipped.append("the initial fields are in processor*/ only and were not checked")
        elif solver != "chemFoam":  # it makes its own
            (r.errors if _solver_named(control) else r.warnings).append("No initial fields: neither 0/ nor 0.orig/ exists.")
    else:
        if start == "0.orig":
            r.warnings.append("The initial fields are in 0.orig only; run restore0Dir to copy them to 0/ before the solver.")
        solvers = control.get("regionSolvers") if isinstance(control.get("regionSolvers"), dict) else {}
        # The mesh the regions were split from may still be there; it only counts when they come in addition to it.
        separate = bool(solvers) or (case / "constant" / "regionProperties").is_file()
        parts = [*([] if regions and separate else [None]), *regions]
        patches = {x: mesh.read_split(procs, x, split)[0] if split else mesh.read_boundary(case, x) for x in parts}
        unknown = []
        for x in parts:
            if not _check_region(r, case, start, x, dictparse.first_word(solvers.get(x)) if x else solver, line, patches[x], where):
                unknown.append(x)
        if unmeshed := [x for x in parts if patches[x] is None]:
            of = f" of {', '.join(filter(None, unmeshed))}" if any(unmeshed) else ""
            r.skipped.append(f"no mesh{of} yet: boundary conditions were not checked; validate again after meshing")
        if None in unknown:
            r.skipped.append(f"turbulence fields, linear solvers and schemes: not known what '{solver}' needs")
        if named := [x for x in unknown if x]:
            r.skipped.append(f"turbulence fields, linear solvers and schemes of {', '.join(named)}: not known what their solvers need")
    out: dict = {
        "verdict": "problems found" if r.errors else "ready, with warnings" if r.warnings else "ready",
        "errors": r.errors,
        "warnings": r.warnings,
        "checked": list(dict.fromkeys(r.checked)),
    }
    if r.skipped:
        out["skipped"] = r.skipped[:20]
    if procs:
        out["decomposed_into"] = fields.subdomains(procs)
    return out
