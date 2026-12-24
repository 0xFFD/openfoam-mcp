"""A case and its processor directories: which of them holds what, and what has to happen before a parallel run.

Used by the server and by the worker of `run_sequence`, which must come to the same decisions. Everything is read from the
files, so that it also holds for what scripts and other programs do to a case. Whenever this module has the case divided, or
copies something, it writes down which files are the same on both sides (`_Known`). What reconstructPar has brought into the
case is read from its log. Only for the rest do modification times count, which say little about files that were made within a
second, by a clock that is set back, or as copies; so before data in processor*/ is said to be missing in the case, the values
are compared.
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
import zlib
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dictparse, fields, logs, mesh
from .errors import FoamError
from .foam import RESTORE

CLOCK = 0.1  # seconds by which times of files written one after the other may be out of order
RECORD = ".in-step.json"  # in the first processor directory, so that it goes with it
_KEPT = ".kept."  # prefix of files that must survive `decomposePar -fields`
_IGNORED = re.compile(r"(~|\.(bak|BAK|old|save))$")  # OpenFOAM does not see these
_AGAIN = [False, False]  # in the record: has to be divided again, whatever the files look like

MESHERS = (
    "blockMesh", "snappyHexMesh", "extrudeMesh", "refineMesh", "mirrorMesh", "fluentMeshToFoam",
    "gmshToFoam", "ideasUnvToFoam", "foamyHexMesh", "createBaffles", "splitMeshRegions",
    "extrudeToRegionMesh", "createNonConformalCouples", "stitchMesh",
)
# What they write beside the mesh, into the first time directory.
_BY_PRODUCTS = {"cellLevel", "pointLevel", "thickness", "thicknessFraction", "nSurfaceLayers", "cellToRegion", "cellDist"}
BY_REGION = ("decomposePar", "reconstructPar", "reconstructParMesh")  # they treat only the main region unless told otherwise
_SET_FIELDS = (
    "setFields", "mapFields", "mapFieldsPar", "potentialFoam", "setWaves", "setAlphaField", "applyBoundaryLayer", "setExprFields",
    "setExprBoundaryFields", "setTurbulenceFields", "setAtmBoundaryLayer",
)
# These change the mesh and write the fields again to fit it.
_MAP_FIELDS = ("renumberMesh", "refineMesh", "refineHexMesh", "subsetMesh", "transformPoints", "changeDictionary", "mergeOrSplitBaffles", "splitBaffles")


def is_script(app: str) -> bool:
    return app.removeprefix("./").startswith("All")


def uses_fields(app: str) -> bool:
    """Whether an application reads the fields of the start time (and not only results, or the mesh)."""
    return logs.is_solver(app) or app in _SET_FIELDS


def keeps_order(app: str) -> bool:
    """Whether an application goes on from the values of the cells, or writes fields or the mesh anew, after which nothing tells that they were in the wrong order."""
    return logs.is_solver(app) or app in ("decomposePar", "createPatch", "createBaffles", "createNonConformalCouples", "splitMeshRegions", "stitchMesh", *_MAP_FIELDS)


def changes_case(app: str) -> bool:
    """Whether an application writes a mesh, initial fields or results that another run may be using."""
    return uses_fields(app) or app in (*MESHERS, *_MAP_FIELDS, RESTORE, "decomposePar") or is_script(app)


# ---------------------------------------------------------------- files


def _file(p: Path) -> Path | None:
    """The file, or its compressed version."""
    return next((q for q in (p, p.with_name(p.name + ".gz")) if q.is_file()), None)


def _piece(folder: Path, name: str) -> Path | None:
    """A field in the time directory of a rank; one that was set aside counts, not what has been divided meanwhile."""
    p = folder / name
    return _file(p.with_name(_KEPT + p.name)) or _file(p)


def _age(p: Path | None) -> float:
    try:
        return p.stat().st_mtime if p else -math.inf
    except OSError:  # deleted meanwhile
        return -math.inf


def _sign(p: Path | None) -> tuple[int, int] | None:
    """What tells a version of a file from another one, at a glance."""
    try:
        s = p.stat() if p else None
    except OSError:
        return None
    return (s.st_mtime_ns, s.st_size) if s else None


def _inode(folder: Path) -> int | None:
    try:
        return folder.stat().st_ino
    except OSError:
        return None


@functools.lru_cache(1 << 16)
def _checksum(p: Path, _sign: tuple[int, int]) -> int | None:
    crc = 0
    try:
        with open(p, "rb") as f:
            while block := f.read(1 << 22):
                crc = zlib.crc32(block, crc)
    except OSError:
        return None
    return crc


def _content(files: list[Path | None], signs: list) -> int:
    return zlib.crc32(repr([_checksum(p, sign) if p and sign else None for p, sign in zip(files, signs, strict=True)]).encode())


def _hash(signs: list) -> list[int]:
    return [zlib.crc32(repr(x).encode()) for x in (signs, [sign and sign[1] for sign in signs])]


def _stamp(files: list[Path | None], signs: list | None = None) -> list | None:
    """The version of a file for the record, or of its pieces in all processor directories: a number for times and sizes, one for the
    sizes, and one for the content, unless that has been changed since `signs` were taken."""
    now = [_sign(p) for p in files]
    signs = now if signs is None else signs
    return [*_hash(signs), _content(files, signs) if now == signs else None] if any(signs) else None


def _is(files: list[Path | None], stamp: list | None) -> bool:
    """Whether files still have the content that was recorded; those of a copy have other times."""
    signs = [_sign(p) for p in files]
    if not any(signs) or not stamp:
        return not any(signs) and not stamp
    times, sizes = _hash(signs)
    return times == stamp[0] or (sizes == stamp[1] and stamp[2] is not None and _content(files, signs) == stamp[2])


def _plain(p: Path) -> bool:
    return fields.PROCESSOR_N.match(p.name) is not None


def _beside(procs: list[Path], sub: str) -> list[Path]:
    """Those processor directories that hold `sub`: a time, or "constant". A program that is started with `-fileHandler collated`
    writes to processorsN, beside the mesh and the initial fields in processor0, processor1, ..."""
    if not procs or _plain(procs[0]) == _plain(procs[-1]):
        return procs
    has_mesh = (p for p in procs if sub == "constant" and any(_file(d / "faces") for d in _mesh_dirs(p)))  # not only sets, from topoSet
    first = next(has_mesh, None) or next((p for p in procs if (p / sub).exists()), procs[0])
    return [p for p in procs if _plain(p) == _plain(first)]


def _first(procs: list[Path], t: str) -> Path:
    return _beside(procs, t)[0] / t


def split_times(procs: list[Path]) -> list[str]:
    """The times in the processor directories."""
    if not procs or _plain(procs[0]) == _plain(procs[-1]):
        return fields.time_dirs(procs[0]) if procs else []
    found = {t for p in (procs[0], next(p for p in procs if _plain(p) != _plain(procs[0]))) for t in fields.time_dirs(p)}
    return sorted(found, key=float)


def _head(p: Path) -> bytes:
    try:
        with gzip.open(p, "rb") if p.suffix == ".gz" else open(p, "rb") as f:
            return f.read(4000)
    except (OSError, EOFError):
        return b""


def _tail(p: Path, n: int) -> bytes:
    with open(p, "rb") as f:
        f.seek(max(0, p.stat().st_size - n))
        return f.read()


def _is_field(p: Path) -> bool:
    return p.suffix != ".orig" and re.search(rb"\bclass\s+\w+Field\b", _head(p)) is not None


_PLAIN = rb"calculated|empty|wedge|symmetry\w*|cyclic\w*|processor\w*|nonConformal\w*"


def _computed(p: Path) -> bool:
    """Whether a field was computed from others, as `mag(U)`, or one that has no boundary conditions of its own."""
    if "(" in p.name:
        return True
    if "lagrangian" in str(p.parent).lower():
        return False
    try:
        text = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    except (OSError, EOFError):
        return False
    _, found, patches = text.partition(b"boundaryField")
    return bool(found) and not re.search(rb"\btype\s+(?!(" + _PLAIN + rb")\s*;)\w+\s*;", patches)


# Meshes, and what programs keep there for themselves; reconstructPar leaves out openfoam.org's processorUniform.
_NO_DATA = ("uniform", "processorUniform", "polyMesh", "faMesh", "fvMesh")


def _data(folder: Path) -> dict[str, Path]:
    """The files of a time directory by their path in it, also those of regions and particle clouds, without meshes and bookkeeping."""
    out, kept = {}, {}
    for base, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in _NO_DATA]
        for f in files:
            name = os.path.relpath(os.path.join(base, f.removeprefix(_KEPT)), folder).removesuffix(".gz")
            if f.startswith(_KEPT):
                kept[name] = Path(base, f)
            elif not f.startswith(".") and not _IGNORED.search(f) and (name not in out or not f.endswith(".gz")):
                out[name] = Path(base, f)
    return out | kept


def _divided_data(procs: list[Path], t: str) -> dict[str, Path]:
    """The same for the processor directories, by the example of the first; a rank without particles writes no cloud."""
    first, *others = _beside(procs, t)
    out = _data(first / t)
    regions = ["", *(f"{r}/" for d in _mesh_dirs(first) if (r := _region_of(d)))]
    for p in others:
        for folder in (d for r in regions for d in (p / t / r).glob("[lL]agrangian")):  # as it is spelt: some disks ignore case
            for name, path in _data(folder).items():
                out.setdefault(f"{folder.relative_to(p / t).as_posix()}/{name}", path)
    return out


_INCLUDE = re.compile(rb'(?:^|[;{}])[ \t]*#(?:s?include|includeIfPresent)[ \t]+"([^"\n]+)"', re.M)


@functools.lru_cache(4096)
def _named_in(p: Path, case: Path, _sign: tuple[int, int]) -> tuple[Path, ...]:
    """The files that a file includes, as far as their names can be told without OpenFOAM."""
    with open(p, "rb") as f:  # only small files are written by hand
        text = f.read(1 << 16)
        if _sign[1] > 1 << 16:
            f.seek(max(1 << 16, _sign[1] - (1 << 16)))
            text += b"\n" + f.read()
    out = []
    for name in (m.decode(errors="replace") for m in _INCLUDE.findall(text)):
        for pattern, root in ((r"\$FOAM_CASE\b|\$\{FOAM_CASE\}|<case>", case), ("<constant>", case / "constant"), ("<system>", case / "system")):
            name = re.sub(pattern, lambda _, root=root: root.as_posix(), name)
        if "$" not in name and name[0] not in "<~":
            out.append(Path(os.path.normpath(p.parent / name)))
    return tuple(out)


def _included(case: Path, t: str, p: Path) -> dict[str, Path]:
    """Files outside the time directory that a field includes, by their path from the case. decomposePar puts their content in place."""
    found, todo = [], [] if p.suffix == ".gz" else [p]
    while todo:
        q = todo.pop()
        new = [x for x in _named_in(q, case, sign) if x not in found] if (sign := _sign(q)) else []
        found += new
        todo += new
    return {Path(os.path.relpath(q, case)).as_posix(): q for q in found if not q.is_relative_to(case / t)}


def _control(case: Path) -> dict:
    found = next((p for n in ("controlDict", "controlDict.orig") if (p := case / "system" / n).is_file()), None)
    return dictparse.read(found) if found else {}


@dataclass
class _Call:
    """A program that ran to its end, by its log. What reconstructPar has written: the names of the fields by time."""

    log: Path
    app: str
    options: list[str]
    when: float
    com: bool
    wrote: dict[str, set[str]]
    mesh: bool  # whether it has put the mesh together
    meshes: frozenset[str] = frozenset()  # the times whose mesh it may have written


_JOINS = b"Reconstructing meshes"


@functools.lru_cache(1024)
def _call(log: Path, _sign: tuple[int, int]) -> _Call | None:
    try:
        with open(log, "rb") as f:
            head = f.read(5000)
    except OSError:  # of another user, or gone
        return None
    called = re.search(rb"^Exec\s*:\s*(\S+)(.*)", head, re.M)
    end = _tail(log, 2000)
    if not re.search(rb"^[ \t]*End\b", end, re.M) or b"FOAM FATAL" in end:
        return None
    app = called.group(1).decode(errors="replace").split("/")[-1] if called else (log.name.split(".") + [""])[1].split("-")[0]
    text = log.read_bytes() if app in BY_REGION else b""
    if text and called:
        *_, called = re.finditer(rb"^Exec\s*:\s*(\S+)(.*)", text, re.M)  # of a script: only its last program ended when the log did
        app, text = called.group(1).decode(errors="replace").split("/")[-1], text[called.start():]
    out = _Call(log, app, called.group(2).decode(errors="replace").split() if called else [], _sign[0] / 1e9, b"OPENFOAM=" in head, {}, False)
    if app == "reconstructPar":
        out.wrote.update(_written_fields(text.decode(errors="replace"), out.options))
        # openfoam.org says so; the mesh that it begins with comes before the first time. -constant alone may only load it.
        before, *parts = re.split(rb"^(?=Time = )", text, flags=re.M) if not out.com else (b"",)
        named = [(part.split()[2].decode().removesuffix("s"), part) for part in parts]
        out.meshes = frozenset([t for t, part in named if _JOINS in part] + ([t for t, _ in named[:1]] if _JOINS in before else []))
        out.mesh = not out.com and _JOINS in text
    elif app == "reconstructParMesh":
        out.mesh = "-constant" in out.options
        out.meshes = frozenset(t.decode() for t in re.findall(rb"^Time = (\S+?)s?[ \t]*$", text, re.M))
    return out


def _written_fields(text: str, options: list[str]) -> dict[str, set[str]]:
    """What reconstructPar says it has put together: names of fields, and `cloud <name>`, after that of a region and a slash."""
    found: dict[str, set[str]] = {}
    names: set[str] = set()
    region = options[options.index("-region") + 1] if "-region" in options[:-1] else ""
    for line in text.splitlines():
        words = line.split()
        if m := re.match(r"region=(\S+)", line):  # openfoam.com goes through the times of one region after the other
            region = m.group(1)
        elif m := re.match(r"\s*Time = (\S+?)s?$", line):
            names = found.setdefault(m.group(1), set())
        elif m := re.search(r"^\s*(?:(\S+) +)?Reconstructing [lL]agrangian fields for (?:cloud )?(\S+)", line):
            names.add(_in_region(m.group(1) or region, f"cloud {m.group(2)}"))
        elif len(words) == 1:
            names.add(_in_region(region, words[0]))
        elif len(words) == 2:  # openfoam.org puts the region before the name
            names.add(_in_region(*words))
    return found


def _in_region(region: str, name: str) -> str:
    return f"{region}/{name}" if region not in ("", "region0") else name


def _calls(case: Path) -> list[_Call]:
    found = [_call(log, sign) for log in case.glob("log.*") if log.is_file() and (sign := _sign(log))]
    return [c for c in found if c]


def _splits(case: Path) -> set[int | None]:
    """The logs of decomposePar, by their content: they tell its time, so that no two are the same, and a copy is."""
    return {_checksum(c.log, _sign(c.log)) for c in _calls(case) if c.app == "decomposePar"}


def _finished(case: Path, app: str, *options: str) -> float:
    """When `app` last ran to its end (with these options), from its log, whatever name that has."""
    return max((c.when for c in _calls(case) if c.app == app and {*options} <= {*c.options}), default=-math.inf)


def _put_together(case: Path) -> float:
    """When the mesh in constant/ was last reconstructed."""
    return c.when if (c := _joining_call(case)) else -math.inf


def _joining_call(case: Path) -> _Call | None:
    """The program that did it. openfoam.org's reconstructPar also does it without being asked, if the addressing is missing."""

    def constant(c: _Call) -> bool:
        """Whether that was the mesh in constant/, and not only those that the case has in time directories."""
        folders = [[case / t / "polyMesh", *(case / t).glob("*/polyMesh")] for t in c.meshes if t != "constant"]
        return c.app != "reconstructPar" or len(folders) < max(1, len(c.meshes)) or not all(any(_file(d / "faces") for d in x) for x in folders)

    return max((c for c in _calls(case) if c.mesh and constant(c)), key=lambda c: c.when, default=None)


def _write(path: Path, content: bytes) -> None:
    """Replace a file, not what it is a link to."""
    if path.is_symlink():
        path.unlink()
    path.write_bytes(content)


def _region_of(mesh_dir: Path) -> str | None:
    return mesh_dir.parent.name if mesh_dir.parent.name != "constant" else None


def _mesh_dirs(root: Path) -> list[Path]:
    return [p for p in (root / "constant" / "polyMesh", *sorted((root / "constant").glob("*/polyMesh"))) if p.is_dir()]


def _whole(p: Path) -> bool:
    """Whether a file of a mesh has its end. A program that was stopped while it wrote, or a full disk, leaves one without."""
    try:
        if p.suffix == ".gz":
            end = b""
            with gzip.open(p, "rb") as f:
                while more := f.read(1 << 20):
                    end = (end + more)[-2000:]
        else:
            end = _tail(p, 2000)
    except PermissionError:
        return True
    except _CUT_OFF:
        return False
    if end and b"FoamFile" not in _head(p):
        return True  # not for us to judge
    return re.search(rb"(?:[)}]|\n0)\s*(?://[^\n]*\s*)*\Z", end) is not None  # an empty list in binary is only a 0


def refuse_cut_off(case: Path, nothing: str) -> None:
    """Keep processor*/ if the mesh of the case is not complete: that in there may be the only good one."""
    of_times = [p.parent for g in ("[0-9]*/polyMesh/faces*", "[0-9]*/*/polyMesh/faces*") for p in case.glob(g)]
    last = max(of_times, key=lambda d: _age(_file(d / "faces")), default=None)  # one that was being written is the newest
    for d in [*_mesh_dirs(case), *([last] if last else [])]:
        if broken := next((p for n in (*_MESH_FILES, "owner", "neighbour") if (p := _file(d / n)) and not _whole(p)), None):
            raise FoamError(
                f"{nothing}: {broken.relative_to(case).as_posix()} is incomplete, as if the program that wrote it had been stopped, and processor*/ may hold the only good "
                "mesh. Make that of the case again first, with the program that made it: reconstructParMesh or reconstructPar with the same options, or the mesher. "
                "clean_case(processor_only=true, discard_processor_data=true) deletes processor*/ all the same."
            )


def _mesh_for(root: Path, t: str, region: Path) -> Path | None:
    """The mesh of a field at time `t`: that of the last time at which it has changed, or in constant/."""
    times = [x for x in reversed(fields.time_dirs(root)) if float(x) <= float(t)]
    return next((d for at in (*times, "constant") if _file((d := root / at / region / "polyMesh") / "boundary")), None)


def _mesh_at(case: Path, t: str | None) -> list[Path]:
    """The meshes that a run from time `t` starts with, if they are in a time directory: refineMesh puts them there without -overwrite."""
    found = {}
    for x in fields.time_dirs(case):
        if t is not None and float(x) <= float(t):
            found |= {d.parent.name if d.parent.parent != case else None: d for g in ("polyMesh", "*/polyMesh") for d in (case / x).glob(g) if _file(d / "faces")}
    return [*found.values()]


def _area_files(case: Path) -> list[Path]:
    """The finite-area meshes of a case, which openfoam.com divides along with the others."""
    folders = [d for g in ("faMesh", "*/faMesh", "*/*/faMesh", "*/*/*/faMesh") for d in (case / "constant").glob(g)]
    return [q for d in folders for n in ("faBoundary", "faceLabels") if (q := _file(d / n))]


def pick_time(names: list[str], wanted: str) -> str | None:
    """The time directory for 'latest', 'first' or a value (0.10 finds 0.1)."""
    if not names:
        return None
    if wanted in ("latest", "first"):
        return names[-1 if wanted == "latest" else 0]
    try:
        value = float(wanted)
    except ValueError:
        raise FoamError(f"time must be 'latest', 'first' or a number, not '{wanted}'.") from None
    return next((n for n in names if math.isclose(float(n), value, rel_tol=1e-9, abs_tol=1e-15)), None)


class _Known:
    """Which files are the same in the case and in processor*/: their versions on both sides, by path, as they were when this
    module last wrote there, or when they had been reconstructed. A version of None in processor*/ stands for a file that has no
    counterpart there, or one that was made there."""

    def __init__(self, case: Path, procs: list[Path]):
        self.case, self.procs = case, procs
        self.start = next(iter(split_times(procs)), None)
        self.record = next((p / RECORD for p in procs if (p / RECORD).is_file()), (_beside(procs, "constant") or [case])[0] / RECORD)
        self.calls = [c for c in _calls(case) if c.app == "reconstructPar"]
        self.until = math.inf  # when to stop comparing values, and whether results were found to differ: see same()
        self.differs = False
        self.labels: dict[Path, np.ndarray] = {}
        self.files: dict[str, list] = {}
        self.includes: dict[str, dict[str, list | None]] = {}  # files outside the time directory, by the field that includes them
        self.dividing: str | None = None  # the time whose fields are being divided again, or were when that was interrupted
        self.joins: list[int] = []  # the logs of reconstructPar that remember() has gone through
        self.homes: dict[Path, list[tuple[float, Path]]] = {}  # see home()
        self.misfits: set[str] = set()  # see misfit(); filled by _left()
        self.unfit: set[str] = set()  # see fits(); filled by _left()
        try:
            data = json.loads(self.record.read_text())
            files = {k: [own, split] for k, (own, split) in data["files"].items()}
            includes, joins, self.dividing = {k: {**v} for k, v in data["includes"].items()}, [*data["joins"]], data["dividing"]
            if self.dividing is None and _splits(case) - {*data["splits"]}:  # somebody else has divided some of them again
                files = {k: v for k, v in files.items() if v != _AGAIN and _is(self.pieces(k), v[1])}
            if data.get("folder", _inode(procs[0])) != _inode(procs[0]):  # a copy, whose files need not have the times of the originals
                for k, was in files.items():
                    if was != _AGAIN and _age(own := _file(case / k)) <= self.age(k) + 10 and _is([own], was[0]):
                        was[0] = _stamp([own])
            self.files, self.includes, self.joins = files, includes, joins
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            self.dividing = None

    @functools.cached_property
    def put_together(self) -> float:
        return _put_together(self.case)

    @functools.cached_property
    def numbered(self) -> float:
        """When a mesh was last put together, be it only those in time directories: reconstructParMesh without -constant."""
        return max((c.when for c in _calls(self.case) if c.mesh or c.app == "reconstructParMesh"), default=-math.inf)

    @functools.cached_property
    def joins_of(self) -> dict[str, float]:
        """When the meshes in time directories were last put together."""
        return {t: c.when for c in sorted(_calls(self.case), key=lambda c: c.when) for t in c.meshes}

    def home(self, t: str, region: Path) -> Path | None:
        """_mesh_for() in the case, which is asked for every field of every time."""
        if region not in self.homes:
            times = [*reversed(fields.time_dirs(self.case)), "constant"]
            found = [(x, d) for x in times if _file((d := self.case / x / region / "polyMesh") / "boundary")]
            self.homes[region] = [(float(x) if x != "constant" else -math.inf, d) for x, d in found]
        return next((d for x, d in self.homes[region] if x <= float(t)), None)

    def pieces(self, path: str) -> list[Path | None]:
        """A file in every processor directory."""
        p = Path(path)
        return [_piece(root / p.parent, p.name) for root in _beside(self.procs, p.parts[0])]

    def age(self, path: str) -> float:
        """When it was last written in any of them. Programs write all pieces, but may change only one."""
        return max(map(_age, self.pieces(path)))

    def _brought(self, path: str) -> list[_Call]:
        """The calls of reconstructPar that have written a file of the case."""
        t, *folders, name = path.split("/")
        region = _top(path)
        cloud = next((folders[i + 1] for i, x in enumerate(folders[:-1]) if x.lower() == "lagrangian"), None)
        name = _in_region(region, f"cloud {cloud}" if cloud else name)
        return [c for c in self.calls if name in c.wrote.get(t, ())]

    def joined(self, path: str, age: float) -> float:
        """When reconstructPar has last brought a file into the case that is of this age in processor*/."""
        # What is in the record has already been compared with the logs that are.
        calls = [c for c in self._brought(path) if path not in self.files or _checksum(c.log, _sign(c.log)) not in self.joins]
        return max((c.when for c in calls if c.when >= age - CLOCK), default=-math.inf)

    def misfit(self, path: str, own: Path) -> bool:
        """Whether a field of the case is from before its mesh was put together. That numbers the cells rank by rank, so that values in the old
        order belong to other cells now, even if there are as many."""
        t, _, name = path.partition("/")
        if _age(own) > self.numbered + CLOCK or (home := self.home(t, self.region(name))) is None:
            return False
        made, at = _age(_file(home / "faces")), home.relative_to(self.case).parts[0]  # a solver may have made the mesh of a time, some while after the field
        joined = self.put_together if at == "constant" else self.joins_of.get(at, -math.inf)
        if not _age(own) + CLOCK < made <= joined + CLOCK or any(c.when >= made for c in self._brought(path)):
            return False
        return _uneven(own, _sign(own))

    def fits(self, path: str) -> bool:
        """Whether the pieces of a field have a value for every cell and an entry for every patch of the mesh in processor*/. If a mesher has left
        them as they were, no program can read them any more."""
        t, _, name = path.partition("/")
        region = self.region(name)
        for p in _beside(self.procs, t):
            piece, home = _piece(p / t, name), _mesh_for(p, t, region)
            if not piece or not home or not _plain(p) or not _ON_MESH.search(_head(piece)):
                continue
            if (n := _values_of(piece)) is not None and n not in (1, (mesh.sizes(home) or {}).get("nCells", n)):
                return False
            there = _patch_types(piece, _sign(piece) or (0, 0))
            patches = mesh.read_boundary(p, region.as_posix() if region != Path() else None, home.relative_to(p).parts[0]) or []
            if there is not None and not all(mesh.match(b["name"], there, mesh.groups(b)) for b in patches if not re.match("processor|nonConformal|empty", b["type"] or "")):
                return False
        return True

    def region(self, name: str) -> Path:
        """The folder of the region that a field belongs to, by its path in a time directory."""
        folder = Path(name).parent
        return folder if ((_beside(self.procs, "constant") or [self.case])[0] / "constant" / folder / "polyMesh").is_dir() else Path()

    def changed(self, path: str, own: Path | None, split: Path | None) -> str | None:
        """On which side a file was changed since: 'case', 'processor', 'both' or '' (neither). None if that cannot be told."""
        was = self.files.get(path)
        if was == _AGAIN:
            return "case"
        every = was is not None or path.startswith((f"{self.start}/", "constant/"))
        pieces = self.pieces(path) if every else [split]
        same_own, same_split = (_is([own], was[0]), _is(pieces, was[1])) if was else (False, False)
        if same_own and any(not _is([_file(self.case / p)], stamp) for p, stamp in self.includes.get(path, {}).items()):
            same_own = False
        if same_own and same_split:
            return ""
        age = max(map(_age, pieces))
        if own and split and (when := self.joined(path, age)) > 0:
            return "" if _age(own) <= when + CLOCK else "case"
        if own and _age(own) > age + CLOCK and not (same_own and _hash([_sign(own)])[0] == was[0][0]):  # written again, maybe as it was
            if split and _restored(self.case, path, own):
                return "case"
            if not same_split and "polyMesh/" in path:
                same_own = False  # blockMesh made the same mesh after a mesher had gone on from it in parallel
        if not was:
            return None
        return "case" if same_split else "processor" if same_own else "both"

    def note_mesh(self) -> None:
        """After a mesh that was made in parallel has been put together, both sides have it. That can only be told until another is made there."""
        joined, new = self.put_together + CLOCK, {}
        for d in _mesh_dirs(self.case) if self.files else ():
            files = {(d / n).relative_to(self.case).as_posix(): _file(d / n) for n in [*_MESH_FILES, *_zone_files(self.case, d)]}
            brought = {k: p for k, p in files.items() if p and any(self.pieces(k)) and self.age(k) - CLOCK <= _age(p) <= joined}
            stale = {k: p for k, p in brought.items() if self.changed(k, p, self.pieces(k)[0]) != ""}
            if stale and _same_mesh(self.case, self.procs, _region_of(d)):
                new |= {k: [_stamp([p]), _stamp(self.pieces(k))] for k, p in stale.items()}
        if new:
            self.files |= new
            self.save()

    def note_times(self) -> None:
        """Before a program changes files in processor*/: take down when those of the case were written that have the same content as ever.
        Later that tells whether they were written once more, which their times alone do not if the clock is set back meanwhile."""
        new = {}
        for k, was in self.files.items():
            if was != _AGAIN and _is([own := _file(self.case / k)], was[0]) and _is(self.pieces(k), was[1]) and (stamp := _stamp([own])) != was[0]:
                new[k] = [stamp, was[1]]
        if new:
            self.files |= new
            self.save()

    def covers(self, t: str) -> bool:
        return any(k.startswith(f"{t}/") for k in self.files)

    def save(self) -> None:
        splits = sorted(x for x in _splits(self.case) if x is not None)
        data = {
            "splits": splits, "joins": self.joins, "dividing": self.dividing, "files": self.files, "includes": self.includes,
            "folder": _inode(self.procs[0]),
        }
        try:
            _write(self.record, json.dumps(data).encode())
        except OSError:  # written by root in a container; then the times have to tell
            pass

    def same(self, path: str, own: Path, sure: bool, once: bool) -> bool:
        """Whether the pieces of a field in processor*/ hold what the case has. If they are `sure` to have been changed, every value
        has to be the same; if only their times say so, what cannot be compared (a macro, a pattern for patches) does not count.

        This takes a while for big files, so with `once` it is not tried again after a field was found to differ (its neighbours
        are from the same run), and never for long."""
        now = time.monotonic()
        if self.until == math.inf:
            self.until = now + 10
        if now > self.until or (once and self.differs):
            return False
        try:
            verdict = self._compare(path, own, 0 if sure else 6e-6)  # 6 digits are what OpenFOAM writes by default
        except (OSError, EOFError, ValueError, LookupError, TypeError, AttributeError):
            verdict = False
        same = verdict is True or (verdict is None and not sure)
        self.differs |= once and not same
        return same

    def _compare(self, path: str, own: Path, rtol: float) -> bool | None:
        t, _, name = path.partition("/")
        kind = _ON_MESH.search(_head(own))
        procs = _beside(self.procs, t)
        if not kind or not _plain(procs[0]) or "lagrangian" in name.lower():
            return False
        region = self.region(name)
        parts = [q for p in procs if (q := _piece(p / t, name)) and (not _cut(q) or _cut(own))]  # otherwise the decomposition was interrupted
        meshes = [_mesh_for(root, t, region) for root in (self.case, *procs)]
        addressing = {b"vol": "cell", b"surface": "face", b"point": "point"}[kind.group(1)] + "ProcAddressing"
        key = (rtol, *((p, _sign(p)) for p in (own, *parts)), *(_sign(_file(d / n)) for d in meshes if d for n in ("boundary", addressing, "faceProcAddressing")))
        if key not in _COMPARED:
            if len(_COMPARED) > 5000:
                _COMPARED.clear()
            _COMPARED[key] = self._equal(own, parts, meshes[0], dict(zip(procs, meshes[1:], strict=True)), addressing, rtol)
        return _COMPARED[key]

    def _equal(self, own: Path, parts: list[Path], mesh_dir: Path | None, meshes: dict[Path, Path | None], addressing: str, rtol: float) -> bool | None:
        verdict: bool | None = True if parts else False
        whole, mine, of_mine = fields.entries(own)
        for part in parts:
            inner, theirs, of_theirs = fields.entries(part)
            at = next(d for p, d in meshes.items() if part.is_relative_to(p))
            if whole is None or inner is None:
                return False
            if len(whole) > 1:
                which = self._labels(at / addressing)
                if addressing.startswith("face"):  # the inner faces come first
                    n = len(inner) if len(inner) != 1 else mesh.sizes(at)["nInternalFaces"]
                    which = np.abs(which[:n]) - 1
                if len(inner) not in (1, len(which)):
                    return False
                values = whole[which]
            else:
                values = whole
            if not np.allclose(values, inner, rtol=rtol, atol=0, equal_nan=True):
                return False
            for patch in mine.keys() | {n for n in theirs if not re.match(r"procBoundary|nonConformalProcessor", n)}:
                if patch in theirs and _made_up(theirs[patch].get("type"), mine.get(mesh.match(patch, mine) or "", {}).get("type")):
                    continue
                if patch not in mine or patch not in theirs:
                    same = None  # in the case there may be a pattern
                else:
                    def pick(values: np.ndarray, patch: str = patch, at: Path | None = at) -> np.ndarray:
                        if len(values) == 1:
                            return values
                        first, _ = mesh.ranges(mesh_dir)[patch]
                        start, n = mesh.ranges(at)[patch]
                        which = np.abs(self._labels(at / "faceProcAddressing")[start : start + n]) - 1 - first
                        if np.any(which < 0):
                            raise IndexError(patch)  # the addressing is that of another mesh
                        return values[which]

                    same = _same_entry(mine[patch], theirs[patch], of_mine, of_theirs, pick if not addressing.startswith("point") else None, rtol)
                if same is False:
                    return False
                verdict = verdict and same
        return verdict

    def _labels(self, p: Path) -> np.ndarray:
        if p not in self.labels:
            found = fields.labels(_file(p) or p)
            if found is None:
                raise ValueError(p.name)
            self.labels[p] = found
        return self.labels[p]


_COMPARED: dict[tuple, bool | None] = {}
_ON_MESH = re.compile(rb"\bclass\s+(vol|surface|point)\w+Field\b")  # and not those of a finite-area mesh or a cloud


def _top(path: str) -> str:
    """The region of a field by its path from the case; none for the main mesh."""
    folders = path.split("/")[1:-1]
    return folders[0] if folders and folders[0] not in ("lagrangian", "Lagrangian", "finite-area") else ""


def _same_entry(mine, theirs, of_mine: Callable, of_theirs: Callable, pick: Callable | None, rtol: float) -> bool | None:
    """Whether an entry of a boundary condition is the same in the case and in its piece for a rank; None if that cannot be told."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        if mine.get("type") != theirs.get("type"):
            return False
        found = [_same_entry(mine[k], theirs[k], of_mine, of_theirs, pick, rtol) for k in mine.keys() & theirs.keys()]
        return False if False in found else None if None in found or mine.keys() != theirs.keys() else True
    if isinstance(mine, dict) or isinstance(theirs, dict):
        return None
    a, b = of_mine(mine), of_theirs(theirs)
    if a is not None and b is not None:
        if not len(b):
            return True  # this rank has no face of the patch
        if len(a) > 1:
            if pick is None:
                return None
            a = pick(a)
        return bool(np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)) if len(b) in (1, len(a)) or len(a) == 1 else False
    x, y = (re.sub(r"([()\[\]])", r" \1 ", v).split() for v in (str(mine), str(theirs)))
    if "<BIN" in f"{mine} {theirs}":
        return None
    if x == y and a is None and b is None:
        return True
    if len(x) != len(y) or re.search(r"[$#]", f"{mine} {theirs}"):
        return None
    pairs = [(_number(v), _number(w)) for v, w in zip(x, y, strict=True) if v != w]
    if any(None in pair for pair in pairs):
        return None  # `yes` is `true`
    return all(math.isclose(*pair, rel_tol=rtol) for pair in pairs)


def _made_up(theirs: str | None, mine: str | None) -> bool:
    """Whether a patch only has the type `calculated` in processor*/, which createBaffles gives to new ones, while the case has a condition for it."""
    return theirs == "calculated" and mine not in (None, "calculated")


def _number(word: str) -> float | None:
    try:
        return float(word)
    except ValueError:
        return None


def _restored(case: Path, path: str, own: Path) -> bool:
    """Whether a field of the case is as restore0Dir makes it."""
    first = case / "0.orig" / path.removeprefix("0/")
    return path.startswith("0/") and first.is_file() and _checksum(first, _sign(first)) == _checksum(own, _sign(own))


def remember(case: Path) -> None:
    """Take down which fields of the first and the last time (and of others in the record) have been reconstructed: before their log
    is replaced, before one of them is edited, or in case somebody copies the case without the times of its files."""
    joined = _joining_call(case)
    if joined and joined.log.name.endswith(".1"):  # the next one of its name would replace it, and with it what misfit() needs
        with contextlib.suppress(OSError):
            when = joined.log.stat().st_mtime_ns
            _write(kept := case / "log.mesh-joined", joined.log.read_bytes())
            os.utime(kept, ns=(when, when))
    procs = fields.processor_dirs(case)
    times = split_times(procs)
    if not times or not (known := _Known(case, procs)).calls or known.dividing is not None:
        return
    known.note_mesh()
    logs = [x for c in known.calls if (x := _checksum(c.log, _sign(c.log))) is not None]
    if {*logs} <= {*known.joins}:
        return
    new = {}
    for t in {times[0], times[-1], *(k.partition("/")[0] for k in known.files)} & {*times}:
        have = _data(case / t)
        for n in _divided_data(procs, t):
            path, own, was = f"{t}/{n}", have.get(n), known.files.get(f"{t}/{n}")
            if own and not (was and was != _AGAIN and _is([own], was[0]) and _is(known.pieces(path), was[1])):
                if known.joined(path, known.age(path)) >= _age(own) - CLOCK:
                    new[path] = [_stamp([own]), _stamp(known.pieces(path))]
                    known.includes.pop(path, None)
    known.files |= new
    known.joins = logs
    known.save()


# ---------------------------------------------------------------- what exists only in processor*/


@dataclass
class Unique:
    """What only the processor directories hold. `fields` by time; `start` is the time that was decomposed."""

    mesh: bool = False
    meshes: list[str] = field(default_factory=list)  # times with a mesh of their own
    zones: list[str] = field(default_factory=list)  # files with zones and sets of a mesh that the case has
    fields: dict[str, list[str]] = field(default_factory=dict)
    absent: list[str] = field(default_factory=list)  # times the case has no directory for
    start: str | None = None
    old: bool = False  # the results are from an earlier run than those in the case
    replaced: bool = False  # the case has got another mesh since
    unfinished: int = 0  # the number of ranks, if edited fields were being divided when that was interrupted
    bare: bool = False  # openfoam.com's meshers leave out the addressing, even if the mesh stays as it was; reconstructPar needs it
    uneven: list[str] = field(default_factory=list)  # initial fields of the case with a value for every cell of the mesh it had before
    unfit: list[str] = field(default_factory=list)  # paths of initial fields that a mesher has left behind in processor*/, see _Known.fits()
    misfits: set[str] = field(default_factory=set)  # those of `fields`, as paths, that are in the case in the order of its earlier mesh
    edited: list[str] = field(default_factory=list)  # fields that were edited in the case, and that reconstructPar would write over
    continued: bool = False  # the case has gone on in serial from the last time in processor*/
    not_numbered: bool = False  # a mesh that both have lacks its addressing: reconstructPar can only do the later times
    alone: str = ""  # the region of the mesh, if "all regions" leaves it out: the main one beside others, or one that is not listed
    joint: str = ""  # the option for reconstructPar if initial fields are in one file for all ranks, beside older ones in processor0, ...
    apart: list[str] = field(default_factory=list)  # times that only the case has, with fields that have a value for every cell
    stale: list[str] = field(default_factory=list)  # times for which the case has a mesh of an earlier run, and processor*/ none
    remeshed: list[str] = field(default_factory=list)  # times for which both have one, that in the case being older
    lost: list[str] = field(default_factory=list)  # times after the first that only the case has

    def __bool__(self) -> bool:
        return self.mesh or bool(self.meshes or self.zones or self.fields or self.unfit)

    def __str__(self) -> str:
        parts = ["a mesh that was made in parallel (e.g. by snappyHexMesh)"] if self.mesh else []
        if self.meshes:
            parts.append(f"a mesh at time {', '.join(self.meshes[:5])}{', ...' if len(self.meshes) > 5 else ''}")
        if self.zones:
            parts.append(f"zones or sets that were made in parallel ({', '.join(self.zones[:5])})")
        if self.absent:
            parts.append(f"results for times {self.absent[:5]}{'...' if len(self.absent) > 5 else ''}")
        for t, names in self.fields.items():
            if t not in self.absent:
                what = "initial fields that were changed in parallel" if t == self.start else "newer results"
                if all(f"{t}/{n}" in self.misfits for n in names):
                    what = "fields that fit the mesh since it was put together, while those of the case are in the old order of the cells"
                parts.append(f"{what} ({', '.join(names[:5])}{', ...' if len(names) > 5 else ''} at time {t})")
        if self.unfit:
            parts = [*parts[:2], f"initial fields that were changed in parallel before the mesh was ({', '.join(self.unfit[:5])})"]
        return " and ".join(parts[:3])

    def _joins(self) -> list[tuple[str, list[str]]]:
        """The calls of reconstructPar that bring the fields: their options, and which edited fields of the case they write over. Files that need
        not be written are left alone, if that is possible: reconstructPar puts values for the macros, includes and patterns in the initial fields."""
        first = [] if self.start is None else sorted({*self.fields.get(self.start, []), *([] if self.old else self.uneven)})
        later = {} if self.old else {t: names for t, names in self.fields.items() if t != self.start}
        edited = {t: [p for p in self.edited if (p.partition("/")[0] == self.start) == t] for t in (True, False)}  # those of the start, and others
        out, start_too = [], False
        if later:
            names, others = {n for found in later.values() for n in found}, {p.partition("/")[2] for p in edited[False]}
            careful = bool(others or self.continued) and not (self.mesh or self.meshes or self.bare)  # reconstructParMesh numbers the cells again
            if (careful or self.not_numbered) and {*later} <= {*self.absent}:
                out.append((" -newTimes", []))
            elif careful and names.isdisjoint(others) and _only(names):
                out.append((_only(names), []))
            else:
                start_too = float(self.start or 0) != 0
                out.append((self.joint if start_too else "", edited[False] + (edited[True] if start_too else [])))
        if first and not start_too:
            # One call for each region: those whose fields a mesher has got undivided cannot all be read by reconstructPar.
            groups: dict[str, list[str]] = {}
            for n in first:
                region, _, name = n.rpartition("/")
                groups.setdefault(region, []).append(name)
            if self.start in self.absent or not all(r == _top(f"0/{r}/x") and re.fullmatch(r"[\w.-]*", r) for r in groups):
                groups = {"": first}  # clouds and others that cannot be asked for by name
            for region, names in groups.items():
                only = _only(names) if self.start not in self.absent else ""
                at = f" -region {region or 'region0'}" if region or len(groups) > 1 else ""
                over = [p for p in edited[True] if (not at or _top(p) == region) and (not only or p.partition("/")[2] in first)]
                out.append((f"{at}{'' if float(self.start) else ' -withZero'} -time {self.start}{only}{self.joint}", over))
        return out

    def advice(self, com: bool) -> str:
        """The commands that bring it into the case, one after the other."""
        main = f" -region {self.alone}" if self.mesh and self.alone else ""
        calls = [f"reconstructPar{options}" for options, _ in self._joins()]
        if com and (self.mesh or self.meshes or self.bare):
            calls.insert(0, f"reconstructParMesh{' -constant' if self.mesh or self.bare else ''}{main}")
        elif self.mesh:
            if not main and calls[:1] == ["reconstructPar"]:
                calls.pop(0)  # with -constant it brings the results as well
            calls.insert(0, f"reconstructPar -constant{main}")
        return ", then ".join(calls or ["reconstructPar"]) + ("," if len(calls) > 1 else "")

    def in_the_way(self, com: bool) -> list[str]:
        """Times for which the case has a mesh of an earlier run, on which reconstructPar fails. (reconstructParMesh writes some of them again.)"""
        return sorted({*self.stale, *([] if com else self.remeshed)}, key=float)

    def remake(self) -> str:
        """What to do about fields that fit no mesh."""
        return (
            f"{', '.join(self.unfit[:5])} in processor*/ cannot be kept: too few values, or no entry for a new patch, so that no program can read it. Make it "
            "again for the new mesh: give it a uniform internalField and an entry for every patch in the case, then run e.g. setFields."
        ) if self.unfit else ""

    def ways(self, com: bool) -> str:
        """How to go on without losing it, and how to drop it."""
        drop = "clean_case(processor_only=true, discard_processor_data=true)"
        copy = "copy the case (create_case with include_results=true)"
        if self.unfinished:
            return (
                f"Edited fields were being divided when that was interrupted: run checkMesh with np={self.unfinished} first, which finishes it, and try "
                f"this again. To drop what is in processor*/, use {drop}."
            )
        if self.replaced:
            return (
                f"The case has got another mesh since, on which reconstructPar cannot work. To keep what is in processor*/, {copy}: the tools read "
                f"it from there. To drop it here, use {drop}."
            )
        if self.old and not self.mesh and not self.zones and self.start not in self.fields:
            return (
                f"That is from an earlier run; the case itself has the newer results. {drop} removes it. Do not run reconstructPar here, it would "
                f"write the old results over the new ones: to keep them, {copy} and run it in the copy."
            )
        keep = [f"run {self.advice(com)} first"] if self.mesh or self.meshes or self.fields else []
        if not keep and not self.zones:
            return f"{self.remake()} Before that, use {drop}."
        if keep and (stale := self.in_the_way(com)):
            return f"To keep that, {_outdated_mesh(stale, self.lost)}, then run {self.advice(com)}. To drop it, use {drop}."
        if self.zones:
            keep.append("run what made the zones (topoSet, createZones, ...) once more without np, which makes them in the case")
        over = [p for _, found in self._joins() for p in found]
        again = (
            f" reconstructPar also writes {', '.join(over[:6])}{', ...' if len(over) > 6 else ''}, edited in the case since, as processor*/ has "
            "it: repeat your edit afterwards, in the field itself and not in a file it includes."
        ) if over else ""
        remake = f" {self.remake()}" if self.unfit else ""
        if self.apart and (self.mesh or self.bare):
            again += (
                f" As {_joiner(com)} numbers the cells anew, the fields of time {', '.join(self.apart[:5])}{', ...' if len(self.apart) > 5 else ''}, which only the "
                "case has, will not fit the mesh any more, and OpenFOAM does not notice that: make initial fields again afterwards (a uniform internalField, then "
                "e.g. setFields), and copy the case first if you need the results."
            )
        return f"To keep that, {' and '.join(keep)}.{again}{remake} To drop it, use {drop}" + (", which also deletes that mesh." if self.mesh or self.meshes else ".")


def _joiner(com: bool) -> str:
    """The program that puts a mesh together."""
    return "reconstructParMesh" if com else "reconstructPar"


def _only(names: Collection[str]) -> str:
    """The option for these fields alone, unless there are too many or some belong to regions or clouds."""
    return f" -fields '({' '.join(sorted(names))})'" if len(names) <= 8 and all(re.fullmatch(r"[\w.]+", n) for n in names) else ""


def _copy_first(lost: list[str]) -> str:
    """To begin an advice to clean the case with, if it has results that processor*/ does not have."""
    return (
        f"copy the case (create_case with include_results=true), as its results for time {', '.join(lost[:5])}{', ...' if len(lost) > 5 else ''} are not in "
        "processor*/, then "
    ) if lost else ""


def _outdated_mesh(times: list[str], lost: list[str]) -> str:
    return (
        f"{_copy_first(lost)}run clean_case(keep_processor=true) first: the case still has the mesh of an earlier run at time {', '.join(times[:5])}, which "
        "reconstructPar would use (that removes the results in the case, not those in processor*/)"
    )


def _other_size(case: Path, procs: list[Path], region: str | None) -> bool:
    """Whether the meshes in processor*/ have more or fewer cells together than that of the case."""
    if not _plain(procs[0]):
        return False  # collated files tell the size of the first part only
    parts = [(mesh.mesh_size(p, region) or {}).get("nCells") for p in procs]
    whole = (mesh.mesh_size(case, region) or {}).get("nCells")
    return None not in parts and whole is not None and sum(parts) != whole


def _same_mesh(case: Path, procs: list[Path], region: str | None) -> bool:
    """Whether the pieces in processor*/ make up the mesh of the case, as after they were put together."""
    procs, folder = _beside(procs, "constant"), mesh.polymesh_dir(Path(), region)
    whole, part = _file(case / folder / "faces"), _file(procs[0] / folder / "faces")
    if whole is None or part is None or _other_size(case, procs, region):
        return False
    pieces = tuple(tuple(_file(p / folder / n) for n in _PIECE) for p in procs)
    mine = tuple(_file(case / folder / n) for n in _PIECE[:3])
    if _plain(procs[0]) and all(mine) and all(map(all, pieces)):
        try:
            return _made_up_of(mine, pieces, tuple(_sign(p) for files in (mine, *pieces) for p in files))
        except _CUT_OFF:
            return False
        except ValueError:  # the addressing is that of an earlier mesh
            pass
    return _age(part) <= min(_age(whole), _put_together(case)) + CLOCK


_CUT_OFF = (OSError, EOFError, zlib.error)  # a compressed file that is still being written, or whose program was stopped at that
_PIECE = ("points", "owner", "boundary", "pointProcAddressing", "cellProcAddressing", "faceProcAddressing")


@functools.lru_cache(64)
def _made_up_of(whole: tuple[Path, ...], pieces: tuple[tuple[Path, ...], ...], _signs: tuple) -> bool:
    """Whether points, cells, faces and patches of the case are where the addressing of the pieces says: reconstructPar goes by it.
    renumberMesh keeps the points and changes the order of the rest."""

    def labels(p: Path, below: int) -> np.ndarray:
        found = fields.labels(p)
        if found is None or (len(found) and np.abs(found).max() > below):
            raise ValueError
        return found

    points, owner, patches = fields.points(whole[0]), labels(whole[1], sys.maxsize), mesh.ranges(whole[2].parent)
    for piece in pieces:
        own = fields.points(piece[0])
        which = labels(piece[3], len(points) - 1)
        if len(which) != len(own):
            raise ValueError
        if not np.allclose(points[which], own, rtol=1e-5, atol=1e-9 * float(np.ptp(points, axis=0).max())):
            return False
        faces, cells = labels(piece[5], len(owner)), labels(piece[4], sys.maxsize)
        mine = labels(piece[1], len(cells) - 1)
        if len(mine) != len(faces):
            raise ValueError
        kept = faces > 0  # the others are turned round, so that their owner is a cell of another rank
        if not np.array_equal(owner[faces[kept] - 1], cells[mine[kept]]):
            return False
        for name, (start, n) in mesh.ranges(piece[2].parent).items():
            if n and name in patches:
                first, count = patches[name]
                at = np.abs(faces[start : start + n]) - 1 - first
                if at.min() < 0 or at.max() >= count:
                    return False
    return True


def _same_patches(case: Path, procs: list[Path], region: str | None) -> bool:
    """Whether the mesh in processor*/ has the patches of the case, apart from the cuts between the ranks."""
    own, split = mesh.read_boundary(case, region), mesh.read_split(_beside(procs, "constant"), region)[0]
    if not own or not split:
        return True  # cannot be told

    def patches(found: list[dict]) -> list[tuple]:
        # Faces of coupled patches may be among those cuts.
        return [
            (b["name"], b["type"], None if re.match("cyclic|nonConformal", b["type"] or "") else b["nFaces"])
            for b in found if not re.match("processor|nonConformalProcessor", b["type"] or "")
        ]

    return patches(own) == patches(split)


def newer_mesh(case: Path, procs: list[Path], known: _Known | None = None) -> bool:
    """Whether processor*/ holds a mesh that was made in parallel and is not in the case."""
    return next(_newer_meshes(case, procs, known), False) is not False


def _newer_meshes(case: Path, procs: list[Path], known: _Known | None = None) -> Iterator[str | None]:
    """The regions of which it does; None is the main mesh."""
    if not procs:
        return
    known, root = known or _Known(case, procs), _beside(procs, "constant")[0]
    for folder in _mesh_dirs(root):
        own, region = folder.relative_to(root), _region_of(folder)
        split = _file(folder / "faces")
        if split is None:
            continue
        if _file(case / own / "faces") is None:
            yield region
            continue
        sides = {known.changed(f"{own.as_posix()}/{n}", _file(case / own / n), _file(folder / n)) for n in _MESH_FILES}
        if sides <= {"", "case"}:
            continue
        # decomposePar writes the addressing right after the mesh it splits; a mesher running in parallel replaces the
        # faces and leaves the addressing behind (or removes it).
        addressing = _file(folder / "cellProcAddressing")
        divided = addressing and _age(split) <= _age(addressing) + CLOCK
        if None in sides and divided and (_age(_file(case / own / "faces")) > _age(split) or not _other_size(case, procs, region)):
            continue
        if not _same_mesh(case, procs, region) or not _same_patches(case, procs, region):
            yield region


_MESH_FILES = ("points", "faces", "boundary")
_ZONES = ("cellZones", "faceZones", "pointZones")


def _zone_files(case: Path, *folders: Path) -> list[str]:
    """Files with zones and with the sets that the user makes; checkMesh writes others."""
    asked = b"\n".join(p.read_bytes() for g in ("topoSetDict*", "*/topoSetDict*") for p in (case / "system").glob(g) if p.is_file())
    sets = {p.name.removesuffix(".gz") for f in folders for p in (f / "sets").glob("*") if p.is_file()}
    return [*_ZONES, *(f"sets/{n}" for n in sorted(sets) if re.search(rb"\b" + re.escape(n.encode()) + rb"\b", asked))]


def _zone_names(p: Path | None) -> set[bytes]:
    if p is None or p.parent.name == "sets":
        return {p.name.encode()} if p else set()
    data = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    return set(re.findall(rb"^[ \t]*([\w.:-]+)\s*\{", data, re.M)) - {b"FoamFile"}


def newer_zones(case: Path, procs: list[Path], known: _Known) -> list[str]:
    """Zones and sets that were made in parallel, for a mesh that the case has."""
    out = []
    roots = [procs[0], *([procs[-1]] if _plain(procs[0]) != _plain(procs[-1]) else [])]
    for root, folder in [(p, d) for p in roots for d in _mesh_dirs(p)]:
        rel = folder.relative_to(root).as_posix()
        until = _age(_file(folder / "cellProcAddressing")) + CLOCK
        for name in _zone_files(case, folder):
            own, split = _file(case / rel / name), _file(folder / name)
            made = _zone_names(split)
            side = known.changed(f"{rel}/{name}", own, split) if made else ""
            if side in ("", "case") or (side != "processor" and own and (_age(own) > _age(split) or _age(split) <= until)):
                continue  # divided, or made again in the case
            if side == "processor" or not made <= _zone_names(own):
                out.append(name)
    return out


def _from_before(case: Path, procs: list[Path], folder: Path) -> bool:
    """Whether a mesh in a time directory of processor*/ is the one that the case has from an earlier time: openfoam.com's decomposePar puts it
    into the time that it divides."""
    t, home = folder.parts[0], _mesh_for(case, folder.parts[0], Path(*folder.parts[1:-1]))
    mine = tuple(_file(home / n) for n in _PIECE[:3]) if home else ()
    pieces = tuple(tuple(_file(p / folder / n) for n in _PIECE) for p in _beside(procs, t))
    if not mine or not _plain(procs[0]) or not all(mine) or not all(map(all, pieces)):
        return False
    with contextlib.suppress(ValueError, *_CUT_OFF):
        return _made_up_of(mine, pieces, tuple(_sign(p) for files in (mine, *pieces) for p in files))
    return False


def newer_meshes(case: Path, procs: list[Path]) -> list[str]:
    """Times for which processor*/ holds a mesh that the case lacks: from adaptive refinement, or a mesher without -overwrite.
    (Of a mesh that only moves there are the points, which reconstructPar brings along.)"""

    def only_there(root: Path, p: Path) -> bool:
        own, addressing = _file(case / p.relative_to(root).with_name("faces")), _file(p.with_name("cellProcAddressing"))
        divided = (own or _from_before(case, procs, p.parent.relative_to(root))) and _age(p) <= _age(addressing) + CLOCK  # or put together, which writes the addressing anew
        return not divided and _age(own) < _age(p) - CLOCK

    found = {t: [p for g in ("polyMesh", "*/polyMesh") for p in _first(procs, t).glob(f"{g}/faces*")] for t in split_times(procs)}
    return [t for t, files in found.items() if any(only_there(_first(procs, t).parent, p) for p in files if p.name in ("faces", "faces.gz"))]


def _divided(case: Path, procs: list[Path]) -> tuple[float, bool]:
    """Until when decomposePar wrote the fields of the start time (files that are newer were changed in parallel), and
    whether that is certain."""
    addressing = max((_age(p) for d in _mesh_dirs(_beside(procs, "constant")[0]) for p in d.glob("cellProcAddressing*")), default=-math.inf)
    log = _finished(case, "decomposePar")
    if log > 0 and max(log, _finished(case, "reconstructParMesh")) >= addressing - CLOCK:  # which writes new addressing
        return log, True
    return (addressing + 60 if addressing > 0 else math.inf), False  # its log is gone; the fields come soon after the addressing


def _left(case: Path, procs: list[Path], t: str, start: str, known: _Known | None = None) -> list[str]:
    """Fields in processor*/<t> that the case lacks or has in an older version."""
    known = known or _Known(case, procs)
    have, split = _data(case / t), _divided_data(procs, t)
    # Fields that are kept with a cloud, such as MPPIC's theta, are written for restarts; reconstructPar does not know them.
    split = {n: p for n, p in split.items() if n in have or not ("lagrangian/" in n and re.search(rb"\bclass\s+vol\w+Field", _head(p)))}
    whole = (case / t).is_dir()
    until, certain = _divided(case, procs) if t == start else (0.0, False)

    newest = max(map(_age, have.values()), default=-math.inf)
    killed = t != start or any(c is None for c in _joining(case))

    def only_there(n: str, p: Path) -> bool:
        own, path = have.get(n), f"{t}/{n}"
        if own and killed and _broken(own, _sign(own), _age(own) >= newest - CLOCK) and not _cut(p):
            return True  # reconstructPar was stopped while it wrote this
        if own and known.misfit(path, own) and not known.same(path, own, sure=True, once=t != start):
            known.misfits.add(path)
            return True
        side = known.changed(path, own, p)
        if side in ("", "case"):
            return not whole
        age = known.age(path) if t == start else _age(p)
        if own is None:
            if t != start or not whole:
                return True
            return (not _computed(p) or _made_by_expression(case, n)) and (side is not None or not certain or age > until + CLOCK)
        if side is None:  # nothing is known about it
            since = until if t == start and (certain or not _plain(_beside(procs, t)[0])) else _age(own)
            if age <= since + CLOCK:
                return False
        return not known.same(path, own, sure=side is not None, once=t != start)

    found = sorted(n for n, p in split.items() if only_there(n, p))
    if t != start:
        return found
    found = [n for n in found if n.split("/")[-1] not in _BY_PRODUCTS and not _copied(case, known, f"{t}/{n}")]
    known.unfit |= {f"{t}/{n}" for n in found if (n in have or f"{n}.orig" in have) and not known.fits(f"{t}/{n}")}
    return [n for n in found if f"{t}/{n}" not in known.unfit]


def _joining(case: Path) -> list[_Call | None]:
    """The calls of reconstructPar of which there are logs; None for one that did not come to its end."""
    return [_call(p, sign) for p in case.glob("log.reconstructPar*") if p.is_file() and "ParMesh" not in p.name and (sign := _sign(p))]


@functools.lru_cache(1 << 16)
def _broken(p: Path, _sign: tuple[int, int], thorough: bool) -> bool:
    """Whether a program was stopped while it wrote this field. Compressed files are read to their end for that, if it has to be `thorough`."""
    try:
        if p.suffix != ".gz":
            return _cut(p)
        if thorough:
            with gzip.open(p, "rb") as f:
                while f.read(1 << 22):
                    pass
    except EOFError:
        return True
    except (OSError, zlib.error):
        pass
    return False


@functools.lru_cache(1 << 12)
def _uneven(p: Path, _sign: tuple[int, int]) -> bool:
    """Whether a field has a value for every cell or face."""
    try:
        with gzip.open(p, "rb") if p.suffix == ".gz" else open(p, "rb") as f:
            return b"nonuniform" in f.read()
    except (OSError, EOFError):
        return False


def _values_of(p: Path) -> int | None:
    """How many values for cells a field has: 1 if it is uniform, None if that does not apply or cannot be told."""
    if not re.search(rb"\bclass\s+vol\w+Field\b", _head(p)):
        return None
    try:
        values = fields.entries(p)[0]
    except (OSError, EOFError, ValueError, LookupError):
        return None
    return None if values is None else len(values)


def _made_by_expression(case: Path, name: str) -> bool:
    """Whether setExprFields makes a field. It has `calculated` patches then, like fields that programs compute for output."""
    asked = [p for g in ("setExprFieldsDict*", "*/setExprFieldsDict*") for p in (case / "system").glob(g)] + [*case.glob("log.setExprFields*")]
    made = rb"(?:\bfield\s+|\bSet new field: )" + re.escape(name.split("/")[-1].encode()) + rb"\b"
    return any(re.search(made, p.read_bytes()) for p in asked if p.is_file())


_COUPLING = b'\n    #includeEtc "caseDicts/setConstraintTypes"\n'  # what couple() adds


def _copied(case: Path, known: _Known, path: str) -> bool:
    """Whether a file in processor*/ is only a copy of one in the case, as `restore0Dir -processor` makes them."""

    def copy(split: Path | None, own: Path) -> bool:
        if not split or own.suffix != split.suffix or not 0 <= split.stat().st_size - own.stat().st_size <= len(_COUPLING):
            return False
        return split.read_bytes().replace(_COUPLING, b"") == own.read_bytes().replace(_COUPLING, b"")

    sources = [_file(case / path), _file(case / "0.orig" / path.partition("/")[2])]
    return any(own and all(copy(p, own) for p in known.pieces(path)) for own in sources)


def _not_numbered(case: Path, procs: list[Path]) -> bool:
    """Whether a mesh in a time directory, which the case has as well, has lost its addressing: openfoam.org's solvers remove it if they go on from
    that time and refine in their first step. reconstructPar cannot start from that time then, but from the later ones."""
    return any(
        not _file(d / "pointProcAddressing") and _file(d / "faces") and _file(case / d.relative_to(_first(procs, t).parent) / "faces")
        for t in split_times(procs) for g in ("polyMesh", "*/polyMesh") for d in _first(procs, t).glob(g)
    )


def merging(case: Path, procs: list[Path], com: bool) -> str:
    """The commands that bring the newest results into the case, as far as the meshes tell: unreconstructed() goes through all fields."""
    if len(split_times(procs)) == 1 or _not_numbered(case, procs):  # a plain reconstructPar leaves the start time out, or stops
        return unreconstructed(case, procs).advice(com).rstrip(",")
    found = _only_meshes(case, procs, _Known(case, procs))
    return found.advice(com).rstrip(",") + (", then reconstructPar" if com and (found.mesh or found.meshes or found.bare) else "")


def _only_meshes(case: Path, procs: list[Path], known: _Known) -> Unique:
    regions = [*_newer_meshes(case, procs, known)]
    out = Unique(bool(regions), newer_meshes(case, procs))
    if regions and split_regions(case):
        listed = listed_regions(case, _control(case))
        out.alone = (regions[0] or "region0") if regions == [None] or (listed and not {*regions} & {*listed}) else ""
    out.bare = any(_file(d / "faces") and not _file(d / "cellProcAddressing") for d in _mesh_dirs(_beside(procs, "constant")[0]))
    return out


def unreconstructed(case: Path, procs: list[Path] | None = None, known: _Known | None = None) -> Unique:
    """Data in the processor directories that would be lost with them."""
    procs = fields.processor_dirs(case) if procs is None else procs
    if not procs:
        return Unique()
    known = known or _Known(case, procs)
    times, own = split_times(procs), set(fields.time_dirs(case))
    out = _only_meshes(case, procs, known)
    out.start, out.old = times[0] if times else None, outdated(case, procs)
    out.unfinished = fields.subdomains(procs) if known.dividing is not None else 0
    if not out.mesh:
        out.zones = newer_zones(case, procs, known)
    for t in times:
        if left := _left(case, procs, t, times[0], known):
            out.fields[t] = left
            if t not in own:
                out.absent.append(t)
    out.misfits = known.misfits
    if out.old and out.fields and times[-1] in own and times[-1] not in out.fields and (run := _last_run(case)) and (run.begin or 0) > float(times[-1]):
        out.old, out.continued = False, True
    before, *after = fields.time_dirs(case) or [None]
    out.lost = [t for t in after if t not in times]
    out.apart = [*([before] if before and before not in times and any(_uneven(p, _sign(p)) for p in _data(case / before).values()) else []), *out.lost]
    if times and not _plain(_beside(procs, times[0])[0]) and any(_plain(p) and (p / times[0]).is_dir() for p in procs):
        out.joint = " -fileHandler collated"
    if out.fields or out.meshes:
        out.not_numbered = _not_numbered(case, procs)
        meshes = [t for t in times[1:] if t in own and any(_file(d / "faces") for d in (case / t / "polyMesh", *(case / t).glob("*/polyMesh")))]
        out.remeshed = [t for t in meshes if t in out.meshes]
        out.stale = [t for t in meshes if t in out.fields and not any(p for g in ("polyMesh/faces*", "*/polyMesh/faces*") for p in _first(procs, t).glob(g))]
        out.stale += [t for t in times[1:] if t in own and t in out.fields and t not in meshes and _other_points(case, t)]
    if (out.mesh or out.bare) and times:
        split = _divided_data(procs, times[0])
        uneven = [n for n, p in _data(case / times[0]).items() if n in split and _uneven(p, _sign(p)) and not _copied(case, known, f"{times[0]}/{n}")]
        known.unfit |= {f"{times[0]}/{n}" for n in uneven if not known.fits(f"{times[0]}/{n}")}
        out.uneven = [n for n in uneven if f"{times[0]}/{n}" not in known.unfit]
    out.unfit = sorted(known.unfit)
    out.replaced = bool(out) and other_mesh(case, procs, known)
    if out.fields or out.uneven:
        zero = out.start in out.fields or out.uneven or float(times[0])
        out.edited = _edited(case, procs, known, times if zero else times[1:]) if not out.old else []
    return out


def _other_points(case: Path, t: str) -> bool:
    """Whether a time of the case has the points of a moving mesh, and that is not the one it has now."""
    for d in (case / t / "polyMesh", *(case / t).glob("*/polyMesh")):
        p, home = _file(d / "points"), _mesh_for(case, t, d.parent.relative_to(case / t))
        count = re.search(rb"^\s*(\d+)\s*\(", _head(p).partition(b"}")[2], re.M) if p and home else None
        if count and (mesh.sizes(home) or {}).get("nPoints", int(count.group(1))) != int(count.group(1)):
            return True
    return False


def computed_again(case: Path, procs: list[Path], unique: Unique) -> str | None:
    """What clean_case may tell afterwards, if all that would be lost are initial fields that potentialFoam has computed and from which a solver
    has gone on: they belong to the results."""
    names = unique.fields.get(unique.start, [])
    if unique.mesh or unique.meshes or unique.zones or unique.misfits or unique.unfit or not names or len(unique.fields) > 1 or len(split_times(procs)) < 2:
        return None
    known, calls = _Known(case, procs), sorted(_calls(case), key=lambda c: c.when)
    last = next((c for c in reversed(calls) if c.app == "potentialFoam"), None)
    if last is None or not {*names} <= {"U", "phi", "Phi", *(("p", "p_rgh") if "-writep" in last.options else ())}:
        return None  # it does not write the others, and the log of the program that did may be gone
    if any(next((c.app for c in calls if c.when >= known.age(f"{unique.start}/{n}") - CLOCK), None) != "potentialFoam" for n in names):
        return None
    return f"{_named(unique.start, names)}, computed by potentialFoam, went with processor*/: run it again before the solver"


# ---------------------------------------------------------------- what changed in the case since


def start_time(case: Path, names: list[str]) -> str | None:
    """The time directory a run will start from."""
    if not names:
        return None
    control = _control(case)
    mode = dictparse.first_word(control.get("startFrom")) or "latestTime"
    if mode in ("latestTime", "firstTime"):
        return names[-1 if mode == "latestTime" else 0]
    try:
        return pick_time(names, dictparse.first_word(control.get("startTime")) or "0")
    except FoamError:  # a macro
        return names[0]


def _new_in_case(case: Path, procs: list[Path], known: _Known, folder: Path, names: list[str] | tuple[str, ...]) -> list[str]:
    """Those files of a mesh in the case that were written after it was decomposed."""
    rel, root = folder.relative_to(case).as_posix(), _beside(procs, "constant")[0]
    faces, out = _file(root / rel / "faces"), []
    for name in names if faces else ():
        own, split = _file(folder / name), _file(root / rel / name)
        side = known.changed(f"{rel}/{name}", own, split)
        if own and (side in ("case", "both") or (side is None and _age(own) > _age(split or faces) + CLOCK)):
            if side != "both" or name in _MESH_FILES or _age(own) > _age(split):
                out.append(name)
    return out


def other_mesh(case: Path, procs: list[Path], known: _Known) -> bool:
    """Whether the case has got other cells or points since it was decomposed."""
    return _new_at(case, known) or any(_new_in_case(case, procs, known, d, ("faces", "points")) and not _same_mesh(case, procs, _region_of(d)) for d in _mesh_dirs(case))


def _new_at(case: Path, known: _Known) -> bool:
    """Whether a mesh in a time directory was made again that had been divided."""
    joined = max(_finished(case, "reconstructParMesh"), _finished(case, "reconstructPar")) + CLOCK
    divided = {k: _file(case / k) for k in known.files if "polyMesh/" in k and not k.startswith("constant/")}
    return any(p and known.changed(k, p, known.pieces(k)[0]) in ("case", "both") and _age(p) > joined for k, p in divided.items())


def _outgrown(case: Path, procs: list[Path], t: str) -> str | None:
    """The time from which the case has another mesh for time `t`, of another size than that in processor*/, which have none from then: refineMesh
    and snappyHexMesh put it there without -overwrite."""
    own, procs = _mesh_for(case, t, Path()), _beside(procs, "constant")
    at = own.relative_to(case).parts[0] if own else "constant"
    if at == "constant" or not _plain(procs[0]) or any(_file(p / at / "polyMesh" / "faces") for p in procs):
        return None
    homes = [_mesh_for(p, t, Path()) for p in procs]
    if any(d and d.parent.name != "constant" and float(d.parent.name) > float(at) for d in homes):
        return None  # from adaptive refinement: yet to be put together
    parts, whole = [(mesh.sizes(d) or {}).get("nCells") if d else None for d in homes], (mesh.sizes(own) or {}).get("nCells")
    return at if None not in parts and whole is not None and sum(parts) != whole else None


def refuse_reconstruction(case: Path, options: list[str] | tuple[str, ...] = (), com: bool = True) -> None:
    """reconstructPar on another mesh fails or writes the values into the wrong cells. While the fields of a time are divided again,
    or after that was interrupted, processor*/ holds a part of them only, and what was set aside under other names."""
    procs = fields.processor_dirs(case)
    if not procs:
        return
    known = _Known(case, procs)
    if known.dividing is not None and (float(known.dividing) or {"-withZero", "-time"} & {*options}):
        raise FoamError(
            f"Nothing was started: the edited fields of time {known.dividing} were being divided for processor*/, and that is not finished. If no job "
            f"is doing it (job_status), it was interrupted: run checkMesh with np={fields.subdomains(procs)}, which finishes it, and start this again."
        )
    if other_mesh(case, procs, known):
        raise FoamError(
            "Nothing was started: the case has got another mesh since it was decomposed, so its fields cannot be reconstructed. "
            f"{Unique(replaced=True).ways(False)}"
        )
    if not any((case / t / "polyMesh").is_dir() for t in fields.time_dirs(case)[1:]):
        return
    if odd := sorted({x for t in split_times(procs) if (x := _outgrown(case, procs, t))}, key=float):
        raise FoamError(
            f"Nothing was started: at time {', '.join(odd[:5])} the case has another mesh than the one that the results in processor*/ belong to (refineMesh and "
            "snappyHexMesh put it there without -overwrite), and reconstructPar would use that. If the results are what you want, "
            f"{_copy_first([t for t in fields.time_dirs(case)[1:] if t not in {*split_times(procs), *odd}])}run clean_case(keep_processor=true), which "
            "removes it with all times of the case but the first, and start this again."
        )
    if times := (unique := unreconstructed(case, procs, known)).in_the_way(com):
        raise FoamError(f"Nothing was started: {_outdated_mesh(times, unique.lost)}. Then start this again.")


def changed_mesh(case: Path, procs: list[Path], known: _Known | None = None) -> bool:
    """Whether the mesh of the case (or its patches, zones or sets) was written again after it was decomposed."""
    known = known or _Known(case, procs)
    joined = _put_together(case)
    for folder in _mesh_dirs(case):
        new = _new_in_case(case, procs, known, folder, [*_MESH_FILES, *_zone_files(case, folder)])
        if new and (any(_age(_file(folder / n)) > joined + CLOCK for n in new) or not _same_mesh(case, procs, _region_of(folder))):
            return True  # otherwise it is the same mesh, put together
    if _new_at(case, known):
        return True
    for p in _area_files(case):
        path = p.relative_to(case).as_posix().removesuffix(".gz")
        split = next((q for q in known.pieces(path) if q), None)
        side = known.changed(path, p, split)
        if side in ("case", "both") or (side is None and _age(p) > _age(split) + CLOCK):
            return True
    return False


def changed_fields(case: Path, procs: list[Path], t: str | None, known: _Known | None = None) -> list[str]:
    """Fields of time `t` that were edited in the case, or restored, after they were decomposed or reconstructed."""
    if t is None:
        return []
    known, split = known or _Known(case, procs), _divided_data(procs, t)
    first = t == known.start
    until, certain = _divided(case, procs)

    def edited(n: str, own: Path) -> bool:
        side = known.changed(f"{t}/{n}", own, split.get(n))
        if side in ("", "processor"):
            return False
        if n in split:
            return side is not None or max(map(_age, (own, *_included(case, t, own).values()))) > _age(split[n]) + CLOCK
        if not first:
            return False  # see only_in_case()
        # New here, or something decomposePar leaves alone: files that others include, notes, backups.
        return side == "case" or known.covers(t) or max(_age(own), own.stat().st_ctime) > until + CLOCK or (not certain and _is_field(own))

    return sorted(n for n, p in _data(case / t).items() if edited(n, p))


_CUT = "processor|nonConformal(Processor|Error)"  # patches that decomposePar and the solvers see to


@functools.lru_cache(1 << 12)
def _patch_types(p: Path, _sign: tuple[int, int]) -> dict[str, str | None] | None:
    """The patches that a field has entries for, with their types; None if it takes some from elsewhere."""
    try:
        text = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        if re.search(rb"^[ \t]*[#$]", text.partition(b"\nboundaryField")[2], re.M):
            return None
        return {name: entry.get("type") for name, entry in fields.entries(p)[1].items()}
    except (OSError, EOFError, ValueError, LookupError):
        return None


def _lacking(case: Path, procs: list[Path], t: str, known: _Known) -> list[str]:
    """Initial fields that do not cover the mesh in processor*/, while those of the case do. createBaffles, splitMeshRegions and others make
    patches and regions after the fields were divided, and decomposePar leaves out what the mesh does not have."""
    root, out, listed, split = _beside(procs, "constant")[0], [], listed_regions(case, _control(case)), _divided_data(procs, t)
    for d in _mesh_dirs(root) if _plain(root) else ():
        region = _region_of(d)
        patches = [b for b in mesh.read_boundary(root, region) or [] if not re.match(_CUT, b["type"] or "")]
        new = region is not None and bool(known.files) and (not listed or region in listed) and (
            f"constant/{region}/polyMesh/faces" not in known.files or not any(_top(f"{t}/{n}") == region for n in split))
        folder = case / t / (region or "")
        for own in sorted(folder.iterdir()) if folder.is_dir() else ():
            name = own.relative_to(case / t).as_posix().removesuffix(".gz")
            if not own.is_file() or _IGNORED.search(own.name) or not (sign := _sign(own)) or not _is_field(own):
                continue
            piece = _piece(root / t, name)
            if piece is None:
                out += [name] if new else []
                continue
            there, mine = _patch_types(piece, _sign(piece) or (0, 0)), _patch_types(own, sign)
            if there is None:
                continue
            found = [(mesh.match(b["name"], there, mesh.groups(b)), mesh.match(b["name"], mine or {}, mesh.groups(b))) for b in patches]
            gone = [y for x, y in found if not x]
            if (gone and (mine is None or all(gone))) or any(x and y and _made_up(there[x], mine[y]) for x, y in found):
                out.append(name)
    return out


def _edited(case: Path, procs: list[Path], known: _Known, times: list[str]) -> list[str]:
    """Fields of the case that were edited since they were divided or reconstructed, and of which processor*/ has another version."""
    out = []
    for t in times:
        split = _divided_data(procs, t)
        for n in changed_fields(case, procs, t, known):
            path, own = f"{t}/{n}", _file(case / t / n)
            if n not in split or not own or _broken(own, _sign(own), True):
                continue
            if known.changed(path, own, split[n]) is not None or not known.same(path, own, sure=False, once=False):
                out.append(path)
    return out


def overwritten(case: Path, options: list[str]) -> str | None:
    """What to tell somebody who starts reconstructPar with these options after editing fields that it is going to write."""
    procs = fields.processor_dirs(case)
    if not procs or "-noFields" in options:
        return None
    given = {o: options[i + 1] if i + 1 < len(options) else "" for i, o in enumerate(options) if o.startswith("-")}
    times = [t for t in split_times(procs) if float(t) or {"-withZero", "-time"} & given.keys()]
    if "-latestTime" in given:
        times = times[-1:]
    elif "-time" in given:
        times = [t for t in times if _asked_for(float(t), given["-time"])]
    if "-newTimes" in given:
        times = [t for t in times if not (case / t).is_dir()]
    only = re.findall(r"[^\s()\"',]+", given["-fields"]) if "-fields" in given else None
    region = given.get("-region", "").replace("region0", "") if "-region" in given else None
    found = [p for p in _edited(case, procs, _Known(case, procs), times) if (only is None or p.split("/")[-1] in only) and region in (None, _top(p))]
    if not found:
        return None
    return (
        f"WARNING: edited in the case, and not used by a parallel run since: {', '.join(found[:6])}{', ...' if len(found) > 6 else ''}. reconstructPar writes "
        "the version of processor*/ over that: repeat your edit afterwards, in the field itself and not in a file it includes."
    )


def in_old_order(case: Path, p: Path) -> bool:
    """Whether a field that is about to be edited has its values in the order that the cells had before the mesh was put together."""
    return p.is_file() and _is_field(p) and _Known(case, fields.processor_dirs(case)).misfit(p.relative_to(case).as_posix().removesuffix(".gz"), p)


def in_wrong_cells(case: Path, com: bool, times: Collection[str] | None = None, but: Collection[str] = ()) -> str | None:
    """What to tell somebody who is about to start from fields that are in the order the cells had before the mesh was put together, or who removes the logs
    that tell it. By default this looks at the start time. `but`: names of fields that will not be read. (Both lines keep the order only if the mesh in
    processor*/ still has its addressing, that is, if no mesher has run there.)"""
    known, own = _Known(case, fields.processor_dirs(case)), fields.time_dirs(case)
    if known.numbered < 0:
        return None
    found = []
    for t in [start_time(case, own)] if times is None else times:
        fields_of = sorted((n, p) for n, p in _data(case / t).items() if n not in but and Path(n).name not in _BY_PRODUCTS) if t in own else []
        found += [path for n, p in fields_of if known.misfit(path := f"{t}/{n}", p) and not known.same(path, p, sure=True, once=False)]
    return (
        f"WARNING: {', '.join(found[:6])}{', ...' if len(found) > 6 else ''}: written before {_joiner(com)} put the mesh together. That numbers the cells rank "
        "by rank, so the values probably belong to other cells now, which OpenFOAM does not notice. Make initial fields again before a run (a uniform internalField, "
        "then e.g. setFields)."
    ) if found else None


def _asked_for(t: float, ranges: str) -> bool:
    """Whether a time is among those of the option -time, as in '0.1:0.3,0.5'."""
    for part in re.split(r"[,\s]+", ranges.strip("'\"() ")):
        first, colon, last = part.partition(":")
        try:
            low, high = float(first or "-inf"), float((last if colon else first) or "inf")
        except ValueError:
            return True
        if low - 1e-9 * abs(t) <= t <= high + 1e-9 * abs(t):
            return True
    return False


def only_in_case(case: Path, procs: list[Path], t: str | None) -> list[str]:
    """Fields with boundary conditions that were added to a restart time (and not computed from the results)."""
    if t is None or t == split_times(procs)[0]:
        return []
    split, joined = _divided_data(procs, t), _finished(case, "reconstructPar")
    return sorted(n for n, p in _data(case / t).items() if n not in split and _age(p) > joined + CLOCK and _is_field(p) and not _computed(p))


def _start(case: Path, procs: list[Path], known: _Known) -> tuple[str | None, bool]:
    """The time from which a run should go on, and whether only the case has it (in its latest version)."""
    own, split = fields.time_dirs(case), split_times(procs)
    if not own or not split:
        return start_time(case, split), False
    if (dictparse.first_word(_control(case).get("startFrom")) or "latestTime") != "latestTime":
        t = start_time(case, sorted({*own, *split}, key=float))
        return t, t not in split
    if outdated(case, procs):  # OpenFOAM would go on from the last time of the earlier run
        t = saved(case, procs).serial[-1]
        return t, float(t) != float(split[-1])
    last = own[-1]
    if float(last) <= float(split[-1]):
        return split[-1], False
    if len(split) == 1:  # nothing has run on it; the case has results, unless they belong to an earlier mesh
        mine = max((_age(_file(d / "faces")) for d in _mesh_dirs(case)), default=-math.inf)
        return (split[-1], False) if newer_mesh(case, procs, known) or mine > _written(case / last) else (last, True)
    return (last, True) if _written(case / last) > _written(_first(procs, split[-1])) else (split[-1], False)  # left over from an earlier run


def _named(t: str | None, names: list[str]) -> str:
    return ", ".join(f"{t}/{n}" for n in names[:6]) + (", ..." if len(names) > 6 else "")


# ---------------------------------------------------------------- before a parallel run


@dataclass
class Action:
    """What `apply` has to do: run decomposePar with `options`, or copy edited fields into every processor directory."""

    options: list[str] | None = None
    copy: list[str] = field(default_factory=list)
    time: str | None = None
    note: str | None = None
    couple: bool = False
    keep: list[str] = field(default_factory=list)  # fields of `time` that were made in parallel
    main: bool = False  # the mesh beside the regions is needed as well
    without: frozenset[str] = frozenset()  # regions that are not to be divided
    spoilt: str | None = None  # why it cannot be done before some field has been made again

    @property
    def rewrites(self) -> bool:
        return self.options is not None or bool(self.copy)


def split_regions(case: Path) -> list[str]:
    """Regions with a mesh of their own."""
    return sorted({r for root in (case, *fields.processor_dirs(case)[:1]) for d in _mesh_dirs(root) if (r := _region_of(d))})


def listed_regions(case: Path, control: dict, read: Callable[[Path], dict] = dictparse.read) -> list[str]:
    """The regions that solvers of multi-region cases compute, and that "all regions" means."""
    names: dict[str, None] = {}
    if isinstance(control.get("regionSolvers"), dict):
        names |= dict.fromkeys(control["regionSolvers"])
    path = case / "constant" / "regionProperties"
    listed = read(path).get("regions") if path.is_file() else None
    for group in re.findall(r"\(([^()]*)\)", listed if isinstance(listed, str) else ""):
        names |= dict.fromkeys(group.split())
    return [n for n in names if re.fullmatch(r"[\w.-]+", n)]


def regions(case: Path, control: dict, read: Callable[[Path], dict] = dictparse.read) -> list[str]:
    """Regions of a multi-region case, also before its mesh is split, and those that are only there as a mesh."""
    meshes = sorted(p.parent.name for p in (case / "constant").glob("*/polyMesh") if p.is_dir())
    return [n for n in dict.fromkeys([*listed_regions(case, control, read), *meshes]) if re.fullmatch(r"[\w.-]+", n)]


def region_options(case: Path, app: str = "") -> list[str]:
    if app in BY_REGION[1:] and (procs := fields.processor_dirs(case)):  # what is there to be put together
        return ["-allRegions"] if any(map(_region_of, _mesh_dirs(_beside(procs, "constant")[0]))) else []
    return ["-allRegions"] if "MultiR" in app or split_regions(case) else []


def passes(case: Path, options: list[str], main: bool = False, without: Collection[str] = ()) -> list[list[str]]:
    """The calls it takes to decompose or reconstruct every region. "All regions" are those listed in constant/regionProperties
    or, for openfoam.org, as regionSolvers in controlDict. Cases with a film or pyrolysis region may have neither, and then
    each region needs a call of its own; so does the mesh beside listed regions, if that is to be divided (`main`)."""
    listed = (case / "constant" / "regionProperties").is_file() or "regionSolvers" in _control(case)
    if "-allRegions" not in options or (listed and not main and not without and not _without_mesh(case)):
        return [options]
    rest = [x for x in options if x != "-allRegions"]
    calls = [[*(x for x in rest if x != "-force"), "-region", r] for r in split_regions(case) if r not in without]
    if main or not listed or any(map(_has_main, (case, *fields.processor_dirs(case)[:1]))):
        calls.insert(0, rest)
    return calls


def _has_main(root: Path) -> bool:
    return _file(root / "constant" / "polyMesh" / "faces") is not None


def _given_region(args: Collection[str]) -> bool:
    return any(x.startswith(("-region", "-allRegions")) for x in args)


def _makes(case: Path, app: str, args: Collection[str]) -> frozenset[str]:
    """The regions whose mesh a program makes anew from another. The one from last time must not be divided: its pieces are not those that will be."""
    if app == "extrudeToRegionMesh":
        given = {o: x for o, x in itertools.pairwise(args) if o in ("-dict", "-region")}
        dicts = [case / given["-dict"]] if "-dict" in given else []
        if not any(p.is_file() for p in dicts):
            dicts = [p for g in ("extrudeToRegionMeshDict*", "*/extrudeToRegionMeshDict*") for p in (case / "system").glob(g) if p.is_file()]
        made = {r for p in dicts if (r := dictparse.first_word(dictparse.read(p).get("region")))}
        return frozenset(made - {given.get("-region")})  # that is the one it starts from
    makes = app in ("snappyHexMesh", "foamyHexMesh", "splitMeshRegions") and not _given_region(args) and _has_main(case)
    return frozenset(split_regions(case) if makes else ())


def _lacks(case: Path, procs: list[Path], app: str, main: bool) -> str | None:
    """A mesh that a program needs and of which processor*/ holds no part: that beside the regions, or that of a region."""
    root = _beside(procs, "constant")[0]
    if not _mesh_dirs(root):
        return None  # see _incomplete()
    if main:
        return None if _has_main(root) else "the mesh beside the regions"
    if "MultiR" not in app:
        return None
    listed = listed_regions(case, _control(case))  # splitMeshRegions may leave others, which nobody divides or needs
    lacking = [r for d in _mesh_dirs(case) if (r := _region_of(d)) in listed and _file(d / "faces") and not _file(root / d.relative_to(case) / "faces")]
    return f"the mesh of region {lacking[0]}" if lacking else None


def _without_mesh(case: Path) -> bool:
    """Whether a region is listed whose mesh is yet to be made, e.g. by extrudeToRegionMesh. "All regions" fails then."""
    have = split_regions(case)
    return bool(have) and not {*regions(case, _control(case))} <= {*have, "region0"}


def log_name(app: str, options: list[str]) -> str:
    """The log of one of these calls."""
    return f"log.{app}" + (f"-{options[options.index('-region') + 1]}" if "-region" in options[:-1] else "")


def options_for(case: Path, app: str) -> list[str]:
    """Options of decomposePar for a case that `app` will run on."""
    # Copy the initial fields instead of decomposing them: they may refer to patches that are yet to be made.
    copy = ["-copyZero"] if app in ("snappyHexMesh", "foamyHexMesh", "extrudeMesh", "createPatch") else []
    return [*copy, *region_options(case, app)]


def _cut(p: Path) -> bool:
    """Whether a field was not written to its end. OpenFOAM puts a line of stars there, people and agents often do not."""
    if p.suffix == ".gz" or not re.search(rb"^FoamFile", _head(p), re.M) or re.search(rb"\*{20,} //\s*$", _tail(p, 200)):
        return False
    text = re.sub(rb"//[^\n]*|/\*.*?\*/", b"", p.read_bytes(), flags=re.S)
    return text.count(b"{") != text.count(b"}") or not re.search(rb"\bboundaryField\b|#include", text)


def _incomplete(case: Path, procs: list[Path]) -> str | None:
    """What a rank lacks because decomposePar was interrupted: a part of the "mesh", or of the "fields" of the start time."""
    times, homes = split_times(procs), _beside(procs, "constant")
    if len(times) > 1:
        return None  # something has run on it
    at = [*times, "constant"]
    folders = [p.relative_to(homes[0]) for p in _mesh_dirs(homes[0])] or [Path("constant", "polyMesh")]
    if any(not any(_file(p / t / Path(*f.parts[1:]) / n) for t in at) for p in homes for f in folders for n in ("points", "faces", "owner", "neighbour", "boundary")):
        return "mesh"
    names = [n for n in _data(_first(procs, times[0])) if "lagrangian/" not in n.lower()] if times else []
    whole = _data(case / times[0]) if times else {}
    pieces = {(p, n): _piece(p / times[0], n) for n in names for p in _beside(procs, times[0])}
    lacking = any(q is None or (_cut(q) and not (n in whole and _cut(whole[n]))) for (_, n), q in pieces.items())
    return "fields" if lacking else None


def decide(case: Path, np: int, app: str, com: bool, new_mesh: bool = False, args: Collection[str] = ()) -> Action:
    """What is needed before `app` can run on `np` ranks with `args`. Raises FoamError if that would lose data or ignore changes.

    `new_mesh`: the mesh is going to be made again before the run, as in a sequence that begins with blockMesh.
    """
    procs = fields.processor_dirs(case)
    couple, main = uses_fields(app), not logs.is_solver(app) and not _given_region(args) and _has_main(case) and bool(split_regions(case))
    again = Action(["-force", *options_for(case, app)], couple=couple, main=main, without=_makes(case, app, args))
    if not procs:
        again.options += _at(case, None, com) if "-copyZero" not in again.options else []
        return again
    known, uses = _Known(case, procs), couple or app in _MAP_FIELDS or _selects_by_field(case, app)
    looks = uses or known.dividing is not None  # any parallel run finishes what was interrupted
    have, times = fields.subdomains(procs), split_times(procs)
    t, missing = _start(case, procs, known) if looks else (start_time(case, times), False)
    if (
        couple and times and (first := start_time(case, fields.time_dirs(case))) and float(first) > float(times[-1]) and (at := _outgrown(case, procs, first))
        and all(Path(n).name in _BY_PRODUCTS for n in _data(case / (first if t == first else at)))  # an adaptive mesh comes with the fields for it
    ):
        raise FoamError(
            f"Nothing was started: the case has got another mesh at time {at} (refineMesh and snappyHexMesh put it there without -overwrite), while this run would "
            f"go on with the one before, which is in processor*/. To use the new mesh, move it to constant/polyMesh, make the fields for it and delete {at}/. To go on "
            f"without it, delete {at}/ only."
        )
    if known.dividing is not None and not uses:
        t, missing = known.dividing, False
    lacks = _lacks(case, procs, app, main)
    mesh_changed = new_mesh or bool(lacks) or changed_mesh(case, procs, known)
    left = {r for d in _mesh_dirs(_beside(procs, "constant")[0]) if (r := _region_of(d))} & again.without  # from an earlier round
    edited = changed_fields(case, procs, t, known) if looks and not missing else []
    lacking = [n for n in _lacking(case, procs, t, known) if n not in edited] if uses and not missing and t and t == known.start else []
    incomplete = _incomplete(case, procs)
    if known.dividing is not None and incomplete == "fields":
        incomplete = None
    bare = couple and not times and bool(fields.time_dirs(case))  # decomposed before there were fields
    if have == np and not (mesh_changed or edited or lacking or missing or incomplete or bare or left):
        extra = only_in_case(case, procs, t) if couple else []
        if not looks and app not in (*MESHERS, "checkMesh") and (old := _edited(case, procs, known, [t] if t in times else [])):
            return Action(note=f"WARNING: changed in the case since it was decomposed: {', '.join(old[:6])}. If {app} reads that, it sees the older version in "
                               "processor*/, which the next run of a solver or of setFields replaces.")
        return Action(couple=uses, note=None if not extra else (
            f"WARNING: {_named(t, extra)} exists only in the case, not in processor*/, so this run does not see it. If the solver needs it, stop "
            "the run, use clean_case(processor_only=true) and start it again."
        ))
    unique = unreconstructed(case, procs, known)
    lacking = [n for n in lacking if n not in unique.fields.get(t, []) and f"{t}/{n}" not in unique.unfit]
    changed = " and ".join(x for x in (f"{_named(t, edited)} changed" if edited else "", f"{_named(t, lacking)} lacked patches that the mesh has got since" if lacking else "") if x)
    edited = sorted([*edited, *lacking])
    reason = (
        f"the case was split into {have} subdomains" if have != np else f"processor*/ held no part of {lacks}" if lacks else "the mesh is new" if mesh_changed
        else "the last decomposition was not completed" if incomplete else "it had no fields yet" if bare
        else f"the run starts from time {t}, {'whose newest version' if t in times else 'which'} only the case has" if missing
        else changed or ("the regions are going to be made again" if left and not unique else "")
    )
    if not reason:
        return Action(couple=uses)
    # A mesher that starts from the new mesh of the case is there to replace the one it made before.
    remade = app in MESHERS and have == np and not (unique.fields or unique.meshes) and (new_mesh or other_mesh(case, procs, known))
    if not unique or remade:
        again.note = f"re-decomposed: {reason}" + (" (the mesh that was made in parallel before was removed)" if unique else "")
        if looks and "-copyZero" not in again.options:
            again.time = t if t in fields.time_dirs(case) else None
        if "-copyZero" not in again.options:
            again.options += _at(case, t if looks else None, com)
        return again
    ways = f"{unique.ways(com)} Then start this again."
    if incomplete and unique.mesh and incomplete != "mesh":
        raise FoamError(f"Nothing was started: {reason}, and processor*/ holds {unique}. {ways}")
    if incomplete:
        raise FoamError(
            f"Nothing was started: {reason}, but processor*/ holds {unique}. As parts are missing it cannot be reconstructed. "
            "clean_case(processor_only=true, discard_processor_data=true) removes it. Then start this again."
        )
    if have != np:
        raise FoamError(f"The case is decomposed into {have} subdomains, not {np}, and processor*/ holds {unique}. Use np={have}, or: {ways}")
    if lacks:
        raise FoamError(f"Nothing was started: {reason}, which {app} needs, and holds {unique}. {ways}")
    if mesh_changed:
        if not changes_case(app):  # looks at the results that are there
            return Action(note="WARNING: the mesh in the case is newer than the one in processor*/, which was used here.")
        if new_mesh:
            raise FoamError(f"Nothing was started: these steps make the mesh again, and processor*/ holds {unique} for the present one. {ways}")
        raise FoamError(
            f"Nothing was started: the mesh of the case, or its patches, zones or sets, was made again after the case was decomposed. Parallel runs "
            f"would still use the old one in processor*/, which also holds {unique}. {ways}"
        )
    if missing:
        raise FoamError(f"Nothing was started: {reason}, and processor*/ holds {unique}. {ways}")
    if bare:
        t = start_time(case, fields.time_dirs(case))
        edited = sorted(_data(case / t)) if t else []
        changed = f"{_named(t, edited)} had not been divided"
    made = [*unique.fields.get(t, []), *(p.partition("/")[2] for p in unique.unfit if p.startswith(f"{t}/"))]
    whole, mine = _data(case / str(t)), [n for n in made if n not in edited]
    # Fields of a restart belong together. Those of the start are independent: each is taken from where it was changed last.
    clash = sorted(set(edited) & set(unique.fields.get(t, [])) if t == unique.start else set(unique.fields.get(t, [])) & set(whole))
    if edited and clash and not uses:
        return Action()
    if edited and clash:
        raise FoamError(
            f"Nothing was started: {_named(t, edited)} changed in the case, but {_named(t, clash)} in processor*/ is newer than the case's. {ways}"
        )
    if not unique.mesh:
        # Where the solver reads them, if it was started with that option.
        joint = [] if _plain(_beside(procs, str(t))[0]) else ["-fileHandler", "collated"]
        spoilt = [p for p in unique.unfit if p in unique.misfits and p.partition("/")[2] in edited]
        return Action(["-fields", *region_options(case, app), *_at(case, t, com), *joint], time=t, couple=uses, keep=mine, spoilt=(
                      f"Nothing was started: {', '.join(spoilt)} is in the order that the cells had before the mesh was put together. {unique.remake()}") if spoilt else None,
                      note=f"the fields of time {t} were decomposed again, because that had been interrupted" if known.dividing is not None else
                      f"{changed}, so the fields of time {t} were decomposed again (other results in processor*/ are kept)")
    split = _divided_data(procs, t) if t in times else {}
    copy = list(edited)
    if split and any(n not in split for n in edited):  # a file that fields include, which they no longer do in processor*/
        copy += [n for n, p in whole.items() if n not in (*edited, *mine) and p.suffix != ".gz" and re.search(rb'#include\w*\s+"', p.read_bytes())]
    uneven = [n for n in copy if whole[n].suffix == ".gz" or b"nonuniform" in whole[n].read_bytes() or not _plain(procs[0])]
    if uneven:
        raise FoamError(
            f"Nothing was started: {_named(t, uneven)} changed, but cannot be divided, because the current mesh is only in processor*/. "
            f"Run {unique.advice(com)} first, make the fields for that mesh, and start this again."
        )
    return Action(copy=copy, time=t, couple=uses, keep=mine, note=f"{changed}: copied to processor*/")


def refuse_unfit(case: Path, action: Action) -> None:
    """decomposePar stops at a field that does not fit the mesh, by then with a part of the work done. Not for decide() to tell: the steps of a sequence
    may be about to make that field again."""
    if action.spoilt:
        raise FoamError(action.spoilt)
    t = action.time or start_time(case, fields.time_dirs(case))
    if action.options is None or "-copyZero" in action.options or t is None:
        return
    for n, p in _data(case / t).items():
        region = Path(n).parent
        if (region != Path() and not (case / "constant" / region / "polyMesh").is_dir()) or Path(n).name == "cellDist":
            continue  # decomposePar does not read it
        if n in action.keep or region.as_posix() in action.without or not (sign := _sign(p)) or not _uneven(p, sign):
            continue
        have, home = _values_of(p), _mesh_for(case, t, region)
        if have not in (None, 1) and home and (cells := (mesh.sizes(home) or {}).get("nCells", have)) != have:
            raise FoamError(
                f"Nothing was started: {t}/{n} has values for {have} cells, but the mesh has {cells}, so it cannot be divided. If it is an initial field, make it again "
                "for this mesh (give it a uniform internalField, then run e.g. setFields); a result for an earlier mesh can only be deleted or mapped (mapFields)."
            )


_COUNT = re.compile(rb"\bclass\s+vol\w+Field\b.*\binternalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*[({]", re.S)


def of_other_mesh(case: Path, t: str, n: str) -> tuple[int, int, str] | None:
    """For how many cells a field has values, and how many the mesh has, if these differ, and where that is if not in constant/, which
    a mesher does without -overwrite. Reads only how the files begin."""
    p = _file(case / t / n)
    found, home = _COUNT.search(_head(p)) if p else None, _mesh_for(case, t, Path(n).parent)
    have, cells = int(found[1]) if found else None, (mesh.sizes(home) or {}).get("nCells") if home else None
    if None in (have, cells) or have == cells:
        return None
    place = home.relative_to(case).as_posix()
    return have, cells, "" if place.startswith("constant/") else f" in {place}"


def from_other_mesh(case: Path) -> tuple[str, list[str]] | None:
    """What to tell about fields at the start time that have been left from another mesh, and which these are."""
    t = start_time(case, fields.time_dirs(case))
    found = {n: x for n in sorted(_data(case / t)) if Path(n).name not in _BY_PRODUCTS and (x := of_other_mesh(case, t, n))} if t else {}
    if not found:
        return None
    have, cells, place = next(iter(found.values()))
    return (
        f"{t}/: {', '.join([*found][:8])}{', ...' if len(found) > 8 else ''} {'have' if len(found) > 1 else 'has'} values for {have} cells, but the mesh{place} has {cells}: "
        f"{'they are not from that mesh' if place else 'it was made again after them'}. Make initial fields again for this mesh (a uniform internalField, then run "
        "e.g. setFields); results for an earlier mesh can only be deleted (clean_case) or mapped (mapFields)."
    ), [*found]


def _selects_by_field(case: Path, app: str) -> bool:
    """Whether topoSet is going to pick cells or faces by the values of a field."""
    return app == "topoSet" and any(b"fieldTo" in p.read_bytes() for g in ("topoSetDict*", "*/topoSetDict*") for p in (case / "system").glob(g) if p.is_file())


def _at(case: Path, t: str | None, com: bool) -> list[str]:
    """decomposePar divides the time that a run in serial would start from, which may be one that an earlier run has left. If the mesh has
    changed on the way there, openfoam.org's has to begin with the time from which it is."""
    times = fields.time_dirs(case)
    begin = start_time(case, times)
    t = t if t in times else begin
    if t and not com and (since := max((d.relative_to(case).parts[0] for d in _mesh_at(case, t)), key=float, default=t)) != t:
        return ["-time", f"{since}:{t}"]
    return ["-time", t] if t and t != begin else []


def apply(case: Path, action: Action, com: bool, decompose: Callable[[list[str]], str | None]) -> str | None:
    """Carry it out. `decompose` runs decomposePar with the options it is given and raises FoamError if that fails."""
    refuse_unfit(case, action)
    notes = []
    procs = fields.processor_dirs(case)
    if procs and "-force" in (action.options or []):
        refuse_cut_off(case, "Nothing was started")
    if procs:  # after a call that was interrupted
        known = _Known(case, procs)
        _put_back(procs, {known.dividing, start_time(case, split_times(procs))})
        if known.dividing is not None and not action.rewrites:
            known.dividing = None
            known.save()
        elif not known.files and not action.rewrites:
            _adopt(case, procs, known)
        elif not action.rewrites:
            known.note_times()
            known.note_mesh()
    t = action.time or start_time(case, fields.time_dirs(case))
    if action.options is not None and "-copyZero" not in action.options:
        notes.append(in_wrong_cells(case, com, [t] if t else [], action.keep))
    # Versions are taken down first: what is edited from here on may not be divided any more.
    own = _data(case / t) if t and action.rewrites else {}
    before = {n: (p, _sign(p)) for n, p in own.items()}
    before |= {n: (None, None) for n in action.keep if n not in own}
    included = {n: {rel: (_file(q), _sign(_file(q))) for rel, q in _included(case, str(t), p).items()} for n, p in own.items()}
    meshes = {}
    if "-force" in (action.options or []):
        files = [*_area_files(case), *(d / n for d in _mesh_dirs(case) for n in [*_MESH_FILES, *_zone_files(case, d)])]
        files += [d / n for d in _mesh_at(case, t) for n in _MESH_FILES]
        meshes = {p.relative_to(case).as_posix().removesuffix(".gz"): (q := _file(p) or p, _sign(q)) for p in files}
    if action.options is not None:
        if "-force" in action.options:  # openfoam.com leaves the old ones when it divides all regions
            for p in procs:
                with contextlib.suppress(OSError):
                    p.unlink() if p.is_symlink() else shutil.rmtree(p)
        elif procs:
            known = _Known(case, procs)  # until it is through; it may be killed, and so may this process
            known.files |= {f"{t}/{n}": _AGAIN for n in own if n not in action.keep}
            known.dividing = t
            known.save()
            for path in [q for p in procs for n in action.keep if (q := _file(p / str(t) / n))]:
                path.rename(path.with_name(_KEPT + path.name))
        try:
            for options in passes(case, action.options, action.main, action.without):
                region = options[-1] if "-region" in options else None
                if region and com and not (case / "system" / region / "decomposeParDict").is_file():
                    options = [*options, "-decomposeParDict", "system/decomposeParDict"]  # it does not look there by itself
                notes.append(decompose(options))
        finally:
            _put_back(fields.processor_dirs(case), {t})
    procs = fields.processor_dirs(case)
    for p in procs:
        for name in action.copy:
            target = p / str(t) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            _write(target, own[name].read_bytes())
    if action.rewrites and procs:
        known = _Known(case, procs)
        known.dividing = None
        for name, (p, sign) in meshes.items():
            home, inner, _ = name.partition("/polyMesh/")
            if not inner or not home.startswith("constant") or any(known.pieces(f"{home}/polyMesh/faces")):  # a region may have been left out
                known.files[name] = [_stamp([p], [sign]), _stamp(known.pieces(name))]
        if t in split_times(procs):
            for n, (p, sign) in before.items():
                path = f"{t}/{n}"
                known.files[path] = [_stamp([p], [sign]), None if n in action.keep else _stamp(known.pieces(path))]
                known.includes.pop(path, None)
                if found := {rel: _stamp([q], [seen]) for rel, (q, seen) in included.get(n, {}).items()}:
                    known.includes[path] = found
        known.save()
    notes.append(action.note)
    if action.couple:
        notes.append(couple(case, procs, com))
    return "; ".join(n for n in notes if n) or None


def _adopt(case: Path, procs: list[Path], known: _Known) -> None:
    """Start the record for a case that somebody else has divided, before the program that is about to run changes anything there."""
    until, certain = _divided(case, procs)
    if not certain:
        return
    fields_of = _divided_data(procs, known.start) if known.start else {}
    paths = {f"{known.start}/{n}": p for n, p in _data(case / str(known.start)).items() if n in fields_of}
    paths |= {(d / n).relative_to(case).as_posix(): p for d in _mesh_dirs(case) for n in [*_MESH_FILES, *_zone_files(case, d)] if (p := _file(d / n))}
    for n, p in paths.items():
        found = _included(case, str(known.start), p) if n.startswith(f"{known.start}/") else {}
        if max(map(_age, (p, *found.values()))) - CLOCK <= known.age(n) <= until + CLOCK:
            known.files[n] = [_stamp([p]), _stamp(known.pieces(n))]
            if found:
                known.includes[n] = {rel: _stamp([_file(q)]) for rel, q in found.items()}
    known.save()


def _put_back(procs: list[Path], times: set[str | None]) -> None:
    """Give the fields that were set aside while others were divided their names again."""
    for p in procs:
        for t in times - {None}:
            for path in [*(p / t).rglob(f"{_KEPT}*")]:
                target = path.with_name(path.name.removeprefix(_KEPT))
                for twin in (target.with_name(target.name + ".gz"), target.with_name(target.name.removesuffix(".gz"))):
                    if twin != target:
                        twin.unlink(missing_ok=True)  # the divided one, compressed or not as the case now asks for
                path.replace(target)


def couple(case: Path, procs: list[Path], com: bool) -> str | None:
    """Give initial fields that were copied to processor*/ undivided (for a mesher) conditions for the processor boundaries.

    Without them a solver stops with 'Cannot find patchField entry for procBoundary0to1'."""
    fixed = {}
    for proc in procs:
        start = start_time(case, fields.time_dirs(proc))
        regions = [_region_of(d) for d in _mesh_dirs(proc)]
        cut = [r for r in regions if any((b.get("type") or "").startswith("processor") for b in mesh.read_boundary(proc, r) or [])]
        folders = [d for r in cut if start and (d := proc / start / (r or "")).is_dir()]
        for p in [p for d in folders for p in sorted(d.iterdir())]:
            text = p.read_bytes() if p.is_file() and p.suffix != ".gz" else b""
            opening = re.search(rb"^boundaryField\s*\{", text, re.M)
            if not opening or re.search(rb"procBoundary|\bproc|setConstraintTypes", text[opening.end():]):
                continue
            if re.search(rb"^internalField\s+nonuniform", text, re.M):
                raise FoamError(
                    f"{p.relative_to(case)} was copied from the undivided case and cannot be used in parallel. Run "
                    f"{Unique(mesh=True).advice(com)}, then clean_case(processor_only=true), and make {p.relative_to(proc)} again, as it is in the order of the "
                    "cells before: give it a uniform internalField (set_dict, or restore0Dir), then run e.g. setFields. Then start this run again."
                )
            fixed[p] = text[: opening.end()] + _COUPLING + text[opening.end():]
        if not fixed:
            return None  # properly divided, as the fields of the other ranks then are, too
    if not fixed:
        return None  # no processor directories
    known = _Known(case, procs)
    paths = {Path(*p.relative_to(case).parts[1:]).as_posix() for p in fixed}
    same = [n for n in paths if known.files.get(n, _AGAIN) != _AGAIN and _is(known.pieces(n), known.files[n][1])]
    for p, text in fixed.items():
        when = _age(p)
        _write(p, text)
        os.utime(p, (when, when))  # still the same field
    for name in same:
        known.files[name][1] = _stamp(known.pieces(name))
    known.save()
    names = sorted({Path(*Path(n).parts[1:]).as_posix() for n in paths})
    return f"added conditions for the processor boundaries to {', '.join(names)} in processor*/ (they had been copied there undivided)"


# ---------------------------------------------------------------- where the results are


@dataclass
class _Run:
    np: int
    written: float  # when its log was last written
    end: float | None  # the time it has come to
    begin: float | None = None  # its first step


def _last_run(case: Path) -> _Run | None:
    """The solver run with the newest log."""
    log = logs.find_solver_log(case)
    if log is None:
        return None
    with open(log, "rb") as f:
        head = f.read(200_000)
        m, first = re.search(rb"^nProcs\s*:\s*(\d+)", head, re.M), re.search(rb"^[ \t]*Time = ([-+.\deE]+)", head, re.M)
        f.seek(max(0, log.stat().st_size - 1_000_000))
        times = re.findall(rb"^[ \t]*Time = ([-+.\deE]+)", f.read(), re.M)
    try:
        return _Run(int(m.group(1)), _age(log), float(times[-1]) if times else None, float(first.group(1)) if first else None) if m else None
    except ValueError:
        return None


def _written(folder: Path) -> float:
    return max((_age(p) for p in _data(folder).values()), default=-math.inf)


def _saved(folder: Path) -> float:
    """When a solver saved a time. Fields that are computed from it later do not count."""
    stamp = _file(folder / "uniform" / "time")
    return _age(stamp) if stamp else _written(folder)


def _put_there(case: Path, t: str) -> bool:
    """Whether a time in the case comes from reconstructPar, which puts together whatever lies around."""
    return any(t in c.wrote and _saved(case / t) <= c.when + CLOCK for c in _calls(case))


@dataclass
class Saved:
    """Times with results of the last run and before it, in the case and in processor*/, and those that an earlier and longer
    run has left behind."""

    serial: list[str]
    split: list[str]
    old: list[str] = field(default_factory=list)
    note: str | None = None


def saved(case: Path, procs: list[Path]) -> Saved:
    out = Saved(fields.time_dirs(case), split_times(procs))
    run = _last_run(case)
    if run is None or run.end is None:
        return out
    side = out.split if run.np > 1 and procs else out.serial
    beyond = [t for t in {*side, *out.serial} if float(t) > run.end + 1e-6 * abs(run.end)]

    def later(t: str) -> bool:
        """Whether something else has saved that time since."""
        split = run.np > 1 and t in out.split and _saved(_first(procs, t)) > run.written + CLOCK
        return split or (t in out.serial and _saved(case / t) > run.written + CLOCK and not _put_there(case, t))

    old = {t for t in beyond if not later(t)}
    if not old or len([t for t in side if t not in old]) < 2:  # that run has saved nothing yet
        return out
    out.old = sorted(old, key=float)
    out.serial = [t for t in out.serial if t not in old]
    if run.np > 1:
        out.split = [t for t in out.split if t not in old]
    span = out.old[0] if len(old) == 1 else f"{out.old[0]} to {out.old[-1]}"
    out.note = f"saved results for time {span} are from an earlier run and were left out: the last one came to {run.end:g}"
    return out


def outdated(case: Path, procs: list[Path]) -> bool:
    """Whether the case has results of a later run in serial, which makes those in processor*/ results of an earlier run."""
    split = split_times(procs)
    run = _last_run(case) if split else None
    if run is None or run.np > 1 or run.end is None:
        return False
    before = _written(_first(procs, split[-1]))
    return run.written >= before and any(_saved(case / t) > before and not _put_there(case, t) for t in fields.time_dirs(case)[:0:-1])


def holds_latest(case: Path, procs: list[Path]) -> bool:
    """Whether the newest results are in the processor directories and not in the case."""
    now = saved(case, procs)
    if not now.serial or not now.split:
        return bool(now.split)
    if outdated(case, procs):
        return False
    s, p = now.serial[-1], now.split[-1]
    if float(p) < float(s):  # the last run was parallel and shorter than an earlier one
        run = _last_run(case)
        newer = run is not None and run.np > 1 and len(now.split) > 1 and _written(case / s) < min(run.written, _written(_first(procs, p)))
        return newer and bool(_left(case, procs, p, now.split[0]))
    return float(p) > float(s) or bool(_left(case, procs, p, now.split[0]))


def holds_most(case: Path, procs: list[Path]) -> bool:
    """The same for all times together: a run may have been reconstructed in part."""
    if not procs or outdated(case, procs):
        return False
    now = saved(case, procs)
    return holds_latest(case, procs) or len(now.split) > len(now.serial)


def pick(case: Path, procs: list[Path], wanted: str, name: str | None = None) -> tuple[str | None, bool, str | None]:
    """The time directory for `wanted`, whether to read it from processor*/, and a note if there are results of another run.

    `name`: the field that is wanted, as a path in the time directory."""
    now = saved(case, procs)
    serial, split = (now.serial, now.split) if wanted == "latest" else (fields.time_dirs(case), split_times(procs))
    t, s = pick_time(serial, wanted), pick_time(split, wanted)
    left_out = now.note if wanted == "latest" else None
    if left_out is None and (t or s) in now.old:
        left_out = f"time {t or s} is from an earlier run"
    if s is None or t is None:
        return (t, False, left_out) if s is None else (s, True, left_out)
    if wanted == "latest":
        use = holds_latest(case, procs)
    elif float(s) != float(t):
        use = float(s) < float(t)
    else:
        use = bool(_left(case, procs, s, split[0]))
    use = use or (newer_mesh(case, procs) and not outdated(case, procs))
    chosen, other, root = (s, t, "the case directory") if use else (t, s, "processor*/")
    note = None
    if wanted == "latest" and float(other) > float(chosen):
        note = f"{root} also holds times up to {other}, but from an earlier run"
    note = "; ".join(x for x in (left_out, note) if x) or None
    if name and float(s) == float(t) and not _file((_first(procs, s) if use else case / t) / name) and _file((case / t if use else _first(procs, s)) / name):
        use = not use  # a field that was computed on one side only
    return (s if use else t), use, note
