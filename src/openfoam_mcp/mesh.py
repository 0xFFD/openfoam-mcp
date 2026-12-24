"""Mesh inspection: polyMesh boundary/size readers and a checkMesh output parser."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from . import dictparse


def polymesh_dir(case_dir: Path, region: str | None = None, at: str = "constant") -> Path:
    base = case_dir / at
    return base / region / "polyMesh" if region else base / "polyMesh"


def read_boundary(case_dir: Path, region: str | None = None, at: str = "constant") -> list[dict] | None:
    """Patches from constant/polyMesh/boundary (or that of a time) as [{name, type, nFaces, ...}]."""
    path = polymesh_dir(case_dir, region, at) / "boundary"
    if not path.is_file():
        return None
    return _patches(path.read_text(errors="replace"))


def _patches(text: str) -> list[dict] | None:
    body = re.sub(r"FoamFile\s*\{.*?\}", "", text, count=1, flags=re.S)
    start, end = body.find("("), body.rfind(")")
    if start < 0 or end < 0:
        return None
    patches = dictparse.parse(body[start + 1 : end])
    out = []
    for name, d in patches.items():
        if not isinstance(d, dict):
            continue
        entry = {"name": name, "type": d.get("type"), "nFaces": _int(d.get("nFaces"))}
        if d.get("inGroups"):
            entry["inGroups"] = d["inGroups"]
        if d.get("neighbourPatch"):
            entry["neighbourPatch"] = d["neighbourPatch"]
        out.append(entry)
    return out


def match(name: str, keys, groups: list[str] = ()) -> str | None:
    """The entry that applies to `name`: exact, then patch group, then the last matching quoted pattern."""
    if name in keys:
        return name
    for g in reversed(list(groups)):
        if g in keys:
            return g
    for k in reversed(list(keys)):
        if len(k) > 1 and k[0] == k[-1] == '"':
            try:
                if re.fullmatch(k[1:-1], name):
                    return k
            except re.error:
                continue
    return None


def groups(patch: dict) -> list[str]:
    """Under which other names a patch can be addressed."""
    names = re.findall(r"[\w.:-]+", re.sub(r"List<\w+>", "", str(patch.get("inGroups") or "")))
    return [n for n in names if not n.isdigit()] + [str(patch.get("type"))]


def ranges(folder: Path) -> dict[str, tuple[int, int]]:
    """First face and number of faces of every patch."""
    text = re.sub(r"FoamFile\s*\{.*?\}", "", (folder / "boundary").read_text(errors="replace"), count=1, flags=re.S)
    found = {}
    for name, body in re.findall(r"([^\s{}()]+)\s*\{([^{}]*)\}", text):
        start, n = re.search(r"\bstartFace\s+(\d+)", body), re.search(r"\bnFaces\s+(\d+)", body)
        if start and n:
            found[name] = int(start.group(1)), int(n.group(1))
    return found


def read_split(procs: list[Path], region: str | None = None, at: str = "constant") -> tuple[list[dict] | None, dict | None]:
    """Patches and number of cells of a mesh in processor directories, without the cuts between the subdomains."""
    parts = []
    for p in procs:
        path = polymesh_dir(p, region, at) / "boundary"
        text = path.read_text(errors="replace") if path.is_file() else ""
        # The collated file handler puts the files of several ranks into one, each with its length before it.
        blocks = [text[m.end() : m.end() + int(m[1])] for m in re.finditer(r"^// [pP]rocessor\d+\s+(\d+)\s*\(", text, re.M)]
        parts += [_patches(x) or [] for x in blocks or [text]]
    patches = [dict(b) for b in parts[0] if not str(b["type"]).startswith("processor")]
    for b in patches:
        b["nFaces"] = sum(x["nFaces"] or 0 for part in parts for x in part if x["name"] == b["name"])
    cells = [(mesh_size(p, region, at) or {}).get("nCells") for p in procs]
    return patches or None, {"nCells": sum(cells)} if None not in cells and len(parts) == len(procs) else None


def describe_split(n: int, at: str) -> str:
    return f"mesh in processor*/{'' if at == 'constant' else at} ({n} subdomains), which the case itself does not have"


def mesh_size(case_dir: Path, region: str | None = None, at: str = "constant") -> dict | None:
    """Cell/face/point counts from the `note` in the owner file header (cheap, no full read)."""
    return sizes(polymesh_dir(case_dir, region, at))


def sizes(folder: Path) -> dict | None:
    try:
        if (folder / "owner").is_file():
            with open(folder / "owner", "rb") as f:
                head = f.read(4096).decode(errors="replace")
        elif (folder / "owner.gz").is_file():
            with gzip.open(folder / "owner.gz", "rb") as f:
                head = f.read(4096).decode(errors="replace")
        else:
            return None
    except (OSError, EOFError):
        return None
    m = re.search(r'note\s+"([^"]*)"', head)
    if not m:
        return None
    return {k: int(v) for k, v in re.findall(r"(\w+):\s*(\d+)", m.group(1))}


def _int(v) -> int | None:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


_NUM = r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"


def parse_check_mesh(text: str) -> dict:
    """Turn checkMesh output into structured statistics, failures and advice.

    checkMesh goes through every time that has a mesh (snappyHexMesh and refineMesh write one per stage unless
    -overwrite is given); the last one is what a solver would use, so report that and mention the others."""
    starts = [(m.group(1), m.start()) for m in re.finditer(r"^Time = (\S+)", text, re.M)]
    if len(starts) < 2:
        return _parse_check_mesh(text)
    blocks = [(t, text[at : starts[i + 1][1] if i + 1 < len(starts) else len(text)]) for i, (t, at) in enumerate(starts)]
    blocks = [(t, b) for t, b in blocks if re.search(r"^\s+cells:\s+\d+", b, re.M)] or blocks
    out = {"time": blocks[-1][0], **_parse_check_mesh(blocks[-1][1])}
    if len(blocks) > 1:
        earlier = [(t, _parse_check_mesh(b)) for t, b in blocks[:-1]]
        out["meshes_at_other_times"] = [{"time": t, "cells": r["stats"].get("cells"), "verdict": r["verdict"]} for t, r in earlier][-10:]
    return out


def _parse_check_mesh(text: str) -> dict:
    out: dict = {}
    stats = {}
    for key in ("points", "faces", "internal faces", "cells", "boundary patches"):
        if m := re.search(rf"^\s+{key}:\s+(\d+)", text, re.M):
            stats[key.replace(" ", "_")] = int(m.group(1))
    out["stats"] = stats
    types = {}
    if m := re.search(r"Overall number of cells of each type:\n((?:\s+\w[\w ]*:\s+\d+\n)+)", text):
        for name, n in re.findall(r"^\s+([\w ]+?):\s+(\d+)", m.group(1), re.M):
            if int(n):
                types[name] = int(n)
    out["cell_types"] = types

    q: dict = {}
    if m := re.search(r"Overall domain bounding box \(([^)]*)\) \(([^)]*)\)", text):
        q["bounding_box"] = [[float(x) for x in m.group(1).split()], [float(x) for x in m.group(2).split()]]
    if m := re.search(r"Mesh has (\d) geometric \(non-empty/wedge\) directions", text):
        q["dimensions"] = int(m.group(1))
    # Passing and failing checks print values differently ("Max skewness = 0.26 OK." vs
    # "***Max skewness = 9.47, 13 highly skew faces"; "Max aspect ratio = 8.1 OK." vs
    # "***High aspect ratio cells found, Max aspect ratio: 1038.2, number of cells 20").
    if m := re.search(rf"Max aspect ratio\s*[:=]\s*{_NUM}", text):
        q["max_aspect_ratio"] = _num(m.group(1))
    if m := re.search(rf"Mesh non-orthogonality Max: {_NUM} average: {_NUM}", text):
        q["max_non_orthogonality"] = _num(m.group(1))
        q["avg_non_orthogonality"] = _num(m.group(2))
    if m := re.search(rf"Max skewness\s*=\s*{_NUM}", text):
        q["max_skewness"] = _num(m.group(1))
    if m := re.search(rf"Min volume = {_NUM}\. Max volume = {_NUM}\.\s+Total volume = {_NUM}", text):
        q["min_volume"], q["max_volume"], q["total_volume"] = (_num(x) for x in m.groups())
    if m := re.search(rf"Minimum face area = {_NUM}\. Maximum face area = {_NUM}", text):
        q["min_face_area"], q["max_face_area"] = _num(m.group(1)), _num(m.group(2))
    if m := re.search(r"Number of negative volume cells: (\d+)", text):
        q["negative_volume_cells"] = int(m.group(1))
    if m := re.search(r"Number of regions: (\d+)", text):
        q["regions"] = int(m.group(1))
    out["quality"] = q

    failures = [line.strip().lstrip("*") for line in text.splitlines() if line.strip().startswith("***")]
    if failures:
        out["failures"] = failures
    # One star marks what checkMesh notes without failing the mesh: " *Number of severely non-orthogonal faces: 12."
    noted = [line.strip().lstrip("*") for line in text.splitlines() if re.match(r"\s*\*{1,2}[^*\s]", line)]
    if noted:
        out["warnings"] = noted[:20]
    m = re.search(r"Failed (\d+) mesh checks", text)
    if m:
        out["verdict"] = f"FAILED {m.group(1)} mesh checks"
    elif "Mesh OK." in text:
        out["verdict"] = "Mesh OK"
    else:
        out["verdict"] = "unknown (checkMesh did not finish?)"

    advice = []
    no = q.get("max_non_orthogonality")
    if no is not None:
        if no > 85:
            advice.append(f"Max non-orthogonality {no:.0f} is severe (>85): fix the mesh; solvers are likely to diverge.")
        elif no > 70:
            advice.append(
                f"Max non-orthogonality {no:.0f} > 70: use nNonOrthogonalCorrectors 2-3 and limited/corrected "
                "laplacian and snGrad schemes (e.g. 'Gauss linear limited 0.5')."
            )
        elif no > 60:
            advice.append(f"Max non-orthogonality {no:.0f} > 60: consider nNonOrthogonalCorrectors 1.")
    sk = q.get("max_skewness")
    if sk is not None and sk > 4:
        advice.append(f"Max skewness {sk:.2f} > 4: expect interpolation errors; refine or smooth the mesh.")
    ar = q.get("max_aspect_ratio")
    if ar is not None and ar > 1000:
        advice.append(f"Max aspect ratio {ar:.0f} is very high; fine for boundary layers but watch convergence.")
    if q.get("negative_volume_cells"):
        advice.append("Mesh has negative-volume cells: it is invalid and must be regenerated or repaired.")
    if q.get("regions", 1) > 1:
        advice.append("Mesh has more than one disconnected region; check that this is intended.")
    if advice:
        out["advice"] = advice
    return out
