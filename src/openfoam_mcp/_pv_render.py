"""Render an OpenFOAM case with ParaView. Executed by a ParaView-enabled Python, not imported.

Usage: <pvpython|python3> _pv_render.py '<json params>'
Prints one line `OFMCP_RESULT <json>` with metadata (times, fields, ranges, camera).

With `sequence: {"times": [...], "dir": path}` one image per time is written to `dir`, all with the same camera
and colour range. Loading the case once makes this many times faster than one run per image.
"""

import json
import math
import os
import sys

import paraview.simple as pvs  # type: ignore[import-not-found]

AXES = {"x": 0, "y": 1, "z": 2}
MAIN = "main mesh"  # what the mesh that belongs to no region is called
PRESETS = {
    "coolwarm": "Cool to Warm",
    "viridis": "Viridis (matplotlib)",
    "jet": "Jet",
    "turbo": "Turbo",
    "inferno": "Inferno (matplotlib)",
    "plasma": "Plasma (matplotlib)",
    "magma": "Magma (matplotlib)",
    "rainbow": "Rainbow Uniform",
    "blue-red": "Blue to Red Rainbow",
    "grayscale": "Grayscale",
}


def emit(obj):
    print("OFMCP_RESULT " + json.dumps(obj), flush=True)


def fail(msg):
    emit({"error": msg})
    sys.exit(0)


def sig(v):
    return float(f"{v:.5g}")


def digits(lo, hi):
    """How many significant digits show a range to three digits of its width: 101325.04 to 101326.46, not 101330 to 101330."""
    width = hi - lo
    if not 0 < width < math.inf:
        return 5
    n = math.floor(math.log10(max(abs(lo), abs(hi)))) - math.floor(math.log10(width)) + 3
    return min(max(n, 5), 9)  # single precision, in which ParaView reads the fields, has no more than 9


def rounded(limits):
    n = 7 if limits[0] == limits[1] else digits(*limits)
    return [float(f"{v:.{n}g}") for v in limits]


def short(names, limit=25):
    return names if len(names) <= limit else [*names[:limit], f"... {len(names) - limit} more"]


def unit(axis):
    return [1.0 if i == axis else 0.0 for i in range(3)]


# ---------------- reading the case ----------------
# The reader calls the parts of a mesh 'internalMesh', 'patch/inlet' or 'group/wall', and those of another
# region '/fluid/internalMesh', '/fluid/patch/inlet' and so on.


def region_of(part):
    return part.split("/")[1] if part.startswith("/") else ""


def local(part):
    return part.split("/", 2)[2] if part.startswith("/") else part


def open_case(p):
    r = pvs.OpenFOAMReader(FileName=p["foam_file"])
    r.CaseType = "Decomposed Case" if p.get("decomposed") else "Reconstructed Case"
    r.SkipZeroTime = 0
    r.Createcelltopointfiltereddata = 1
    try:
        r.SMProxy.InvokeCommand("Refresh")  # the list of times was made before SkipZeroTime changed
    except Exception:
        pass
    r.UpdatePipelineInformation()
    return r


def load(reader, t):
    """Read a time with all its fields, also those that no other time has."""
    reader.UpdatePipeline(t)
    reader.UpdatePipelineInformation()
    listed = list(reader.GetProperty("CellArrays").Available)
    if set(listed) - set(reader.CellArrays):
        reader.CellArrays = listed
        reader.UpdatePipeline(t)


def parts_of(p, parts, t):
    """A reader of only these parts of the mesh, without fields."""
    r = open_case(p)
    r.MeshRegions = parts
    r.CellArrays = []
    r.UpdatePipeline(t)
    return r


def main_mesh_in_use(p, t, field, regions):
    """Whether the main mesh next to regions has fields of its own (or this one), or is only what the regions were split from."""
    case = os.path.dirname(p["foam_file"])
    root = os.path.join(case, "processor0") if p.get("decomposed") else case

    def is_time(name):
        try:
            return math.isclose(float(name), t, rel_tol=1e-9, abs_tol=1e-15)
        except ValueError:
            return False

    at = [os.path.join(root, name) for name in os.listdir(root) if is_time(name) and os.path.isdir(os.path.join(root, name))]
    # splitMeshRegions leaves this file, and in openfoam.com cases also the initial fields the regions got theirs from.
    places = [os.path.join(case, "constant"), os.path.join(root, "constant"), *at]
    zipped = ("", ".gz")
    if any(os.path.exists(os.path.join(d, "cellToRegion" + z)) for d in places for z in zipped):
        return bool(field) and not any(os.path.isfile(os.path.join(d, r, field + z)) for d in at for r in regions for z in zipped)
    return not at or any(os.path.isfile(os.path.join(d, f)) for d in at for f in os.listdir(d))


def pick_parts(available, wanted, regions):
    chosen = []
    for w in wanted:
        hits = [a for a in available if w.strip("/") in (a.strip("/"), f"{region_of(a)}/{a.rsplit('/', 1)[-1]}")]
        if not hits:
            hits = [a for a in available if region_of(a) in regions and w in (local(a), local(a).split("/", 1)[-1])]
        if not hits:
            names = [local(a).split("/", 1)[-1] for a in available if region_of(a) in regions and "/" in local(a)]
            fail(f"Unknown patch or group '{w}'. Available: {short(sorted(set(names)), 60)}")
        chosen.extend(h for h in hits if h not in chosen)
    return chosen


def empty_axes(p, parts, t):
    """The directions in which a case is one cell thick: those its `empty` (or, nearly, its wedge) patches face."""
    surface = pvs.ExtractSurface(Input=parts_of(p, parts, t))
    filter_name = "SurfaceNormals" if "SurfaceNormals" in dir(pvs) else "GenerateSurfaceNormals"
    normals = getattr(pvs, filter_name)(Input=surface)
    normals.ComputeCellNormals = 1
    normals.UpdatePipeline(t)
    if "Normals" not in normals.CellData.keys():
        return []
    data = normals.CellData["Normals"]
    return [i for i in range(3) if max(abs(v) for v in data.GetRange(i)) > 0.99]


def uncoloured(display, color):
    """One plain colour; ParaView starts by colouring everything with the pressure."""
    display.ColorArrayName = ["POINTS", ""]
    display.AmbientColor = display.DiffuseColor = color


def known_presets():
    try:
        presets = pvs.servermanager.vtkSMTransferFunctionPresets.GetInstance()
        return {presets.GetPresetName(i) for i in range(presets.GetNumberOfPresets())}
    except AttributeError:
        return None


def bounds_of(source):
    b = source.GetDataInformation().GetBounds()
    return [b[0], b[2], b[4]], [b[1], b[3], b[5]]


def cells_of(source):
    return source.GetDataInformation().GetNumberOfCells()


def array_info(source, name):
    """Return ('POINTS'|'CELLS', ncomp, ranges) for an array on a source, or None."""
    for assoc, data in (("POINTS", source.PointData), ("CELLS", source.CellData)):
        if name in data.keys():
            arr = data[name]
            n = arr.GetNumberOfComponents()
            ranges = [list(arr.GetRange(i)) for i in range(n)]
            if n > 1:
                ranges.append(list(arr.GetRange(-1)))  # magnitude
            return assoc, n, ranges
    return None


def over_time(source, name, times):
    """array_info with the ranges of all these times. There may be nothing to see at some, once a front has left the domain."""
    total = None
    for t in times:
        source.UpdatePipeline(t)
        found = array_info(source, name)
        if found and total:
            for i, r in enumerate(found[2]):
                total[2][i] = [min(total[2][i][0], r[0]), max(total[2][i][1], r[1])]
        else:
            total = total or found
    return total


def cut(source, origin, normal, t):
    s = pvs.Slice(Input=source)
    s.SliceType = "Plane"
    s.SliceType.Origin = origin
    s.SliceType.Normal = normal
    s.Triangulatetheslice = 0
    s.UpdatePipeline(t)
    return s


def fit_camera(boxes, towards, up, aspect, bottom, zoom):
    """Position, focal point and view angle of a camera that shows these boxes in full, between the colour bar and the title.

    `bottom` is the lowest height to use, from -1 to 1. Fitting with the lens rather than the distance keeps the usual
    perspective: from nearby, the front of a long box would hide the rest.
    """

    def dot(a, b):
        return sum(a[i] * b[i] for i in range(3))

    def cross(a, b):
        c = [a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3)]
        return [v / dot(c, c) ** 0.5 for v in c]

    lo, hi = [min(b[0][i] for b in boxes) for i in range(3)], [max(b[1][i] for b in boxes) for i in range(3)]
    middle = [(lo[i] + hi[i]) / 2 for i in range(3)]
    corners = [[(lo, hi)[k >> i & 1][i] - middle[i] for i in range(3)] for k in range(8)]
    dist = 4 * dot(corners[0], corners[0]) ** 0.5
    right = cross(towards, up)
    sides = [
        (axis, low, high, [(dot(c, axis), dist + dot(c, towards)) for c in corners])
        for axis, low, high in ((right, -0.95 * aspect, 0.95 * aspect), (cross(right, towards), bottom, 0.9))
    ]
    # With the camera moved sideways by `shift`, a corner at (x, depth) appears at (x - shift) / depth / slope, which has to lie
    # between low and high. Any two corners set a lower limit for the slope of the lens; the largest one leaves room for a shift.
    slope = max((x1 - x2) / (high * d1 - low * d2) for _, low, high, seen in sides for x1, d1 in seen for x2, d2 in seen)
    offset = [-dist * v for v in towards]
    for axis, low, high, seen in sides:
        shift = (max(x - high * slope * d for x, d in seen) + min(x - low * slope * d for x, d in seen)) / 2
        offset = [offset[i] + shift * axis[i] for i in range(3)]
    eye = [middle[i] + offset[i] / zoom for i in range(3)]  # nearer to the middle of the boxes, which stays where it is
    return eye, [eye[i] + dist / zoom * towards[i] for i in range(3)], math.degrees(2 * math.atan(slope))


def pick_time(times, wanted, exact):
    if not times:
        return 0.0
    if wanted in (None, "latest"):
        return times[-1]
    if wanted == "first":
        return times[0]
    t = min(times, key=lambda x: abs(x - float(wanted)))
    if exact and not math.isclose(t, float(wanted), rel_tol=1e-6, abs_tol=1e-12):
        fail(f"No results at time {wanted}. Available: {', '.join(str(x) for x in short([f'{x:g}' for x in times], 12))}")
    return t


def main():
    p = json.loads(sys.argv[1])
    reader = open_case(p)
    available = [a for a in reader.GetProperty("MeshRegions").Available if "/procBoundary" not in a]
    tv = reader.TimestepValues
    try:
        times = [float(x) for x in tv]
    except TypeError:
        times = [float(tv)] if tv is not None else []
    seq = p.get("sequence")
    t = pick_time(times, seq["times"][-1] if seq else p.get("time", "latest"), exact=not seq)

    field = p.get("field")
    mode = p.get("mode", "auto")
    patches = p.get("patches") or []

    def stored(name, regions):
        """Whether one of these regions has a file of this field, readable or not."""
        return any(f"{r}/{name}".lstrip("/") in (p.get("files") or []) for r in regions)

    # ---------------- region: the main mesh, one region, or all of a multi-region case ----------------
    others = sorted({region_of(a) for a in available} - {""})
    has_main = "internalMesh" in available
    names = [MAIN, *others] if has_main else others
    if p.get("region"):
        wanted = MAIN if p["region"] == "region0" else p["region"]  # OpenFOAM's own name for it
        if wanted not in names:
            fail(f"Unknown region '{p['region']}'. Available: {names if others else 'none, the case has one mesh'}")
        regions = ["" if wanted == MAIN else wanted]
    elif not others:
        regions = [""]
    else:
        regions = others
        if has_main and field and main_mesh_in_use(p, t, field, others):
            reader.MeshRegions = ["internalMesh"]
            load(reader, t)
            only_here = stored(field, [""]) and not stored(field, others)  # if it cannot be read, that is reported below
            if field in reader.CellData.keys() or only_here:
                regions = [""]
        elif has_main and main_mesh_in_use(p, t, field, others):  # such as the gas around a liquid film
            regions = ["", *others]

    def inside(name):
        return [a for a in available if region_of(a) in regions and local(a) == name]

    volume = inside("internalMesh")
    if not volume:
        fail("The case has no mesh to show.")
    reader.MeshRegions = volume
    load(reader, t)
    fields = sorted(set(reader.CellData.keys()))
    wanted = [f for f in (field, p.get("contour_field") if mode == "contour" else None) if f]
    unread = [f for f in wanted if f not in fields and stored(f, regions)]
    if unread:
        fail(
            f"ParaView cannot read {unread[0]} at time {t:g}: its reader does not know the unit names, zones and #includeEtc that "
            "hand-written initial fields may use. It can show the times a solver has written; field_stats reads most initial fields."
        )
    if field and field not in fields:
        fail(f"Field '{field}' not found at t={t:g}. Available fields: {fields}")

    lo, hi = bounds_of(reader)
    ext = [hi[i] - lo[i] for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    big = max(ext) or 1.0

    empty = [a for name in p.get("empty_patches") or [] for a in inside(f"patch/{name}")]
    thin = empty_axes(p, empty, t)[-1:] if empty else []
    is_2d = bool(thin)

    if mode == "auto":
        mode = "patches" if patches else "surface" if is_2d else "slice"
    if mode == "patches" and not patches:
        shown = [a for a in available if region_of(a) in regions and local(a).startswith("patch/") and a not in empty]
        if not shown:
            fail("The case has no patches to show.")
    else:
        shown = pick_parts(available, patches, regions) if patches else []

    # Camera/slice framing: the whole domain, or a patch/group of interest (`focus`).
    vcenter, vext = center, ext
    if p.get("focus"):
        focus = p["focus"] if isinstance(p["focus"], list) else [p["focus"]]
        flo, fhi = bounds_of(parts_of(p, pick_parts(available, focus, regions), t))
        vcenter = [(flo[i] + fhi[i]) / 2 for i in range(3)]
        fsize = max(fhi[i] - flo[i] for i in range(3)) or big
        vext = [max((fhi[i] - flo[i]) * 1.6, 0.25 * fsize) for i in range(3)]

    result = {
        "time": t,
        "available_times": f"{len(times)} ({times[0]:g} .. {times[-1]:g})" if times else "none",
        "fields": fields,
        "patches": short(sorted({local(a).split("/", 1)[1] for a in available if region_of(a) in regions and "/" in local(a)})),
        "bounds": [[sig(v) for v in lo], [sig(v) for v in hi]],
        "is_2d": is_2d,
        "mode": mode,
    }
    if others:
        result["regions"] = names
        result["region"] = MAIN if regions == [""] else [r or MAIN for r in regions]
    vdir = p.get("view", "auto")

    def flattened(source):
        """In the plane of a 2-D case, surfaces are seen edge-on: show the lines where they cross the mid-plane."""
        if not is_2d or not (vdir == "auto" or (isinstance(vdir, str) and vdir[-1] == "xyz"[thin[0]])):
            return source, False
        lines = cut(source, center, unit(thin[0]), t)
        return (lines, True) if cells_of(lines) else (source, False)

    # ---------------- data selection ----------------
    src = reader
    lines = False
    facing = thin[0] if is_2d else None  # look along this axis by default
    slicing = mode == "slice" or (mode == "mesh" and not patches and (p.get("slice_normal") or p.get("slice_origin")))
    if patches or mode == "patches":
        src = open_case(p)
        src.MeshRegions = shown
        load(src, t)
        if patches and not is_2d and not p.get("focus"):  # frame what is shown, and look straight at a flat patch
            slo, shi = bounds_of(src)
            vcenter, vext = [(slo[i] + shi[i]) / 2 for i in range(3)], [shi[i] - slo[i] for i in range(3)]
            flat = [i for i in range(3) if vext[i] < 1e-3 * max(vext)]
            facing = flat[0] if flat else None
        if mode in ("patches", "surface"):
            src, lines = flattened(src)
    elif is_2d and mode in ("surface", "mesh") and p.get("overlay_patches"):
        src, _ = flattened(reader)  # the overlay's lines are in the mid-plane, behind the front of the domain
    if slicing:
        normal = p.get("slice_normal") or "xyz"[thin[0] if is_2d else min(range(3), key=lambda i: ext[i])]
        if isinstance(normal, str):
            normal = unit(AXES[normal.lower()])
        origin = p.get("slice_origin") or vcenter
        src = cut(reader, origin, normal, t)
        result["slice"] = {"origin": [sig(v) for v in origin], "normal": [sig(v) for v in normal]}
        if not cells_of(src):
            fail(f"The slice through {result['slice']['origin']} does not cut the mesh, which spans {result['bounds']}.")
    elif mode == "contour":
        cf = p.get("contour_field") or field
        if not cf:
            fail("contour mode needs contour_field (or field)")
        if cf not in fields:
            fail(f"contour_field '{cf}' not found at t={t:g}. Available fields: {fields}")
        ai = array_info(reader, cf)
        if ai[1] > 1:
            fail(f"contour_field must be a scalar, and '{cf}' has {ai[1]} components.")
        top = rounded(ai[2][0])
        if p.get("iso_value") is None:
            fail(f"contour mode needs iso_value. {cf} ranges from {top[0]} to {top[1]} at t={t:g}.")
        values = p["iso_value"] if isinstance(p["iso_value"], list) else [p["iso_value"]]
        base = cut(reader, center, unit(thin[0]), t) if is_2d else reader
        src = pvs.Contour(Input=pvs.CellDatatoPointData(Input=base))
        src.ContourBy = ["POINTS", cf]
        src.Isosurfaces = [float(v) for v in values]
        src.ComputeScalars = 1
        src.UpdatePipeline(t)
        lines = is_2d
        result["contour"] = {"field": cf, "iso_value": values, "field_range": top}
        if not cells_of(src) and not seq:
            fail(f"Nothing to show: {cf} = {values} does not occur at t={t:g}, where it ranges from {top[0]} to {top[1]}.")
    elif mode == "streamlines":
        vec = field if field and array_info(reader, field)[1] == 3 else "U"
        if vec not in fields:
            fail(f"streamlines need a vector field to follow. Available fields: {fields}")
        field = field or vec
        st = pvs.StreamTracer(Input=reader, SeedType="Line")
        st.Vectors = ["POINTS", vec]
        # Default: seed along the domain diagonal, which crosses inlets, wakes and recirculation zones. In a wedge it stays
        # in the mid-plane: from corner to corner it would miss the core.
        wedge = [a for name in p.get("wedge_patches") or [] for a in inside(f"patch/{name}")]
        level = thin or (empty_axes(p, wedge, t) if wedge else [])
        first = [center[i] if i in level else lo[i] + 0.001 * ext[i] for i in range(3)]
        last = [center[i] if i in level else hi[i] - 0.001 * ext[i] for i in range(3)]
        p1, p2 = p.get("seed_point1") or first, p.get("seed_point2") or last
        st.SeedType.Point1 = p1
        st.SeedType.Point2 = p2
        st.SeedType.Resolution = int(p.get("seed_count") or 120)
        st.MaximumStreamlineLength = 3 * big
        st.UpdatePipeline(t)
        src = st
        result["vectors"] = vec
        result["seed_line"] = [[sig(v) for v in p1], [sig(v) for v in p2]]
        if not cells_of(src) and not seq:
            fail(f"No streamlines: the seed line {result['seed_line']} lies outside the mesh, or {vec} is zero along it.")

    # ---------------- view ----------------
    w, h = int(p.get("width", 1400)), int(p.get("height", 800))
    view = pvs.CreateRenderView()
    view.ViewSize = [w, h]
    view.ViewTime = t
    view.OrientationAxesVisibility = 1
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    dark = p.get("background") == "dark"
    view.Background = [0.12, 0.12, 0.14] if dark else [1.0, 1.0, 1.0]
    fg = [0.95, 0.95, 0.95] if dark else [0.05, 0.05, 0.05]
    view.OrientationAxesLabelColor = fg

    def plain(source, color, opacity=1.0):
        d = pvs.Show(source, view)
        d.Representation = "Surface"
        uncoloured(d, color)
        d.Opacity = opacity
        return d

    in_view = [bounds_of(src) if cells_of(src) else (lo, hi)]
    if mode in ("streamlines", "contour"):
        in_view.append((lo, hi))
        if is_2d:
            plain(cut(reader, center, unit(thin[0]), t), [0.6, 0.6, 0.6], 0.2)
        else:
            plain(pvs.Outline(Input=reader), [0.5, 0.5, 0.5])
    if p.get("overlay_patches"):
        wanted = pick_parts(available, p["overlay_patches"], regions)
        body, body_lines = flattened(parts_of(p, wanted, t))
        od = plain(body, [0.35, 0.36, 0.4] if body_lines else [0.72, 0.74, 0.78])
        od.LineWidth = 3
        in_view.append(bounds_of(body))
        result["overlay"] = [a.strip("/") for a in wanted]

    disp = pvs.Show(src, view)
    edges = p.get("edges") or mode == "mesh"
    disp.Representation = "Surface With Edges" if edges else "Surface"
    if edges:
        disp.EdgeColor = [0.2, 0.2, 0.2] if not dark else [0.7, 0.7, 0.7]
    if lines:
        disp.LineWidth = 4

    # An iso-surface has the same value of its own field everywhere: nothing to colour by.
    color_field = None if mode == "mesh" or (mode == "contour" and field == result["contour"]["field"] and len(values) == 1) else field
    if color_field is None:
        uncoloured(disp, [0.85, 0.87, 0.9] if mode == "mesh" else [0.25, 0.45, 0.75])
    else:
        ai = array_info(src, color_field)
        if seq and (ai is None or not p.get("range")):  # one scale for the whole film
            ai = over_time(src, color_field, seq["times"])
        if ai is None:
            fail(f"Field '{color_field}' has no data on the selected geometry{' at any of these times' if seq else ''}.")
        assoc, ncomp, ranges = ai
        comp = p.get("component") or "Magnitude" if ncomp > 1 else None
        if ncomp not in (1, 3) and comp != "Magnitude":
            fail(f"component picks X, Y or Z of a vector, and '{color_field}' has {ncomp} components.")
        which = 0 if ncomp == 1 else -1 if comp == "Magnitude" else AXES[comp.lower()]
        pvs.ColorBy(disp, (assoc, color_field, comp) if comp else (assoc, color_field))
        lut = pvs.GetColorTransferFunction(color_field)
        cmap = p.get("colormap") or "coolwarm"
        presets = known_presets()
        if presets and PRESETS.get(cmap, cmap) not in presets:
            fail(f"Unknown colormap '{cmap}'. Use one of: {', '.join(PRESETS)}.")
        lut.ApplyPreset(PRESETS.get(cmap, cmap), True)
        if ncomp > 1:
            lut.VectorMode = "Magnitude" if which == -1 else "Component"
            if which >= 0:
                lut.VectorComponent = which
        data = ranges[which]
        rng = sorted(float(v) for v in p["range"]) if p.get("range") else data
        if p.get("log_scale"):
            if rng[1] <= 0:
                fail(f"log_scale needs positive values; {color_field} ranges from {data[0]:.5g} to {data[1]:.5g}.")
            rng = [rng[0] if rng[0] > 0 else rng[1] * 1e-6, rng[1]]
        lut.RescaleTransferFunction(rng[0], rng[1])
        if p.get("log_scale"):
            lut.MapControlPointsToLogSpace()
            lut.UseLogScale = 1
        try:
            lut.AutomaticRescaleRangeMode = "Never"
        except AttributeError:
            pass
        disp.SetScalarBarVisibility(view, True)
        bar = pvs.GetScalarBar(lut, view)
        bar.Title = color_field + (f" ({comp})" if comp else "")
        bar.ComponentTitle = ""
        bar.TitleColor = fg
        bar.LabelColor = fg
        bar.Orientation = "Horizontal"
        bar.WindowLocation = "Lower Center"
        bar.ScalarBarLength = 0.5
        bar.TitleFontSize = 14
        bar.LabelFontSize = 12
        n = digits(*rng)
        bar.RangeLabelFormat = f"%-#.{n}g"  # the default, %-#6.1e, shows both ends of 297.0 to 297.3 as 3.0e+02
        if n > 6:  # the automatic labels between the ends have up to 6, and are so many that longer ones run into each other
            parts = min(5, int(w * bar.ScalarBarLength / (9 * len(f"{rng[0]:#.{n}g}"))))  # a character takes 7 pixels
            bar.UseCustomLabels = 1
            bar.CustomLabels = [rng[0] + (rng[1] - rng[0]) * i / parts for i in range(1, parts)]
            bar.AutomaticLabelFormat = 0
            bar.LabelFormat = f"%-.{n}g"
        result["color"] = {
            "field": color_field,
            "component": comp,
            "range": rounded(rng),
            "data_range": rounded(data),
            "exact": list(rng),  # for a second picture with the same colours; not reported
        }

    def label(ts):
        return p.get("title") or f"{p.get('case_name', '')}   {color_field or mode}   t = {ts:g}"

    txt = pvs.Text(Text=label(t))
    td = pvs.Show(txt, view)
    td.Color = fg
    td.FontSize = 14
    td.WindowLocation = "Upper Left Corner"

    # ---------------- camera ----------------
    # A direction vector [dx, dy, dz] places the camera along it (perspective), like "iso".
    cam_dir = [float(v) for v in vdir] if isinstance(vdir, list) else [1.0, -1.0, 1.0]
    if isinstance(vdir, list):
        vdir = "iso"
    if vdir == "auto":
        if slicing:
            nrm = result["slice"]["normal"]
            vdir = "+" + "xyz"[max(range(3), key=lambda i: abs(nrm[i]))]
        else:
            vdir = "iso" if facing is None else "+" + "xyz"[facing]
    cam = view.GetActiveCamera()
    focused = bool(p.get("focus"))
    ext, center = vext, vcenter
    dist = 3 * (max(ext) or big)
    if vdir == "iso":
        norm = sum(c * c for c in cam_dir) ** 0.5 or 1.0
        d = (1.25 if focused else 3.0) * (max(ext) or big) * 3 ** 0.5
        view.CameraPosition = [center[i] + d * cam_dir[i] / norm for i in range(3)]
        view.CameraViewUp = [0, 1, 0] if abs(cam_dir[2]) > 0.99 * norm else [0, 0, 1]
        view.CameraFocalPoint = center
        view.CameraParallelProjection = 0
        if not focused:
            bottom = -0.68 if color_field else -0.9  # above the colour bar
            view.CameraPosition, view.CameraFocalPoint, view.CameraViewAngle = fit_camera(
                in_view, [-c / norm for c in cam_dir], list(view.CameraViewUp), w / h, bottom, float(p.get("zoom") or 1.0)
            )
    else:
        sign = -1.0 if vdir.startswith("-") else 1.0
        axis = AXES[vdir[-1].lower()]
        pos = list(center)
        pos[axis] += sign * dist  # camera sits on the +axis side looking back
        up = [0, 0, 1] if axis != 2 else [0, 1, 0]
        view.CameraPosition = pos
        view.CameraFocalPoint = center
        view.CameraViewUp = up
        view.CameraParallelProjection = 1
        if not focused:
            view.ResetCamera(False)
        # Fit the projected extent tightly, leaving room for the colour bar.
        up_axis = 2 if axis != 2 else 1
        horiz = next(i for i in range(3) if i not in (axis, up_axis))
        half = max(ext[up_axis] / 2 * 1.35, ext[horiz] / 2 / (w / h) * 1.12)
        view.CameraParallelScale = (half or 1.0) / float(p.get("zoom") or 1.0)
    if p.get("zoom") and vdir == "iso" and focused:
        cam.Dolly(float(p["zoom"]))
    result["view"] = vdir if vdir != "iso" else {"iso": cam_dir}

    if seq:
        for i, ts in enumerate(seq["times"]):
            txt.Text = label(ts)
            view.ViewTime = ts
            pvs.SaveScreenshot(os.path.join(seq["dir"], f"frame_{i:05d}.png"), view, ImageResolution=[w, h], TransparentBackground=0)
        emit(result)
        return
    pvs.SaveScreenshot(p["out"], view, ImageResolution=[w, h], TransparentBackground=0)
    result["image"] = p["out"]
    emit(result)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # report errors as structured output
        fail(f"{type(exc).__name__}: {exc}")
