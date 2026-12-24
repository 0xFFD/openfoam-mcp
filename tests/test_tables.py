"""postProcessing tables in the layouts of both OpenFOAM lines."""

import os

import pytest

from openfoam_mcp import postproc
from openfoam_mcp.errors import FoamError


def write(root, path, text, mtime=None):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if mtime:
        os.utime(p, (mtime, mtime))
    return p


def test_openfoam_com_forces(tmp_path):
    """Three names in one tab field, but plain numbers below them."""
    p = write(
        tmp_path, "force.dat",
        "# Force\n# CofR : (0 0 0)\n#\n# Time \ttotal_x total_y total_z\tpressure_x pressure_y pressure_z\tviscous_x viscous_y viscous_z\n"
        "1\t1 2 3\t4 5 6\t7 8 9\n2\t10 20 30\t40 50 60\t70 80 90\n",
    )
    names, arr, _ = postproc.load_table(p)
    assert names == ["Time", *(f"{a}_{b}" for a in ("total", "pressure", "viscous") for b in "xyz")]
    assert arr[1, names.index("pressure_y")] == 50


def test_openfoam_org_nested_forces(tmp_path):
    p = write(tmp_path, "forces.dat", "# Time      \tforces(pressure viscous)\tmoments(pressure viscous)\n1\t((1 2 3) (4 5 6))\t((7 8 9) (10 11 12))\n")
    names, arr, _ = postproc.load_table(p)
    assert arr[0, names.index("forces_viscous_y")] == 5 and arr[0, names.index("moments_pressure_z")] == 9


def test_field_min_max(tmp_path):
    """A row per field, with the field's name (which may hold brackets) and the places of the extremes."""
    p = write(
        tmp_path, "fieldMinMax.dat",
        "# Field minima and maxima\n# Time \tfield\tmin\tlocation(min)\tmax\tlocation(max)\n"
        "1\tmag(U)\t0\t(0 1 2)\t16.35\t(3 4 5)\n1\tp\t-1\t(0 0 0)\t746.5\t(1 1 1)\n2\tmag(U)\t0\t(0 1 2)\t10.9\t(3 4 5)\n2\tp\t-2\t(0 0 0)\t700\t(1 1 1)\n",
    )
    table = postproc.load_table(p)
    names, arr, labels = table
    assert arr.shape[0] == 4 and labels[1] == ["mag(U)", "p", "mag(U)", "p"]
    assert arr[0, names.index("max")] == 16.35 and arr[0, names.index("location(max)_z")] == 5
    rep = postproc.summarize_table(*table[:2], None, 10, labels)
    assert rep["stats"]["mag(U)"]["max"]["last"] == 10.9 and rep["stats"]["p"]["min"]["min"] == -2
    only_p = postproc.select(table, {"field": "p"})
    assert only_p[1].shape[0] == 2
    with pytest.raises(FoamError, match="Values: "):
        postproc.select(table, {"field": "T"})


def test_csv_samples(tmp_path):
    p = write(tmp_path, "line.csv", "x,y,z,p,U_0\n0,0,0,1.5,2\n0.1,0,0,2.5,3\n")
    names, arr, labels = postproc.load_table(p)
    assert names == ["x", "y", "z", "p", "U_0"] and arr[:, 3].tolist() == [1.5, 2.5] and not labels


def test_half_written_last_line(tmp_path):
    p = write(tmp_path, "c.dat", "# Time\tCd\tCl\n1\t0.3\t0.1\n2\t0.4\t0.2\n3\t0.")
    assert postproc.load_table(p)[1].shape == (2, 3)


def test_restarts_are_joined(tmp_path):
    write(tmp_path, "postProcessing/fc/0/c.dat", "# Time\tCd\n1\t1\n2\t2\n3\t3\n", mtime=1000)
    write(tmp_path, "postProcessing/fc/2/c.dat", "# Time\tCd\n3\t30\n4\t40\n", mtime=2000)
    (names, arr, _), starts, note = postproc.merge_restarts(tmp_path, "postProcessing/fc/<time>/c.dat")
    assert names == ["Time", "Cd"] and arr.tolist() == [[1, 1], [2, 2], [3, 30], [4, 40]] and starts == ["0", "2"]
    assert note is None  # only the time it started from is there twice
    assert postproc.find_function(tmp_path, "fc") == "postProcessing/fc/<time>/c.dat"
    with pytest.raises(FoamError, match="Available: fc"):
        postproc.find_function(tmp_path, "nope")


def test_profiles_are_not_joined(tmp_path):
    for t in ("1", "2"):
        write(tmp_path, f"postProcessing/line/{t}/x_U.xy", "# x\tU\n0\t1\n1\t2\n")
    with pytest.raises(FoamError, match="separate profiles"):
        postproc.merge_restarts(tmp_path, "postProcessing/line/<time>/x_U.xy")


def test_repeated_run_from_the_same_time(tmp_path):
    """openfoam.com keeps the old table and writes the new one beside it."""
    old = write(tmp_path, "postProcessing/fc/0/coefficient.dat", "# Time\tCd\n1\t1\n", mtime=1000)
    new = write(tmp_path, "postProcessing/fc/0/coefficient_0.dat", "# Time\tCd\n1\t2\n", mtime=2000)
    (entry,) = postproc.list_outputs(tmp_path)
    assert entry["latest"].endswith("coefficient_0.dat") and entry["from_earlier_runs"] == ["postProcessing/fc/0/coefficient.dat"]
    assert postproc.newest_version(old) == new and postproc.newest_version(new) == new
    # Names that merely end in a number are different tables.
    write(tmp_path, "postProcessing/fc/0/plane_1.dat", "# Time\tCd\n1\t2\n")
    assert len(postproc.list_outputs(tmp_path)) == 2


def test_probe_locations(tmp_path):
    p = write(tmp_path, "p", "# Probe 0 (0.1 0.2 0.3)\n# Probe 1 (1 2 3)\n#   Probe  0  1\n#    Time\n  0.1  5  6\n")
    assert postproc.probe_locations(p) == {"0": [0.1, 0.2, 0.3], "1": [1, 2, 3]}


@pytest.mark.parametrize(
    "rerun,expected,joined,lost",
    [
        ("0", [[1, 10], [2, 20], [3, 30]], ["0"], "2 rows of 2/ (t = 3 to 4)"),
        ("1", [[1, 1], [2, 20], [3, 30]], ["0", "1"], "2 rows of 2/ (t = 3 to 4)"),
    ],
)
def test_a_rerun_replaces_the_run_that_had_gone_further(tmp_path, rerun, expected, joined, lost):
    write(tmp_path, "postProcessing/fc/2/c.dat", "# Time\tCd\n3\t3\n4\t4\n", mtime=2000)
    if rerun != "0":
        write(tmp_path, "postProcessing/fc/0/c.dat", "# Time\tCd\n1\t1\n2\t2\n", mtime=1000)
    write(tmp_path, f"postProcessing/fc/{rerun}/c.dat", "# Time\tCd\n" + "".join(f"{t:g}\t{v:g}\n" for t, v in expected if v >= 10), mtime=3000)
    (_, arr, _), starts, note = postproc.merge_restarts(tmp_path, "postProcessing/fc/<time>/c.dat")
    assert arr.tolist() == expected and starts == joined and lost in note
    (entry,) = postproc.list_outputs(tmp_path)
    assert entry["latest"] == f"postProcessing/fc/{rerun}/c.dat" and entry["times"] == [*joined, "2"] and "from_earlier_runs" not in entry


def pieces(root, *runs, name="c.dat"):
    """Tables as (start time, times of the rows, value, age)."""
    for start, times, value, mtime in runs:
        write(root, f"postProcessing/fc/{start}/{name}", "# Time\tCd\n" + "".join(f"{t}\t{value}\n" for t in times), mtime=mtime)
    (_, arr, _), starts, note = postproc.merge_restarts(root, f"postProcessing/fc/<time>/{name}")
    (entry,) = postproc.list_outputs(root)
    return arr.tolist(), starts, note, entry["latest"].split("/")[2]


def test_a_rerun_with_rarer_output_replaces_what_lies_before_its_first_row(tmp_path):
    rows, starts, note, latest = pieces(tmp_path, ("0", [1, 2, 3, 4, 5, 6], 1, 1000), ("2", [6], 9, 2000))
    assert rows == [[1, 1], [2, 1], [6, 9]] and starts == ["0", "2"] and "4 rows of 0/ (t = 3 to 6)" in note and "a run from 2 was" in note
    rows, starts, note, latest = pieces(tmp_path, ("0", [5], 7, 3000))
    assert rows == [[5, 7]] and starts == ["0"] and latest == "0"


def test_a_rerun_that_has_written_no_row_yet_deletes_nothing(tmp_path):
    rows, starts, note, latest = pieces(tmp_path, ("0", [], 0, 3000), ("2", [3, 4], 1, 1000))
    assert rows == [[3, 1], [4, 1]] and "A newer run from 0 has written no row of this table yet" in note and latest == "0"


@pytest.mark.parametrize("ages", [(1.4, 0.2, 1.4, 0, 0.9), (0, 0, 0, 0, 0), (0.02, 0.01, 0, 0.03, 0.01)])
def test_parts_of_one_run_may_be_copied_in_any_order(tmp_path, ages):
    runs = [(str(t), [t + 250, t + 500], 1, 1000 + age) for t, age in zip((0, 500, 1000, 1500, 2000), ages, strict=True)]
    rows, starts, note, latest = pieces(tmp_path, *runs)
    assert len(rows) == 10 and starts == ["0", "500", "1000", "1500", "2000"] and latest == "2000"
    if ages[0] > 1:  # long enough for a small case to run again
        assert note.startswith("0/ was written 1.2 s after 500/. If that was a rerun") and note.endswith("the rows after 500 belong to an earlier run.")
    else:
        assert note is None


def test_a_quick_rerun_that_ends_where_the_older_run_went_on(tmp_path):
    rows, starts, note, latest = pieces(tmp_path, ("2", [3, 4], 1, 1000), ("0", [1, 2], 5, 1003))
    assert rows == [[1, 5], [2, 5]] and starts == ["0"] and latest == "0" and "2 rows of 2/ (t = 3 to 4)" in note and "not certain" in note


def test_runs_a_few_seconds_apart_that_overlap(tmp_path):
    rows, starts, note, latest = pieces(tmp_path, ("2", [3, 4], 1, 1000), ("0", [1, 2, 3], 5, 1001))
    assert rows == [[1, 5], [2, 5], [3, 5]] and "only seconds apart, so this is not certain" in note and latest == "0"


def test_the_columns_of_a_replaced_run_do_not_matter(tmp_path):
    write(tmp_path, "postProcessing/probes/2/p", "# Time\t0\n3\t3\n", mtime=1000)
    write(tmp_path, "postProcessing/probes/0/p", "# Time\t0\t1\n1\t5\t6\n", mtime=2000)
    assert postproc.merge_restarts(tmp_path, "postProcessing/probes/<time>/p")[0][0] == ["Time", "0", "1"]
    # Copied in one go, all files may be of the same age: then the later start counts.
    os.utime(tmp_path / "postProcessing/probes/2/p", (2000, 2000))
    with pytest.raises(FoamError, match="columns differ"):
        postproc.merge_restarts(tmp_path, "postProcessing/probes/<time>/p")


def test_sets_with_numbered_names(tmp_path):
    """`line` and `line_2` are two sets, also at time 2: only histories get the start time appended to their name."""
    for name in ("line", "line_2"):
        write(tmp_path, f"postProcessing/s/2/{name}.xy", "# y\tp\n0\t1\n")
    assert {e["latest"] for e in postproc.list_outputs(tmp_path)} == {"postProcessing/s/2/line.xy", "postProcessing/s/2/line_2.xy"}
    p = tmp_path / "postProcessing/s/2/line.xy"
    assert postproc.newest_version(p) == p


def test_functions_of_regions_and_with_blanks(tmp_path):
    table = "# Time\tCd\n1\t1\n"
    for path in ("fluid/inletU/0/v.dat", "solid/T1/0/v.dat", "fluid/T1/0/v.dat", "hot work/0/v.dat", "pr/topAir/0/T"):  # the last: probes of openfoam.com
        write(tmp_path, f"postProcessing/{path}", table)
    for name, path in (("inletU", "fluid/inletU"), ("fluid/T1", "fluid/T1"), ("fluid/inletU", "fluid/inletU"), ("hot work", "hot work"), ("pr", "pr/topAir")):
        assert postproc.find_function(tmp_path, name).startswith(f"postProcessing/{path}/"), name
    with pytest.raises(FoamError, match="several tables.*fluid/T1/.*solid/T1/"):
        postproc.find_function(tmp_path, "T1")
    with pytest.raises(FoamError, match="Available: fluid/T1, fluid/inletU, hot work, pr/topAir, solid/T1"):
        postproc.find_function(tmp_path, "v.dat")


def test_a_header_with_names_of_fields_that_were_not_found(tmp_path):
    """The rows leave them out, and nothing tells which of the others the values belong to."""
    p = write(tmp_path, "postProcessing/av/0/v.dat", "# Time\tareaAverage(nope)\tareaAverage(p)\n1\t5\n2\t6\n")
    table = postproc.load_table(p)
    assert table[0] == ["Time", "col1"] and table[1].tolist() == [[1, 5], [2, 6]]
    note = postproc.names_note(p, table)
    assert "names 3 columns (Time, areaAverage(nope), areaAverage(p)), but the rows hold fewer" in note
    assert note in postproc.merge_restarts(tmp_path, "postProcessing/av/<time>/v.dat")[2]
    whole = write(tmp_path, "w.dat", "# Time\ta\tb\n1\t5\t6\n")
    assert postproc.names_note(whole, postproc.load_table(whole)) is None


@pytest.mark.parametrize(
    "fields,row,expected",
    [
        ("nope U p", "(1 0 0)\t5", ["col1_x", "col1_y", "col1_z", "col2"]),
        ("p nope U", "5\t(1 0 0)", ["col1", "col2_x", "col2_y", "col2_z"]),
        ("nope U", "(1 0 0)", ["col1_x", "col1_y", "col1_z"]),
        ("nope nope2 U", "(1 0 0)", ["col1_x", "col1_y", "col1_z"]),  # as many names as numbers
        ("U p", "(1 0 0)\t5", ["average(U)_x", "average(U)_y", "average(U)_z", "average(p)"]),
    ],
)
def test_the_components_of_a_vector_do_not_make_up_for_missing_fields(tmp_path, fields, row, expected):
    p = write(tmp_path, "v.dat", "# Time\t" + "\t".join(f"average({f})" for f in fields.split()) + f"\n1\t{row}\n2\t{row}\n3\t{row[:7]}")
    table = postproc.load_table(p)
    assert table[0] == ["Time", *expected] and table[1].shape == ((3 if row.endswith(")") and row[0] == "(" else 2), len(expected) + 1)
    assert (postproc.names_note(p, table) is None) == ("nope" not in fields)


def test_a_field_that_only_the_first_row_lacks(tmp_path):
    p = write(tmp_path, "v.dat", "# Time\taverage(UMean)\taverage(p)\n0\t5\n1\t(1 2 3)\t5\n2\t(1 2 3)\t6\n")
    table = postproc.load_table(p)
    assert table[0] == ["Time", "average(UMean)_x", "average(UMean)_y", "average(UMean)_z", "average(p)"] and table[1][:, 4].tolist() == [5, 6]
    assert postproc.names_note(p, table) is None


def test_files_without_column_names_are_listed(tmp_path):
    write(tmp_path, "postProcessing/lines/2/a_p.xy", "0 1\n1 2\n")
    with pytest.raises(FoamError, match="read by path: postProcessing/lines/2/a_p.xy"):
        postproc.find_function(tmp_path, "lines")
