"""Dictionaries and field files: the notations that trip up a simple parser."""

import gzip

import numpy as np
import pytest

from openfoam_mcp import dictparse, fields, mesh
from openfoam_mcp import server as S
from openfoam_mcp.errors import FoamError
from openfoam_mcp.foam import _as_written, has_if_blocks, split_entry

HEAD = 'FoamFile\n{{\n    version 2.0;\n    format {fmt};\n    arch "LSB;label=32;scalar=64";\n    class {cls};\n    object x;\n}}\n'


def test_scheme_names_hold_brackets():
    d = dictparse.parse(
        "divSchemes\n{\n    default none;\n    div(phi,U) Gauss linearUpwind grad(U);\n    div(phi,k) Gauss upwind;\n"
        "    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n"
    )["divSchemes"]
    assert list(d) == ["default", "div(phi,U)", "div(phi,k)", "div(((rho*nuEff)*dev2(T(grad(U)))))"]
    assert d["div(phi,U)"] == "Gauss linearUpwind grad(U)"


BY_HAND = """
speed 5;
#includeEtc "caseDicts/setConstraintTypes"
#includeIfPresent "a b"
#include $FOAM_CASE/system/other
functions
{
    #includeFunc yPlus
    #includeFunc patchAverage
    (
        name=inlet,  // (where
        patch=inlet, fields=(p "U.*")
    )
    #includeFunc streamlinesLine(name=lines, start=(0 0 0), end=(1 0 0))
    #remove a
    #remove (b "c.*")
}
mode on;
#ifeq ($mode off)
n 1;
#else
n 2;
#endif
sub { $speed; b #calc "2*$speed"; #includeFunc residuals(p, U)
}
last 1;
"""
WRITTEN = """
speed           5;

#includeEtc     "caseDicts/setConstraintTypes"
#includeIfPresent "a b"
#include        $FOAM_CASE/system/other
functions
{
    #includeFunc    yPlus    #includeFunc    patchAverage ( "name=inlet,  // (where\\
        patch=inlet, fields=(p \\"U.*\\")\\
    " )    #includeFunc    streamlinesLine ( "name=lines, start=(0 0 0), end=(1 0 0)" )    #remove         a    #remove         ( b "c.*" )}

mode            on;

#ifeq           ( $mode off )
n               1;

#else
n               2;

#endif
sub
{
    $speed          ;
    b               #calc "2*$speed";
    #includeFunc    residuals ( "p, U" )}

last            1;
"""


def test_directives_as_foamdictionary_writes_them():
    """That of openfoam.org puts what follows a directive, a keyword or the closing brace, on the same line."""
    d = dictparse.parse(WRITTEN)
    assert d == dictparse.parse(BY_HAND)
    assert list(d) == [
        "speed", '#includeEtc "caseDicts/setConstraintTypes"', '#includeIfPresent "a b"', "#include $FOAM_CASE/system/other", "functions",
        "mode", "#ifeq ($mode off)", "n", "#else", "#endif", "sub", "last",
    ]
    assert list(d["functions"]) == [
        "#includeFunc yPlus", '#includeFunc patchAverage(name=inlet, patch=inlet, fields=(p "U.*"))',
        "#includeFunc streamlinesLine(name=lines, start=(0 0 0), end=(1 0 0))", "#remove a", '#remove (b "c.*")',
    ]
    assert d["sub"] == {"$speed": "", "b": '#calc "2*$speed"', "#includeFunc residuals(p, U)": None}


def test_directives_that_take_the_whole_line():
    d = dictparse.parse('#if $x > 1 // why\na 1;\n#endif\n#message "a; b"\nb 2; # a comment; of a data file\nc 3;\n')
    assert list(d) == ["#if $x > 1", "a", "#endif", '#message "a; b"', "b", "#a comment; of a data file", "c"]


def test_macros_and_code_in_dictionaries():
    d = dictparse.parse("$a\nb { ${c}\n d ${e}x; }\nf #eval{ 2*$g };\n#codeStream { code #{ x; } #}; }\nh { $:i.j; k ($l 1); }\nm (${n} 1);\n")
    assert d == {
        "$a": "", "b": {"${c}": "", "d": "${e}x"}, "f": "#eval { 2*$g }", "#codeStream": {"code": "#{ x; } #}"},
        "h": {"$:i.j": "", "k": "($l 1)"}, "m": "(${n} 1)",
    }


def test_entries_that_are_defined_twice():
    text = "a 1; sub { b 1; c 1; } a 2; sub { b 2; } functions { #includeFunc x\n } '.*' 1;"
    for path, counts in (("a", [2]), ("sub/b", [2, 2]), ("sub/c", [2, 1]), ("functions", [1]), ("d", []), ("sub/d", [2]), ("a/b", [2])):
        assert dictparse.definitions(text, path.split("/")) == counts, path


@pytest.mark.parametrize(
    "text,keyword",
    [
        ("n 5; a $n; n 10; b $n;", "n"), ("n 5; a ${n}; n 10;", "n"), ("s { n 1; } a $s.n; s { n 2; }", "s"), ("a { n 5; b { c $..n; } n 10; }", "n"),
        ("n (1 $b); m $n; n 2;", "n"), ('n 5;\n#include "x"\nn 10;', "n"), ("s { a 1; } $s; a 2; $s;", "$s"), ("s { a 1; } b 1; $s; b 2;", "b"),
        ("#inputMode protect\na 1; a 2;", "a"), ("#inputMode merge\na 1; a 2;", None),
        ("n 5; n 10; b $m;", None), ('#include "x"\nn 5; n 10;', None), ("n 5; n 10;", None), ("a { n 1; } b { n 2; } c $a.n;", None),
    ],
)
def test_definitions_that_cannot_be_merged(text, keyword):
    """openfoam.com's foamDictionary leaves one entry, at the first place and with the last value."""
    assert dictparse.order_matters(text) == keyword


@pytest.mark.parametrize(
    "text,readable",
    [
        ('{ #includeFunc a }', '{ #includeFunc a\n }'), ('a { #include "b" c 1; }', 'a { #include "b"\n c 1; }'), ('#include "a";\nb 1;', '#include "a";\nb 1;'),
        ("a #eval{ 1 + {2} };", "a #eval #{ 1 + {2} #};"), ("a ( #eval{1} 2 );", "a ( #eval #{1#} 2 );"), ("$a\nb 1;", "$a;\nb 1;"), ("${a};", "$a;"),
        ("b { $a }", "b { $a; }"), ("a ${b};", "a ${b};"), ("a ( $b\n $c );", "a ( $b\n $c );"), ("a { $b; c 1; }", "a { $b; c 1; }"),
        ("a 4{$n};", "a 4{$n};"), ('a "#eval{1} $b"; // ${c}\n', 'a "#eval{1} $b"; // ${c}\n'), ("$a { b 1; }", "$a { b 1; }"),
    ],
)
def test_spelling_that_openfoam_com_reads_unexpanded(text, readable):
    assert dictparse.unexpanded(text) == readable and dictparse.unexpanded(readable) == readable


def test_what_openfoam_com_writes_unexpanded():
    written = b'functions\n{\n#includeFuncfunctions1 "#includeFunc yPlus";\n#includefunctions2 "#include \\"a b\\"";\n    "$a"            ;\n    b "#x"; $c;\n}\n'
    assert _as_written(written) == b'functions\n{\n#includeFunc yPlus\n#include "a b"\n    $a;\n    b "#x"; $c;\n}\n'


def test_where_conditions_begin():
    for text in (b"#if 1\n", b"a 1;\n  #ifeq ($a b)\n", b"a { #if $x\n"):
        assert has_if_blocks(text), text
    for text in (b"// #if 1\n", b"/*\n#if 1\n*/", b"code #{\n#if X\n#endif\n#};", b'a "\n#if 1";', b'#ifPresent\n#include "if"'):
        assert not has_if_blocks(text), text


def test_entries_beside_patterns(tmp_path, monkeypatch):
    assert split_entry('solvers/"(U|k)/x.*"/tolerance') == ["solvers", '"(U|k)/x.*"', "tolerance"]
    assert split_entry("divSchemes/div(phi,U)") == ["divSchemes", "div(phi,U)"]
    keywords = ["p", '"(U|k)"', '".*Final"', '"(U|k)Final"']
    for name, pattern in (("p", None), ("U", '"(U|k)"'), ("UFinal", '"(U|k)Final"'), ("pFinal", '".*Final"'), ("T", None), ('"(U|k)"', None), ("(U|k)", None)):
        assert S._covering(keywords, name) == pattern
    monkeypatch.setattr(S, "_level", lambda d, rel, entry: keywords)
    for entry, how in (
        ("solvers/p", ("solvers/p", "-set")),
        ("solvers/U", ("solvers/U", "-add")),  # -set would empty the pattern that applies to U
        ('solvers/"(U|k)"', ('solvers/"(U|k)"', "-set")),
        ("solvers/(U|k)", ('solvers/"(U|k)"', "-set")),
        ("solvers/(e|h)", ('solvers/"(e|h)"', "-add")),
        ("div(phi,U)", ("div(phi,U)", "-add")),
    ):
        assert S._how_to_set(tmp_path, "system/x", entry) == how


@pytest.mark.parametrize("value", ["100", "$x;", "uniform (1 0 0);", "{ a 1; b { c 2; } }", '{ code #{ os << "}"; #}; }', '#calc "1; 2"', "List<scalar> 2{1}",
                                   "( { a 1; } { b 2; } )", "${{ 1 + 2 }}", "{ #includeFunc yPlus }", '"a;b}"', "Gauss linearUpwind grad(U)", ""])
def test_values_that_are_one_value(value):
    S._check_value("x", value)


@pytest.mark.parametrize("value", ["1; b 2", "{ a 1; } b 2", "{ a 1; } } b { c 1;", "{ a 1;", "uniform 1; type zeroGradient;", "{ a { b 1; }"])
def test_what_foamdictionary_would_drop_is_refused(value):
    with pytest.raises(FoamError, match="Nothing was changed"):
        S._check_value("x", value)


def test_narrow_ranges_keep_their_width():
    p = np.array([[101325.0412], [101326.4611], [101325.5]])
    assert fields._mmm(p) == [101325.04, 101326.46, 101325.67]
    assert fields._mmm(np.array([[1.23456789], [2.0]])) == [1.23457, 2, 1.61728]
    assert fields._mmm(np.array([[5.0], [5.0]])) == [5, 5, 5] and str(fields._mmm(np.array([[1.0], [np.nan]]))[0]) == "nan"


@pytest.mark.parametrize("n", [3, 60, 95, 96, 97, 98, 99, 100, 101, 200, 1000])
def test_every_length_of_an_ascii_list(tmp_path, n):
    """The units before a value are stripped from the first 200 characters: the numbers around that limit must not merge."""
    p = tmp_path / "alpha"
    p.write_text(
        HEAD.format(fmt="ascii", cls="volScalarField") + "dimensions [0 0 0 0 0 0 0];\n\n"
        f"internalField   nonuniform List<scalar> \n{n}\n(\n" + "\n".join("1" for _ in range(n)) + "\n)\n;\n\nboundaryField\n{\n    w { type zeroGradient; }\n}\n"
    )
    assert fields.field_stats(p)["internal"] == {"count": n, "min_max_mean": [1, 1, 1]}


def test_units_macros_and_compression(tmp_path):
    text = (
        HEAD.format(fmt="ascii", cls="volVectorField") + "dimensions [velocity];\n\ninternalField uniform [m/s] (3 4 0);\n\n"
        "boundaryField\n{\n    inlet { type fixedValue; value uniform (10 0 0); }\n    wall { type fixedValue; value $internalField; }\n}\n"
    )
    p = tmp_path / "U.gz"
    p.write_bytes(gzip.compress(text.encode()))
    rep = fields.field_stats(p)
    assert rep["internal"]["value"] == [3, 4, 0] and rep["patches"]["inlet"]["value"] == [10, 0, 0]
    assert "$internalField" in str(rep["patches"]["wall"])


def test_an_initial_field_given_by_zones(tmp_path):
    p = tmp_path / "alpha"
    text = "internalField\n{\n    type zonal;\n    defaultValue 0;\n    zones { water { type box; value 1; } }\n}\n\nboundaryField\n{\n    wall { type zeroGradient; }\n}\n"
    p.write_text(HEAD.format(fmt="ascii", cls="volScalarField") + "dimensions [];\n\n" + text)
    assert fields.field_stats(p)["internal"]["raw"] == "{ type zonal; defaultValue 0; zones { water { type box; value 1; } } }"


def test_binary_field(tmp_path):
    data = np.arange(30, dtype="<f8").reshape(10, 3)
    p = tmp_path / "U"
    p.write_bytes(
        HEAD.format(fmt="binary", cls="volVectorField").encode() + b"dimensions [0 1 -1 0 0 0 0];\n\ninternalField nonuniform List<vector> \n10\n("
        + data.tobytes() + b")\n;\n\nboundaryField\n{\n    inlet { type fixedValue; value uniform (1 0 0); }\n}\n"
    )
    rep = fields.field_stats(p)
    assert rep["internal"]["count"] == 10 and rep["internal"]["x"] == [0, 27, 13.5]


def test_check_mesh_reports_the_last_time():
    one = "Time = {t}\n\nMesh stats\n    points:           8\n    cells:            {n}\n\nChecking geometry...\n    Max aspect ratio = 1 OK.\n{end}\n"
    text = one.format(t=0, n=100, end="Mesh OK.") + "\n" + one.format(t=1, n=400, end=" ***High aspect ratio cells found, Max aspect ratio: 2000, number of cells 9\n\nFailed 1 mesh checks.")
    rep = mesh.parse_check_mesh(text)
    assert rep["stats"]["cells"] == 400 and rep["verdict"] == "FAILED 1 mesh checks"
    assert rep["meshes_at_other_times"]
