"""Lightweight reader for OpenFOAM dictionary files.

Used only for fast, read-only summaries. Edits always go through OpenFOAM's own
`foamDictionary` so that writes are exactly as robust as OpenFOAM itself.

Values are returned as raw strings (tokens joined with single spaces); sub-dictionaries
become nested dicts. Directives such as `#include "x"` are kept as keys with value None.
"""

from __future__ import annotations

import gzip
import mmap
import re
from collections.abc import Iterator
from pathlib import Path

_PUNCT = set("{}();[]")
_STARTS = set("{};")  # what comes before a keyword or a directive
# Directives that take nothing, those that take a condition in brackets, and those that take a name or string on the same
# line, a list in brackets, or both. The rest of the line belongs to all others: `#if $x` of openfoam.com, `#message "..."`.
_BARE = re.compile(r"else|endif|print|dump|exit|endCodeBlock|code(?:Block|Dict|Stream)\w*")
_CONDITION = re.compile(r"if|ifeq|elif")
_NAMED = re.compile(r"s?include\w*|codeInclude|calcInclude\w*|remove|inputMode|stream")
_ARGUMENT = re.compile(r'[ \t]*("(?:\\.|[^"\\])*"|(?:(?!//|/\*)(?:\$\{[^}\n]*\}|[^\s(){};"]))+)', re.S)
_STRING_OR_BLANKS = re.compile(r'("(?:\\.|[^"\\])*")|(?:\s|//[^\n]*|/\*.*?\*/)+', re.S)
_ONE_STRING = re.compile(r'\(\s*"((?:\\.|[^"\\])*)"\s*\)', re.S)
_BRACES = re.compile(r"\{(?:[^{}\n]|\{[^{}\n]*\})*\}")
_MACRO = re.compile(rf'\$(?:{_BRACES.pattern}|\[[^\]]*\]|[^\s;()\[\]{{}}"])+')
_LIST_HEAD = re.compile(r"nonuniform\s+List<(\w+)>\s+(\d+)\s*([({])")
_NESTED_END = re.compile(r"\)\s*\)")


def tokenize(text: str) -> list[str]:
    return [token for token, _, _ in _scan(text)]


def _scan(text: str) -> Iterator[tuple[str, int, int]]:
    """The tokens with their places in the text. Those of directives begin with a zero byte."""
    i, n, keyword = 0, len(text), True  # may one stand here? `$macro` in its place needs no semicolon
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if text.startswith("#{", i):
            j = text.find("#}", i + 2)
            j = n if j < 0 else j + 2
            token = text[i:j]
        elif c == "#" and keyword:
            token, j = _directive(text, i)
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j += 1
            token = text[i:j]
        elif c in _PUNCT:
            token, j = c, i + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in _PUNCT and not text.startswith("//", j):
                j += 1
                if text[j - 1] == "$" and (braces := _BRACES.match(text, j)):  # ${name}
                    j = braces.end()
                if j < n and text[j] == "(" and not (text[i].isdigit() or text[i] in "+-."):
                    j = _word_parens(text, j)  # `div(phi,U)` is one word, `4((0 0 0) ...` is not
                    if text[j : j + 1] == "(":
                        break
            token = text[i:j]
        yield token, i, min(j, n)
        i, keyword = j, token in _STARTS or token[0] == "\0" or (keyword and token[0] == "$")


def _directive(text: str, at: int) -> tuple[str, int]:
    """A directive with its arguments, spelled the same however the file has it, and where it ends: openfoam.org's
    foamDictionary writes the next keyword, or the closing brace, on the same line."""
    m = re.compile(r"#[ \t]*(\w*)").match(text, at)
    name, end = m[1], m.end()
    if _BARE.fullmatch(name):
        return f"\0#{name}", end
    if _NAMED.fullmatch(name):
        arg = _ARGUMENT.match(text, end)
        end = arg.end() if arg else end
        end, group = _group(text, end)
        if "include" in name.lower() and (string := _ONE_STRING.fullmatch(group)):  # foamDictionary has made one of the arguments
            group = "(" + re.sub(r"\\(.)", r"\1", string[1], flags=re.S) + ")"
        return f"\0#{name} {arg[1] if arg else ''}{_one_line(group)}", end
    start = end
    if _CONDITION.fullmatch(name):
        end, group = _group(text, end)
        if group and not re.compile(r"[ \t]*[(&|=<>!+*%?-]").match(text, end):
            return f"\0#{name} {_one_line(group)}", end
    line = re.split(r"//|/\*|\n", text[start : start + 10_000], maxsplit=1)[0]
    return f"\0#{name}{_one_line(' ' + line)}", start + len(line)


def _group(text: str, at: int) -> tuple[int, str]:
    """A list in brackets after `at`, and where it ends. Brackets in quotes and comments do not count."""
    blanks = _STRING_OR_BLANKS.match(text, at)
    start = blanks.end() if blanks and not blanks[1] else at
    depth = 0
    for m in re.compile(rf"{_STRING_OR_BLANKS.pattern}|[()]", re.S).finditer(text, start) if text[start : start + 1] == "(" else ():
        depth += {"(": 1, ")": -1}.get(m[0], 0)
        if depth == 0:
            return m.end(), text[start : m.end()]
    return at, ""


def _one_line(text: str) -> str:
    text = _STRING_OR_BLANKS.sub(lambda m: m[1] or " ", text)
    return re.sub(r"(?<=\() | (?=\))", "", text).rstrip()


def _word_parens(text: str, at: int) -> int:
    """End of the parentheses that open at `at` if they belong to a word, i.e. close before any white space; else `at`."""
    depth = 0
    for k in range(at, min(len(text), at + 1000)):
        c = text[k]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return k + 1
        elif c.isspace() or c in ';{}"':
            break
    return at


def _join(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        t = t.removeprefix("\0")
        if not out or out.endswith(("(", "[")) or t in (")", "]"):
            out += t
        else:
            out += " " + t
    return out


def _parse_dict(tokens: list[str], pos: int, top: bool, new=dict) -> tuple[dict, int]:
    result = new()
    n = len(tokens)
    while pos < n:
        tok = tokens[pos]
        if tok == "}":
            if top:
                pos += 1
                continue
            return result, pos + 1
        if tok == ";":
            pos += 1
            continue
        if tok.startswith("\0"):
            key = tok[1:]
            pos += 1
            result[key] = None
            if pos < n and tokens[pos] == "{":  # #codeDict
                result[key], pos = _parse_dict(tokens, pos + 1, top=False, new=new)
            continue
        key = tok
        pos += 1
        if pos < n and tokens[pos] == "{":
            sub, pos = _parse_dict(tokens, pos + 1, top=False, new=new)
            result[key] = sub
            continue
        if key[0] == "$":  # the contents of another dictionary; there may be no semicolon
            result[key] = ""
            continue
        depth = 0
        start = pos
        while pos < n:
            t = tokens[pos]
            if t in ("(", "[", "{"):
                depth += 1
            elif t in (")", "]", "}"):
                if depth == 0:
                    break
                depth -= 1
            elif t == ";" and depth == 0:
                break
            pos += 1
        result[key] = _join(tokens[start:pos])
        if pos < n and tokens[pos] == ";":
            pos += 1
    return result, pos


def parse(text: str, elide: bool = True) -> dict:
    """Parse dictionary text into nested dicts of raw string values.

    With `elide`, large `nonuniform List<T> N (...)` payloads are replaced by a short placeholder.
    """
    if elide:
        text = _elide_lists(text)
    result, _ = _parse_dict(tokenize(text), 0, top=True)
    return result


class _All(dict):
    """A parsed dictionary that remembers the entries which are defined more than once, too."""

    def __init__(self):
        super().__init__()
        self.all: list[tuple[str, object]] = []

    def __setitem__(self, key, value):
        self.all.append((key, value))
        super().__setitem__(key, value)


def definitions(text: str, keywords: list[str]) -> list[int]:
    """How often a file defines each keyword on the path to an entry, as far as there is such a path."""
    level = [_parse_dict(tokenize(_elide_lists(text)), 0, top=True, new=_All)[0]]
    counts = []
    for word in keywords:
        found = [v for d in level for k, v in d.all if k.strip('"') == word.strip('"')]
        if not found:
            break
        counts.append(len(found))
        level = [v for v in found if isinstance(v, _All)]
    return counts


def order_matters(text: str) -> str | None:
    """A keyword whose definitions cannot be merged into one, at the place of the first and with the value of the last, as
    openfoam.com's foamDictionary does: something between them uses the first, or may define it as well."""
    if "$" not in text and "#" not in text:
        return None
    tokens = tokenize(_elide_lists(text))
    used = set(re.findall(r"\w+", " ".join(_MACRO.findall(" ".join(tokens)))))
    keep_first = any(re.match(r"\0#inputMode (?!merge|default)", t) for t in tokens)

    def look(entries: list[tuple[str, object]]) -> str | None:
        places: dict[str, list[int]] = {}
        for i, (key, _) in enumerate(entries):
            places.setdefault(key, []).append(i)
        for key, at in places.items():
            if len(at) > 1 and key[0] != "#":
                words = set(re.findall(r"\w+", key))
                if key[0] == "$" or keep_first or words and words <= used or any(k[0] in "#$" for k, _ in entries[at[0] : at[-1]]):
                    return key
            if found := look([x for i in at if isinstance(entries[i][1], _All) for x in entries[i][1].all]):
                return found
        return None

    return look(_parse_dict(tokens, 0, top=True, new=_All)[0].all)


def unexpanded(text: str) -> str:
    """The same dictionary, spelled so that openfoam.com's foamDictionary can read it without expanding it. In that mode a
    directive takes the whole line, `$macro` needs a semicolon, and `${macro};` and most `#eval{...}` are errors."""
    scan = [*_scan(text), ("", len(text), len(text))]
    out, done, i, inside = "", 0, 0, "{"
    while i < len(scan) - 1:
        token, start, end = scan[i]
        keyword = inside[-1:] == "{" and (i == 0 or scan[i - 1][0] in _STARTS or scan[i - 1][0][0] == "\0")
        i += 1
        if token == "#eval" and scan[i][0] == "{" and (close := _closing(scan, i)):
            out += f"{text[done:start]}#eval #{{{text[scan[i][2] : scan[close][1]]}#}}"
            done, i = scan[close][2], close + 1
            continue
        if keyword and (name := re.fullmatch(r"\$\{([\w./:^]+)\}", token)):
            out, done = f"{out}{text[done:start]}${name[1]}", end
        if token in ("{", "(", "["):
            inside += "(" if i > 1 and scan[i - 2][0].isdigit() else token  # `4{0}` is a list
        elif token in ("}", ")", "]"):
            inside = inside[:-1]
        after, at, _ = scan[i]
        if token[0] == "\0":
            if after == ";":
                (after, at, _), end = scan[i + 1], at + 1
            if after and "\n" not in text[end:at]:
                out, done = out + text[done:end] + "\n", end
        elif keyword and token[0] == "$" and (after in ("", "}") or after not in (";", "{") and "\n" in text[end:at]):
            out, done = out + text[done:end] + ";", end
    return out + text[done:]


def _closing(scan: list[tuple[str, int, int]], at: int) -> int | None:
    """Where the brace is closed that is opened by the token at `at`."""
    depth = 0
    for i in range(at, len(scan)):
        depth += {"{": 1, "}": -1}.get(scan[i][0], 0)
        if depth == 0:
            return i
    return None


def _elide_lists(text: str, threshold: int = 50) -> str:
    """Replace large `nonuniform List<T> N (...)` payloads with a placeholder to keep parsing fast."""
    out = []
    pos = 0
    for m in _LIST_HEAD.finditer(text):
        if m.start() < pos:
            continue
        count = int(m.group(2))
        if count < threshold:
            continue
        # Find the end without walking over the values one by one: a list of vectors ends at the first `))`.
        if m.group(3) == "{":
            end = text.find("}", m.end()) + 1
        elif m.group(1) in ("scalar", "label", "bool"):
            end = text.find(")", m.end()) + 1
        else:
            close = _NESTED_END.search(text, m.end())
            end = close.end() if close else 0
        out.append(text[pos : m.start()])
        out.append(f"nonuniform<{count}_values>")
        pos = end or len(text)
    out.append(text[pos:])
    return "".join(out)


def _parse_bytes(data: bytes) -> dict:
    if re.search(rb"format\s+binary", data[:4000]):
        from .fields import decode

        return parse(decode(data)[0])
    return parse(data.decode(errors="replace"))


def read(path: Path, max_bytes: int = 8_000_000) -> dict:
    """Parse a dictionary file (also gzipped or in binary format). Very large field files are parsed from
    `boundaryField` on."""
    size = path.stat().st_size
    if path.suffix == ".gz" or size <= max_bytes:
        return _parse_bytes(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        at = mm.find(b"\nboundaryField")
        head = mm[: min(size, 4096)].split(b"internalField")[0]
        tail = mm[at:] if at >= 0 and size - at <= max_bytes else b""
    data = _parse_bytes(head + tail)
    data.setdefault("internalField", "<large field, not parsed>")
    return data


def get(data: dict, path: str, default=None):
    """Fetch `a/b/c` from nested dicts."""
    cur = data
    for part in path.split("/"):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def slashes(data: dict, entry: list[str]) -> str:
    """The path of an entry, with a slash for each dot that follows the name of a sub-dictionary, as in `SIMPLE.consistent`. A
    name that is there as it stands, such as `rho.air`, keeps its dots."""
    path, rest = [], [*entry]
    while rest and isinstance(data, dict):
        name = rest.pop(0)
        words = name.split(".") if name not in data and not re.search(r'["#*|+?\[]', name) else []  # patterns have dots too
        heads = (".".join(words[:n]) for n in range(len(words) - 1, 0, -1))
        if head := next((h for h in heads if isinstance(data.get(h), dict)), None):
            rest.insert(0, name[len(head) + 1 :])
            name = head
        path.append(name)
        data = data.get(name)
    return "/".join([*path, *rest])


def first_word(value) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value.split()[0].strip('"')
