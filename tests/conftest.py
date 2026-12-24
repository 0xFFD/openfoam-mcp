"""On GitHub, give the reasons for failures as annotations: unlike the log, these can be read without signing in."""

import os


def _escaped(text: str, name: bool = False) -> str:
    for char in "%\r\n" + ":," * name:
        text = text.replace(char, f"%{ord(char):02X}")
    return text


def _first(text: str) -> str:
    return next((line[:200] for line in text.splitlines() if line.startswith("E ")), "")


def pytest_terminal_summary(terminalreporter):
    failed = [r for kind in ("failed", "error") for r in terminalreporter.stats.get(kind, [])]
    if not failed or not os.environ.get("GITHUB_ACTIONS"):
        return
    # GitHub keeps ten of them per step, so further ones share the last.
    reasons = [(r.nodeid, r.longreprtext[-1500:]) for r in failed[:9]]
    if more := failed[9:]:
        reasons.append((f"{len(more)} more", "\n".join(f"{r.nodeid} {_first(r.longreprtext)}" for r in more)))
    for title, text in reasons:
        terminalreporter.write_line(f"::error title={_escaped(title, True)}::{_escaped(text)}")
