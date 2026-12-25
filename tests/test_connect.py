import subprocess

import pytest

from bibctl import BibctlError, connect
from bibctl.cli import main


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A computer with Claude Code and Codex, whose commands are only recorded."""
    calls = []
    monkeypatch.setattr(connect.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(connect, "command", lambda: "/opt/bibctl")
    monkeypatch.setattr(connect.shutil, "which", lambda p: p if p in ("claude", "codex") else None)

    def run(args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1 if "remove" in args else 0, "", "")

    monkeypatch.setattr(connect.subprocess, "run", run)
    return calls


def test_connect(machine, tmp_path):
    assert connect.available()["found"] == ["claude", "codex"]
    connect.connect(["claude", "codex"])
    assert machine[1] == ["claude", "mcp", "add", "--scope", "user", "bibctl", "--", "/opt/bibctl", "mcp"]
    assert machine[2] == ["codex", "mcp", "add", "bibctl", "--", "/opt/bibctl", "mcp"]
    for folder in (".claude", ".agents"):
        text = (tmp_path / folder / "skills" / connect.SKILL / "SKILL.md").read_text("utf-8")
        assert text.startswith("---\nname: bibctl-summaries")


def test_connect_checks_first(machine, capsys):
    with pytest.raises(BibctlError, match="not installed here: grok"):
        connect.connect(["claude", "grok"])
    assert not machine
    assert main(["connect", "hal"]) == 1 and "unknown agent" in capsys.readouterr().err
