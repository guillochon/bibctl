"""Connecting bibctl to coding agents: their MCP settings and the skill for summaries.

Each agent's own command changes its settings, so this file knows no config formats.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import BibctlError

SKILL = "bibctl-summaries"


@dataclass(frozen=True)
class Agent:
    label: str
    program: str
    add: tuple[str, ...]  # what comes before 'bibctl mcp'
    skills: str = ".agents/skills"  # the folder most agents share, within the home folder
    remove: tuple[str, ...] = ()  # needed first by agents that refuse to replace a server


AGENTS = {
    "claude": Agent("Claude Code", "claude", ("mcp", "add", "--scope", "user", "bibctl", "--"),
                    ".claude/skills", ("mcp", "remove", "--scope", "user", "bibctl")),
    "codex": Agent("Codex", "codex", ("mcp", "add", "bibctl", "--")),
    "gemini": Agent("Gemini CLI", "gemini", ("mcp", "add", "--scope", "user", "bibctl")),
    "antigravity": Agent("Antigravity", "agy", ("mcp", "add", "bibctl", "--")),
    "grok": Agent("Grok", "grok", ("mcp", "add", "bibctl", "--")),
    "opencode": Agent("OpenCode", "opencode", ("mcp", "add", "bibctl", "--")),
}  # fmt: skip


def command() -> str:
    """The full path of the bibctl that is running, since agents may not see the same PATH."""
    name = "bibctl.exe" if sys.platform == "win32" else "bibctl"
    for path in (Path(sys.argv[0]).with_name(name), Path(sys.executable).with_name(name)):
        if path.is_file():
            return str(path.absolute())
    if found := shutil.which("bibctl"):
        return found
    raise BibctlError("can't find the bibctl program; is it installed?")


def skill_text() -> str:
    from importlib.resources import files  # slow to load

    packaged = files("bibctl") / "skills" / SKILL / "SKILL.md"
    if packaged.is_file():
        return packaged.read_text(encoding="utf-8")
    return (Path(__file__).parents[2] / "skills" / SKILL / "SKILL.md").read_text(encoding="utf-8")


def install_skill(folder: Path) -> str:
    path = folder.absolute() / SKILL / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(skill_text(), encoding="utf-8", newline="\n")
    return str(path)


def available() -> dict:
    """The agents on this computer, and what to give any other one."""
    return {
        "found": [name for name, a in AGENTS.items() if shutil.which(a.program)],
        "supported": list(AGENTS),
        "next": "bibctl connect NAME...",
        "other_agents": {"mcp_server_command": [command(), "mcp"], "transport": "stdio",
                         "skill": "bibctl connect --skill FOLDER"},
    }  # fmt: skip


def connect(names: list[str], skill: bool = True) -> dict:
    """Add the MCP server, for all projects, and the skill to each agent."""
    programs = {n: shutil.which(AGENTS[n].program) for n in names}
    if absent := [n for n, p in programs.items() if not p]:
        raise BibctlError(f"not installed here: {', '.join(absent)}")
    done = {}
    for name in names:
        agent = AGENTS[name]

        def call(*args: str, program: str = programs[name]) -> subprocess.CompletedProcess:
            # From the home folder, so that nothing lands in a project's own settings.
            return subprocess.run([program, *args], cwd=Path.home(), capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", stdin=subprocess.DEVNULL, timeout=120)  # fmt: skip

        if agent.remove:
            call(*agent.remove)  # fails harmlessly when there is nothing to remove
        r = call(*agent.add, command(), "mcp")
        if r.returncode:
            raise BibctlError(f"{agent.label} refused: {(r.stderr or r.stdout).strip()[-400:]}")
        done[name] = {"mcp_server": "added"}
        if skill:
            done[name]["skill"] = install_skill(Path.home() / agent.skills)
    return {"connected": done, "next": "start a new session in the agent"}
