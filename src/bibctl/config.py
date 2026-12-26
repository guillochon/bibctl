"""Per-user settings, kept in ~/.bibctl (or $BIBCTL_HOME).

Everything lives in the home folder rather than %LOCALAPPDATA% because packaged Windows apps
get a private copy of AppData: an MCP server started by such an app would not see the same
index and undo history as the command line.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import BibctlError

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def home() -> Path:
    return Path(os.environ.get("BIBCTL_HOME") or Path.home() / ".bibctl")


@dataclass
class Config:
    bib: Path
    pdf_dir: Path
    model: str = DEFAULT_MODEL
    ocr: str = "auto"  # or 'off', or an engine from ocr.ENGINES

    @property
    def state_dir(self) -> Path:
        """Index, backups and history, separate for each library file."""
        ident = hashlib.sha256(os.path.normcase(str(self.bib)).encode()).hexdigest()[:8]
        return home() / f"{self.bib.stem}-{ident}"

    @property
    def trash_dir(self) -> Path:
        return self.pdf_dir / ".bibctl-trash"


def load(bib: str | None = None) -> Config:
    path = home() / "config.toml"
    data = {}
    if path.is_file():
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise BibctlError(f"{path} is not valid TOML: {e}") from e
    override = bib or os.environ.get("BIBCTL_BIB")
    if override and data.get("bib") and Path(override).absolute() != Path(data["bib"]):
        data.pop("pdf_dir", None)
    bib = override or data.get("bib")
    if not bib:
        raise BibctlError("No library configured. Run: bibctl init PATH/TO/library.bib")
    bib_path = Path(bib).expanduser().absolute()
    pdf_dir = Path(data["pdf_dir"]) if data.get("pdf_dir") else bib_path.parent / "BibDesk"
    return Config(bib_path, pdf_dir, data.get("model", DEFAULT_MODEL),
                  data.get("ocr", "auto"))  # fmt: skip


def use_model(cfg: Config, model: str) -> None:
    """Make this the library's embedding model from now on."""
    if load().bib != cfg.bib:
        raise BibctlError("the model can only be changed for the configured library, not with --bib")
    cfg.model = model
    save(cfg)


def save(cfg: Config) -> Path:
    path = home() / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    # JSON strings are valid TOML basic strings.
    lines = [
        f"bib = {json.dumps(str(cfg.bib))}",
        f"pdf_dir = {json.dumps(str(cfg.pdf_dir))}",
        f"model = {json.dumps(cfg.model)}",
        f"ocr = {json.dumps(cfg.ocr)}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
