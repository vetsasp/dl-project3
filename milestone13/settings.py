"""Milestone-13 settings live beside the code, outside the frozen configs/ tree."""

import tomllib
from pathlib import Path

HERE = Path(__file__).parent
SEALED = HERE / "sealed_wordings.json"


def study():
    return tomllib.loads((HERE / "wording.toml").read_text())
