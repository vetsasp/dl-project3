"""Ensure archived runs refer to the committed code that produced their inputs."""

import re
import subprocess
from functools import cache

SHARED = ("intervention_app.py", "configs/interventions.toml")
TRAIN = ("recipes", "checks", "claims", "mixtures", "losses", "fit")
EVAL = ("recipes", "schedule", "probes", "panel", "evaluate")


@cache
def check_revision(commit, *, training):
    assert re.fullmatch("[0-9a-f]{40}", commit)
    paths = list(SHARED)
    if not training:
        paths.extend(("assessment_app.py", "src/seeing/conflict/inference.py"))
    modules = TRAIN if training else EVAL
    paths.extend(f"src/seeing/interventions/{name}.py" for name in modules)
    subprocess.run(["git", "diff", "--exit-code", commit, "--", *paths], check=True)
