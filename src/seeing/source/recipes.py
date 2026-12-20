"""Training configuration for the matched question exchange."""

from ..interventions.recipes import config, recipes


def recipe(method, seed, smoke=False):
    study = config("source")
    if method not in study["arms"] or seed not in study["seeds"]:
        raise ValueError("Unplanned arm or seed")
    base = recipes(seed)["sft_hard"]
    steps = study["smoke_batches"] if smoke else base["steps"]
    return {
        **base,
        "method": method,
        "steps": steps,
        "checkpoints": [steps],
        "smoke": smoke,
        "assignment_seed": study["assignment_seed"],
        "per_direction_template": study["per_direction_template"],
    }
