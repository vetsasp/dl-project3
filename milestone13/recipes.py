"""Training recipes: Select's recipe with only the wording set or objective changed."""

from seeing.interventions.recipes import recipes
from seeing.source.recipes import recipe as source_recipe

from .settings import study as load_study


def recipe(method, seed, smoke=False):
    study = load_study()
    if method not in study["arms"] or seed not in study["seeds"]:
        raise ValueError("Unplanned arm or seed")
    arm = study["arms"][method]
    base = source_recipe("select", seed, smoke)
    if arm["objective"] == "grpo":
        grpo = recipes(seed)["grpo_hard"]
        base = {**base, **{k: grpo[k] for k in ("objective", "group_size", "lr", "shared_prompt")}}
    return {
        **base,
        "method": method,
        "exchange": "select",
        "wordings": arm["wordings"],
        "per_direction_template": arm.get("per_direction_template", base["per_direction_template"]),
    }
