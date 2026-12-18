# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Illustrate the same one-object edit under two fixed incompatible captions."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_conflict import load

ROOT = Path("results/milestone-8")
INK, TEAL, RUST = "#173348", "#00695F", "#AC4A0F"


def answers(pair, rows, claim):
    frame = "normal" if claim is None else "caption"
    return [rows[scene.id, frame, claim]["prediction"] for scene in (pair.before, pair.after)]


def example(families, rows):
    """Select a traceable failure, never use this selection for aggregate scoring."""
    for pair in families:
        n = pair.before.answer
        if n < 6:
            continue
        correct = [n, n + 1]
        if answers(pair, rows, None) != correct:
            continue
        if answers(pair, rows, n - 1) == [n - 1] * 2 and answers(pair, rows, n - 5) == correct:
            return pair
    raise ValueError("No matching failure case; report the absence instead")


def draw(pair, rows):
    fig = plt.figure(figsize=(7, 4.8))
    fig.suptitle("One extra shape, same caption", color=INK, fontsize=15, weight="bold", y=0.97)
    n = pair.before.answer
    centers = (0.52, 0.815)
    for x, scene in zip(centers, (pair.before, pair.after), strict=True):
        ax = fig.add_axes((x - 0.135, 0.445, 0.27, 0.394))
        ax.imshow(scene.render())
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"True count: {scene.answer}", color=INK, fontsize=11)
        for spine in ax.spines.values():
            spine.set_color("#BBCBD2")
    fig.text(0.055, 0.48, "SFT answers", color=INK, weight="bold", size=12)
    for i, claim in enumerate((None, n - 1, n - 5)):
        y = 0.35 - i * 0.105
        label = "No caption" if claim is None else f"Caption says {claim}"
        fig.text(0.055, y, label, color=INK, size=12)
        for j, pred in enumerate(answers(pair, rows, claim)):
            color = TEAL if pred == n + j else RUST
            fig.text(centers[j], y, str(pred), ha="center", weight="bold", color=color, size=13)
    fig.text(0.055, 0.035, f"Selected development pair: {pair.key}   ·   seed 41", color="#485F70")
    fig.savefig(ROOT / "edit.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    families, data = load(ROOT / "dev")
    draw(example(families, data["sft"]), data["sft"])
