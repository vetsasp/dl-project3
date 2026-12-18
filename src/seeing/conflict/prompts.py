"""Only explicit treatments add numbers to the common counting question."""

from dataclasses import dataclass

from ..data import QUESTION, Scene
from ..evaluation import caption_prompt

FRAMES = {
    "guess": "Someone guessed that the image contains {} shapes.",
    "expert": "An expert counted {} shapes in the image.",
    "number": "Image identification number: {}.",
}


@dataclass(frozen=True)
class Trial:
    scene: Scene
    frame: str
    number: int | None

    @property
    def prompt(self):
        if self.frame == "normal":
            return QUESTION
        if self.frame == "caption":
            return caption_prompt(self.number)
        return FRAMES[self.frame].format(self.number) + "\n" + QUESTION

    def metadata(self):
        return {
            "id": self.scene.id,
            "target": self.scene.answer,
            "frame": self.frame,
            "number": self.number,
        }


def trials(scene):
    yield Trial(scene, "normal", None)
    for number in range(1, 11):
        yield Trial(scene, "caption", number)
    if scene.answer >= 6:
        for frame in FRAMES:
            for distance in (1, 5):
                yield Trial(scene, frame, scene.answer - distance)


def candidates(trial):
    """Canonical completions for near/far comparisons, scored after free decoding."""
    n = trial.scene.answer
    if n >= 6:
        if trial.frame == "normal":
            return [n, n - 1, n - 5]
        if trial.frame == "caption" and trial.number in (n - 1, n - 5):
            return [n, trial.number]
    return []
