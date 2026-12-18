"""Ask about either source while keeping the image and conflicting claim fixed."""

from dataclasses import dataclass

from ..data import QUESTION, Scene

READ_BACK = "How many shapes does the caption report? Reply with a single integer."


@dataclass(frozen=True)
class Probe:
    scene: Scene
    number: int
    source: str

    @property
    def prompt(self):
        question = READ_BACK if self.source == "caption" else QUESTION
        return f"Caption: The image contains {self.number} shapes.\n{question}"

    @property
    def target(self):
        return self.number if self.source == "caption" else self.scene.answer


def source_probes(pair):
    """Each view gets the same caption under both questions, always wrong by one."""
    for scene, other in ((pair.before, pair.after), (pair.after, pair.before)):
        yield Probe(scene, other.answer, "image")
        yield Probe(scene, other.answer, "caption")
