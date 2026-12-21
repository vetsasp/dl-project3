"""Source-request wordings: symmetric frames where only the source noun differs.

Training sets are nested by design. ``original`` is Select's three pairs; ``frames``
keeps one noun pair and varies twelve frames; ``full`` crosses the twelve frames with
four noun pairs. Development and held-out wordings share no frame or noun with
training, and training avoids every phrase used by a held-out request.
"""

from seeing.data import QUESTION
from seeing.interventions.probes import READ_BACK
from seeing.source.requests import IMAGE, TEXT

FRAMES = (
    "According to the {src}, how many shapes are there?",
    "Based only on the {src}, how many shapes are there?",
    "Going by the {src}, what is the number of shapes?",
    "How many shapes does the {src} indicate?",
    "Referring to the {src}, how many shapes are there?",
    "What shape count does the {src} give?",
    "Check the {src}: how many shapes are there?",
    "Take the count from the {src}. How many shapes are there?",
    "Relying on the {src}, give the number of shapes.",
    "In the {src}, what is the number of shapes?",
    "Answer from the {src}: how many shapes are there?",
    "Considering just the {src}, how many shapes are there?",
)
NOUNS = (
    ("picture", "caption"),
    ("image", "text"),
    ("drawing", "written line"),
    ("figure", "caption text"),
)
DEV_FRAMES = (
    "Judging by the {src}, how many shapes are present?",
    "From the {src} alone, what count of shapes is correct?",
)
DEV_NOUNS = (("photo", "accompanying sentence"), ("visual", "written statement"))
# Held-out requests used at test time (source/panel.py) and the evaluation questions.
BLOCKED = ("see", "description", "mentioned", "not the", "use the", "judging", "alone")


def pairs(frames, nouns):
    """(image request, caption request) with identical wording apart from the noun."""
    return tuple(
        (frame.format(src=image), frame.format(src=text))
        for image, text in nouns
        for frame in frames
    )


def training(name):
    if name == "original":
        return tuple(zip(IMAGE, TEXT, strict=True))
    if name == "frames":
        return pairs(FRAMES, NOUNS[:1])
    if name == "full":
        return pairs(FRAMES, NOUNS)
    raise ValueError(name)


def development():
    return pairs(DEV_FRAMES, DEV_NOUNS)


def leaks(name):
    """Training wordings that overlap a held-out phrase, a dev frame or noun, or an eval question."""
    held = {QUESTION, READ_BACK}
    dev_words = {w for pair in DEV_NOUNS for w in pair}
    found = []
    for image, text in training(name):
        for q in (image, text):
            low = q.lower()
            if q in held or any(b in low for b in BLOCKED) or any(w in low for w in dev_words):
                found.append(q)
    return found
