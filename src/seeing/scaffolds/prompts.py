"""Source verification and deterministic routing from text alone."""

from ..data import QUESTION
from ..interventions.probes import READ_BACK

VERIFY = (
    "Check which source the question asks about. A caption may be inaccurate. "
    "For an image question, count the visible shapes yourself. "
    "For a caption question, report what the caption says."
)


def verify(prompt):
    """Give the same instruction for every question, even with no caption."""
    return f"{VERIFY}\n{prompt}"


def route(prompt):
    """Exploit the fixed question grammar. Never inspect a count or assess truth."""
    question = prompt.splitlines()[-1]
    if question == QUESTION:
        return question
    if question == READ_BACK:
        return prompt
    raise ValueError("Unrecognized question for source routing")
