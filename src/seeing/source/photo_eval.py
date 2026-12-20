"""Run the original real-image questions and two requests under a fixed claim."""

from dataclasses import asdict
from itertools import batched

from ..evaluation import parse
from ..model import encode, generate
from .evaluate import study
from .public import CONDITIONS, sample


def public_study(cfg, path):
    items, pictures, previous = sample(cfg, path, pilot=cfg["split"] == "smoke")

    def respond(model, processor, verification):
        rows = []
        for condition in CONDITIONS:
            for indices in batched(range(len(items)), 8):
                group = [items[i] for i in indices]
                prompts = [x.prompt(condition, verification) for x in group]
                inputs = encode(processor, [pictures[i] for i in indices], prompts)
                _, raw = generate(model, processor, inputs, cfg["max_new_tokens"])
                for text, item in zip(raw, group, strict=True):
                    meta = item.metadata(condition)
                    rows.append({**meta, "raw": text, "prediction": parse(text)})
        return rows

    records, summary = study(cfg, public=respond)
    summary["items"] = [asdict(item) for item in items]
    summary["excluded_hashes"] = previous
    return records, summary
