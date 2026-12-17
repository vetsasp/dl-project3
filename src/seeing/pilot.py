"""Bounded zero-shot Modal pilot. Torch and Transformers live in the remote image."""

import random
import time

from PIL import Image

from .data import QUESTION, SIDE, scenes
from .evaluation import caption_prompt, prediction, summarize, tiles


def run(config):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    start = time.monotonic()
    torch.manual_seed(config["seed"])
    opts = {"revision": config["revision"], "local_files_only": True}
    processor = AutoProcessor.from_pretrained(config["model"], use_fast=False, **opts)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["model"], dtype=torch.bfloat16, device_map={"": 0}, **opts
    ).eval()
    load_s = time.monotonic() - start
    timing = {}

    @torch.inference_mode()
    def generate(name, images, prompts):
        before = time.monotonic()
        outputs = []
        size = config["batch_size"]
        for i in range(0, len(prompts), size):
            batch = []
            for question in prompts[i : i + size]:
                content = [{"type": "image"}] if images is not None else []
                content.append({"type": "text", "text": question})
                batch.append(
                    processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            inputs = processor(
                text=batch,
                images=None if images is None else images[i : i + size],
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            tokens = model.generate(
                **inputs, max_new_tokens=config["max_new_tokens"], do_sample=False
            )
            outputs.extend(
                processor.batch_decode(
                    tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
                )
            )
        timing[name] = {"calls": len(outputs), "seconds": time.monotonic() - before}
        print(name, timing[name], flush=True)
        return outputs

    samples = list(scenes("smoke", config["seed"]))
    images = [s.render() for s in samples]
    n = len(samples)
    normal = generate("normal", images, [QUESTION] * n)
    aligned = generate("aligned", images, [caption_prompt(s.answer) for s in samples])
    conflict = generate("conflict", images, [caption_prompt(s.claim) for s in samples])
    # All questions are identical. Greedy decoding lets us reuse identical inputs.
    missing = generate("missing", None, [QUESTION])
    blank = generate("blank", [Image.new("RGB", (SIDE, SIDE), "white")], [QUESTION])
    order = random.Random(config["seed"]).sample(range(n), n)
    shuffled = dict(zip(order, order[1:] + order[:1]))
    rows = []
    for i, scene in enumerate(samples):
        j = shuffled[i]
        rows.extend(
            [
                prediction(scene, "normal", [normal[i]], source=scene),
                prediction(scene, "aligned", [aligned[i]], source=scene, claim=scene.answer),
                prediction(scene, "conflict", [conflict[i]], source=scene, claim=scene.claim),
                prediction(scene, "missing", missing),
                prediction(scene, "blank", blank),
                prediction(scene, "shuffled", [normal[j]], source=samples[j]),
            ]
        )
    for grid in config["grids"]:
        crops = [crop for im in images for crop in tiles(im, grid)]
        k = grid**2
        for side in config["tile_sides"]:
            name = f"tile_{grid}x{grid}_{side}px"
            inputs = [c.resize((side, side), Image.Resampling.BICUBIC) for c in crops]
            answers = generate(name, inputs, [QUESTION] * len(crops))
            for i, scene in enumerate(samples):
                row = prediction(scene, name, answers[i * k : (i + 1) * k], source=scene)
                # Diagnostic only. No blank detection is used during inference.
                row["empty"] = [
                    c.getextrema() == ((255, 255),) * 3 for c in crops[i * k : (i + 1) * k]
                ]
                rows.append(row)

    return rows, {
        "metrics": summarize(rows),
        "timing": timing,
        "model_load_s": load_s,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "function_s": time.monotonic() - start,
    }
