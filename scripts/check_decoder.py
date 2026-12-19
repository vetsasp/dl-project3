"""Optional CPU check on tiny randomly initialized Qwen2.5-VL weights."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seeing.scaffolds.contrast import contrastive
from seeing.scaffolds.distort import paired_inputs, retention


def tiny_model():
    config = Qwen2_5_VLConfig(
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
            "fullatt_block_indexes": [0],
        },
        text_config={
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 128,
            "vocab_size": 90,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [2, 3, 3],
                "rope_theta": 1000000,
            },
        },
        image_token_id=86,
        video_token_id=87,
        vision_start_token_id=88,
        vision_end_token_id=89,
    )
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    model.generation_config.repetition_penalty = 1.05
    return model


def reference(model, inputs, seq):
    full = {**inputs, "input_ids": seq, "attention_mask": torch.ones_like(seq)}
    return model(**full, use_cache=False).logits[:, -1]


def check_steps(model, clean, noisy, replies, gaps, alpha, beta):
    """Independently recompute both full prefixes at each step, without shared caches."""
    seq = clean["input_ids"]
    for t in range(len(replies[0])):
        x, y = (reference(model, view, seq) for view in (clean, noisy))
        if t == 0:
            expected = x.amax(dim=-1, keepdim=True) - x[:, 10:20]
            torch.testing.assert_close(expected, torch.tensor(gaps), rtol=1e-4, atol=1e-5)
        scores = (1 + alpha) * x - alpha * y
        probs = x.softmax(-1)
        scores[probs < probs.amax(1, keepdim=True) * beta] = -torch.inf
        for i, previous in enumerate(seq):
            for k in set(previous.tolist()):
                scores[i, k] *= 1.05 if scores[i, k] < 0 else 1 / 1.05
            if 2 not in previous:
                assert replies[i][t] == scores[i].argmax()
        seq = torch.cat((seq, torch.tensor(replies)[:, t : t + 1]), dim=1)


@torch.inference_mode()
def main():
    torch.manual_seed(317)
    torch.set_num_threads(1)
    model = tiny_model()
    ids = torch.tensor([[1, 88, 86, 86, 86, 86, 89, 20, 21, 22]] * 4)
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "image_grid_thw": torch.tensor([[1, 4, 4]] * 4),
        "pixel_values": torch.randn(64, 3, 1, 14, 14).repeat(1, 1, 2, 1, 1).view(64, -1),
    }
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, **kw: [int(c) + 10 for c in text]),
        batch_decode=lambda x, **kw: x.tolist(),
    )
    normal = model.generate(**inputs, max_new_tokens=5, do_sample=False)[:, ids.size(1) :]
    seeds, power = [27, 27, 47, 47], retention(500)
    views = paired_inputs(inputs, seeds, power)
    noisy = {k: x.chunk(2)[1] for k, x in views.items()}
    fields = (noisy["pixel_values"] - power**0.5 * inputs["pixel_values"]).chunk(4)
    torch.testing.assert_close(fields[0], fields[1])
    assert not torch.allclose(fields[0], fields[2])
    for alpha, beta in ((0, 0), (1, 0.1), (1, 0.0001), (5, 0.99)):
        replies, gaps = contrastive(model, processor, inputs, seeds, power, alpha, beta, 5)
        if alpha == 0:
            assert replies == normal.tolist()
        check_steps(model, inputs, noisy, replies, gaps, alpha, beta)
        print(f"Matched independent decoding for alpha={alpha}, beta={beta}")


if __name__ == "__main__":
    main()
