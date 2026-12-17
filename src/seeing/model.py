"""Shared Qwen loading and prompt formatting for training and evaluation."""

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def load(config):
    opts = {"revision": config["revision"], "local_files_only": True}
    processor = AutoProcessor.from_pretrained(config["model"], use_fast=False, **opts)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["model"], dtype=torch.bfloat16, device_map={"": 0}, **opts
    ).eval()
    return model, processor


def encode(processor, images, questions):
    texts = []
    for question in questions:
        content = [{"type": "image"}] if images is not None else []
        content.append({"type": "text", "text": question})
        texts.append(
            processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return processor(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")


@torch.no_grad()
def generate(model, processor, inputs, max_tokens, *, sample=False):
    # Keep the checkpoint's greedy repetition penalty for comparability with the pilot.
    # For on-policy rollouts sample from the unmodified softmax used by the loss.
    params = {"temperature": 1.0}
    if sample:
        params.update(top_k=0, top_p=1.0, repetition_penalty=1.0)
    tokens = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=sample, **params)
    answers = tokens[:, inputs.input_ids.shape[1] :]
    return answers, processor.batch_decode(answers, skip_special_tokens=True)
