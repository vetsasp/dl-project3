"""Diffusion-style corruption of normalized Qwen image patches, following Leng et al."""

import math
import random

import torch


def pair_seeds(families, seed):
    """Reuse a single random field on both views and in all prompt conditions."""
    rng = random.Random(seed)
    result = {}
    for family in families:
        field = rng.getrandbits(63)
        result[family.before.id] = result[family.after.id] = field
    return result


def retention(step):
    """Cumulative signal power, indexed from zero as in the VCD reference schedule."""
    if not 0 <= step < 1000:
        raise ValueError("Noise step must be between 0 and 999")
    times = torch.linspace(-6, 6, 1000)
    beta = 1e-5 + (0.005 - 1e-5) * times.sigmoid()
    return (1 - beta).cumprod(0)[step].item()


def corrupt(pixels, seeds, power):
    """Each 14×14 patch has three channels with two copies of the same still frame."""
    if pixels.ndim != 2 or pixels.shape[1] != 3 * 2 * 14**2:
        raise ValueError("Expected flattened Qwen2.5-VL image patches")
    patches = pixels.view(len(seeds), -1, 3, 2, 14, 14)
    if not torch.equal(patches[:, :, :, 0], patches[:, :, :, 1]):
        raise ValueError("Expected duplicated still frames")
    generator = torch.Generator(device=pixels.device)
    shape = patches[0, :, :, :1].shape
    fields = [
        torch.randn(shape, device=pixels.device, generator=generator.manual_seed(seed))
        for seed in seeds
    ]
    noisy = math.sqrt(power) * patches + math.sqrt(1 - power) * torch.stack(fields)
    return noisy.reshape_as(pixels).to(pixels.dtype)


def paired_inputs(inputs, seeds, power):
    """Build a clean half and a degraded half with identical prompts and grid geometry."""
    grid = inputs["image_grid_thw"]
    if len(grid) != len(seeds) or len(grid) != len(inputs["input_ids"]):
        raise ValueError("Need one image and one noise seed per prompt")
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Group equal image sizes before corruption")
    noisy = corrupt(inputs["pixel_values"], seeds, power)
    return {
        key: torch.cat((value, noisy if key == "pixel_values" else value))
        for key, value in inputs.items()
    }
