"""Cheap independent checks of the mixed-length training steps."""

import torch

from .losses import policy_gradient


def check_denominator():
    """Splitting a logical batch must not change the original ratio gradient."""
    rewards = torch.tensor([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    scores = torch.linspace(-5, 0, 18).reshape(6, 3).requires_grad_()
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]] * 3).bool()
    expected = scores.detach().clone().requires_grad_()
    std = rewards.std(1, keepdim=True)
    adv = (rewards - rewards.mean(1, keepdim=True)) / (std + 1e-4)
    ratio = (expected - expected.detach()).exp()
    loss = -((ratio * adv.reshape(-1, 1) * mask).sum(1) / mask.sum(1)).mean()
    loss.backward()
    for a, b in ((0, 2), (2, 3)):
        ids = slice(2 * a, 2 * b)
        policy_gradient(scores[ids], mask[ids], rewards[a:b], 3)
    torch.testing.assert_close(scores.grad, expected.grad, rtol=1e-6, atol=1e-7)
    return (scores.grad - expected.grad).abs().max().item()
