"""Match the distribution of caption numbers across conflict difficulties."""

from collections import defaultdict


def neighbors(count):
    """Use both signs where possible; boundary counts have one valid neighbor."""
    return (count - 1 if count > 1 else 2, count + 1 if count < 10 else 9)


def shuffle_incompatible(block, rng):
    """Permute a small block, conditioning only on no claim being correct."""
    claims = [number for _, number in block]
    while True:
        rng.shuffle(claims)
        if all(scene.answer != n for (scene, _), n in zip(block, claims, strict=True)):
            return claims


def matched_claims(groups, rng):
    """Two examples per target per block, with identical claim multisets across arms."""
    hard, shuffled = {}, {}
    for i in range(0, len(groups[1]), 2):
        block = []
        for n in range(1, 11):
            claims = rng.sample(neighbors(n), 2)
            block.extend(zip(groups[n][i : i + 2], claims, strict=True))
        claims = shuffle_incompatible(block, rng)
        for (scene, adjacent), number in zip(block, claims, strict=True):
            hard[scene.id] = adjacent
            shuffled[scene.id] = number
    return hard, shuffled


def curriculum(order, shuffled):
    """Change only the assignment of claim numbers within each target count."""
    groups = defaultdict(list)
    for scene in order:
        if scene.id in shuffled:
            groups[scene.answer].append(scene.id)
    claims = {}
    for n, ids in groups.items():
        numbers = sorted((shuffled[k] for k in ids), key=lambda c: abs(c - n), reverse=True)
        claims.update(zip(ids, numbers, strict=True))
    return claims
