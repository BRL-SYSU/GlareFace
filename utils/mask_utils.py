import math

import torch

DEFAULT_MASK_STEPS = (0, 4, 4, 4, 2, 2, 2, 0, 0, 0)


def normalize_mask_steps(steps, num_scales):
    if isinstance(steps, int):
        steps = (steps,)
    if len(steps) not in (1, num_scales) or any(not isinstance(n, int) or n < 0 for n in steps):
        raise ValueError(f'--mask_steps expects one non-negative integer or {num_scales} values, one per scale')
    if len(steps) == 1:
        # The scalar option keeps the original VAR-only first scale.
        return (0,) + (steps[0],) * (num_scales - 1)
    return tuple(steps)


class Scheduler:
    def __init__(self, mode="arccos"):
        self.mode = mode

    def _get_vals_to_mask(self, r):
        if self.mode == "root":
            val_to_mask = 1 - (r**0.5)
        elif self.mode == "linear":
            val_to_mask = 1 - r
        elif self.mode == "square":
            val_to_mask = 1 - (r**2)
        elif self.mode == "cosine":
            val_to_mask = torch.cos(r * math.pi * 0.5)
        elif self.mode == "arccos":
            val_to_mask = torch.arccos(r) / (math.pi * 0.5)
        else:
            raise ValueError("Invalid mode")
        return val_to_mask

    def token_counts(self, patch_size, steps):
        if steps == 0:
            return []
        # Sample steps + 1 points and skip the zero starting point, as in setting5.
        r = torch.linspace(1, 0, steps + 1)
        val_to_mask = self._get_vals_to_mask(r)[1:]
        num_tokens = patch_size**2
        counts = (val_to_mask / val_to_mask.sum() * num_tokens).round().int().clamp_min(1)
        cumulative = counts.cumsum(0).clamp_max(num_tokens)
        cumulative[-1] = num_tokens
        return cumulative.diff(prepend=torch.zeros(1, dtype=cumulative.dtype)).tolist()

    def add_mask_for_training(self, code):
        r = torch.rand(code.size(0), device=code.device)
        val_to_mask = self._get_vals_to_mask(r)
        return torch.rand(size=code.size(), device=code.device) < val_to_mask.view(code.size(0), 1)
