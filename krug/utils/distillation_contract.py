from __future__ import annotations
import math


def what_loss_weight(step: int, *, zero_until_step: int, warmup_end_step: int, maximum: float) -> float:
    step = int(step)
    zero_until_step = int(zero_until_step)
    warmup_end_step = int(warmup_end_step)
    maximum = float(maximum)
    if zero_until_step < 0 or warmup_end_step <= zero_until_step:
        raise ValueError('What warm-up requires 0 <= zero_until_step < warmup_end_step')
    if not math.isfinite(maximum) or maximum < 0:
        raise ValueError('lambda_what_max must be finite and non-negative')
    if step <= zero_until_step:
        return 0.0
    if step >= warmup_end_step:
        return maximum
    progress = (step - zero_until_step) / float(warmup_end_step - zero_until_step)
    return maximum * progress
