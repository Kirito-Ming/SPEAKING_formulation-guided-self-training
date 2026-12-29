from __future__ import annotations

import math
import random
from collections import Counter
from typing import Iterable, Sequence


def exact_mcnemar_p(rescue: int, harm: int) -> float:
    """Two-sided exact binomial McNemar P value for paired discordant transitions."""
    n = int(rescue) + int(harm)
    if n == 0:
        return 1.0
    k = min(int(rescue), int(harm))
    log_half = -n * math.log(2.0)
    log_nf = math.lgamma(n + 1)
    tail = sum(
        math.exp(log_nf - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    base_flags: Sequence[bool],
    adapted_flags: Sequence[bool],
    *,
    n_boot: int = 2000,
    seed: int = 20260719,
) -> list[float] | None:
    """95% percentile paired bootstrap CI (in percentage points) for adapted - base."""
    n = len(base_flags)
    if n == 0 or len(adapted_flags) != n:
        return None
    diffs = [int(bool(a)) - int(bool(b)) for b, a in zip(base_flags, adapted_flags)]
    rng = random.Random(seed)
    scale = 100.0 / n
    samples = []
    for _ in range(n_boot):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total * scale)
    samples.sort()
    lo_idx = max(0, int(0.025 * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return [round(samples[lo_idx], 2), round(samples[hi_idx], 2)]


def paired_metrics(rows: Iterable[dict], *, n_boot: int = 2000) -> dict:
    records = list(rows)
    n = len(records)
    base_flags = [bool(row["base_success"]) for row in records]
    adapted_flags = [bool(row["adapted_success"]) for row in records]
    base_parse_flags = [bool(row["base_parseable"]) for row in records]
    adapted_parse_flags = [bool(row["adapted_parseable"]) for row in records]

    base_success = sum(base_flags)
    adapted_success = sum(adapted_flags)
    base_parseable = sum(base_parse_flags)
    adapted_parseable = sum(adapted_parse_flags)

    rescue = sum((not b) and a for b, a in zip(base_flags, adapted_flags))
    harm = sum(b and (not a) for b, a in zip(base_flags, adapted_flags))
    if adapted_success - base_success != rescue - harm:
        raise ValueError("paired transition identity failed")

    parse_gain = sum((not b) and a for b, a in zip(base_parse_flags, adapted_parse_flags))
    parse_loss = sum(b and (not a) for b, a in zip(base_parse_flags, adapted_parse_flags))
    base_failures = n - base_success

    return {
        "evaluations": n,
        "base_success": base_success,
        "adapted_success": adapted_success,
        "base_parseable": base_parseable,
        "adapted_parseable": adapted_parseable,
        "rescue": rescue,
        "harm": harm,
        "net_gain": rescue - harm,
        "net_gain_pp": round(100.0 * (rescue - harm) / n, 2) if n else None,
        "accuracy_delta_ci95_pp": paired_bootstrap_ci(base_flags, adapted_flags, n_boot=n_boot),
        "accuracy_mcnemar_p": exact_mcnemar_p(rescue, harm) if n else None,
        "base_success_rate": base_success / n if n else None,
        "adapted_success_rate": adapted_success / n if n else None,
        "base_parseability": base_parseable / n if n else None,
        "adapted_parseability": adapted_parseable / n if n else None,
        "parseability_delta_pp": round(100.0 * (adapted_parseable - base_parseable) / n, 2) if n else None,
        "parseability_delta_ci95_pp": paired_bootstrap_ci(base_parse_flags, adapted_parse_flags, n_boot=n_boot),
        "parseability_mcnemar_p": exact_mcnemar_p(parse_gain, parse_loss) if n else None,
        "unconditional_rescue_rate": rescue / n if n else None,
        "unconditional_harm_rate": harm / n if n else None,
        "conditional_rescue": rescue / base_failures if base_failures else None,
        "conditional_harm": harm / base_success if base_success else None,
        "transition_counts": dict(Counter(row["transition"] for row in records)),
    }
