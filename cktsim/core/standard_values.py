"""The standard values that parts are sold in."""

from __future__ import annotations

import math

EXACT, ONE_PERCENT, TWO_PERCENT, FIVE_PERCENT = "exact", "1%", "2%", "5%"
STANDARD = {  # the values in each decade, from 1 to 10
    ONE_PERCENT: [round(10 ** (n / 96), 2) for n in range(96)],  # E96
    TWO_PERCENT: [round(10 ** (n / 48), 2) for n in range(48)],  # E48
    FIVE_PERCENT: [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,  # E24
                   3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1],
}


def nearest(value: float, values: str) -> float:
    """The standard value that is off by the smallest factor."""
    if values == EXACT:
        return value
    decade = 10.0 ** math.floor(math.log10(value))
    choices = [v * decade for v in (*STANDARD[values], 10.0)]
    return min(choices, key=lambda v: abs(math.log(v / value)))
