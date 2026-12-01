"""Closed-form results from "The Statistical Curvature of Attention".

All statements concern the double-softmax family in ``models.py``.

1. Two-position straightness: for n = 2, gamma(theta) = 0 for every theta,
   beta and V (the logit path is a straight segment).

2. Skewness law at theta = 0 (V = I): with population moments m_k of the
   centred scores over the n positions,

       gamma(0)^2 = (n^2 / beta^2) * (kurt - 1 - skew^2),
       skew = m3 / m2^(3/2),  kurt = m4 / m2^2.

   For n = 3 the kurtosis of three centred reals is pinned at 3/2, which gives
   the paper's form gamma(0)^2 = (9 / beta^2) * (1/2 - skew^2).

3. Saturation trichotomy: with sorted scores s1 > s2 > s3 > ... and gaps
   d1 = s1 - s2, d2 = s2 - s3,

       gamma(theta) ~ C * exp((d1 - d2) * theta)   as theta -> infinity,

   so gamma diverges, stays finite, or vanishes according as d1 > d2,
   d1 = d2 (top three in arithmetic progression), or d1 < d2. In the paper's
   notation delta_i = s1 - s_i, the exponent is 2*delta_2 - delta_3. Only the
   top three scores enter the exponent.

4. For i.i.d. exponential scores (Gumbel-type tails), the top two spacings are
   independent with rates 1 and 2 (Renyi), so P(divergent) = 2/3.
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "gamma0_closed_form",
    "top3_gaps",
    "saturation_exponent",
    "classify_regime",
    "DIVERGENT",
    "FINITE",
    "VANISHING",
    "DEGENERATE",
]

DIVERGENT = "divergent"
FINITE = "finite"
VANISHING = "vanishing"
DEGENERATE = "degenerate"


def gamma0_closed_form(scores, beta: float) -> float:
    """gamma(0) for the double-softmax family with V = I (result 2)."""
    s = torch.as_tensor(scores, dtype=torch.float64)
    n = s.numel()
    c = s - s.mean()
    m2 = (c**2).mean()
    m3 = (c**3).mean()
    m4 = (c**4).mean()
    skew2 = (m3**2 / m2**3).item()
    kurt = (m4 / m2**2).item()
    return (n / abs(beta)) * math.sqrt(max(kurt - 1.0 - skew2, 0.0))


def top3_gaps(scores) -> tuple[float, float]:
    """(d1, d2) = (s1 - s2, s2 - s3) for the three largest scores."""
    s = torch.as_tensor(scores, dtype=torch.float64)
    if s.numel() < 3:
        raise ValueError("need at least three scores")
    top = torch.topk(s, 3).values
    return (top[0] - top[1]).item(), (top[1] - top[2]).item()


def saturation_exponent(scores) -> float:
    """Growth rate d1 - d2 of log gamma(theta) as theta -> infinity (result 3)."""
    d1, d2 = top3_gaps(scores)
    return d1 - d2


def classify_regime(scores, tol: float = 1e-9) -> str:
    """Classify the theta -> infinity behaviour of gamma from the top-three gaps.

    Returns DEGENERATE when the top two scores tie (the head never saturates
    onto a single position, so the trichotomy does not apply).
    """
    d1, d2 = top3_gaps(scores)
    if d1 <= tol:
        return DEGENERATE
    e = d1 - d2
    if e > tol:
        return DIVERGENT
    if e < -tol:
        return VANISHING
    return FINITE
