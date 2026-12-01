"""One-parameter attention families.

The minimal attention head studied in "The Statistical Curvature of Attention":
a query attends over n positions with scores s, sharpened by a scalar knob theta,
and the attention weights mix value vectors into output logits:

    a(theta) = softmax(theta * s)          attention weights over n positions
    z(theta) = beta * V @ a(theta)          output logits over K outcomes
    p_theta  = softmax(z(theta))

With V = I (the default) the outputs are the positions themselves (K = n).
The sign of V is a free convention: pass ``-V`` for the energy form
z = -beta * V a.
"""

from __future__ import annotations

import torch

from .curvature import LogProbFn

__all__ = ["double_softmax_family"]


def double_softmax_family(scores, beta: float = 1.0, values=None) -> LogProbFn:
    """Return theta -> log p_theta for the double-softmax attention family.

    scores: shape [n]
    beta:   output inverse temperature
    values: shape [K, n]; default identity (K = n)
    """
    s = torch.as_tensor(scores, dtype=torch.float64)
    if s.ndim != 1 or s.numel() < 2:
        raise ValueError("scores must be a 1-D tensor with at least two entries")
    # softmax(theta * s) is invariant under shifting s; anchoring the top score at 0
    # keeps a . s small near saturation, which avoids cancellation in the derivatives.
    s = s - s.max()
    if values is None:
        V = torch.eye(s.numel(), dtype=torch.float64)
    else:
        V = torch.as_tensor(values, dtype=torch.float64)
        if V.ndim != 2 or V.shape[1] != s.numel():
            raise ValueError("values must have shape [K, n] with n = len(scores)")

    def log_prob(theta: torch.Tensor) -> torch.Tensor:
        a = torch.softmax(theta * s, dim=-1)
        z = beta * (V @ a)
        return torch.log_softmax(z, dim=-1)

    return log_prob
