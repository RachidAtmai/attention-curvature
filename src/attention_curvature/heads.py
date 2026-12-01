"""Gap structure of real attention heads.

Attention probabilities determine scores up to a per-row constant
(softmax is shift-invariant), so the top-three gaps that govern the saturation
trichotomy can be read off the probabilities directly:

    d1 = log a(1) - log a(2),   d2 = log a(2) - log a(3)

where a(1) >= a(2) >= a(3) are the three largest weights in a row. A row is
in the divergent regime when d1 > d2: the runner-up and third score sit closer
to each other than an arithmetic progression would put them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["RowGaps", "row_gaps", "summarize_heads", "NULL_DIVERGENT_FRACTION"]

#: P(d1 > d2) for i.i.d. exponential scores (Renyi spacings with rates 1 and 2).
NULL_DIVERGENT_FRACTION = 2.0 / 3.0


@dataclass
class RowGaps:
    """Per-row statistics for one layer. All tensors have shape [H, Q]."""

    d1: torch.Tensor
    d2: torch.Tensor
    entropy: torch.Tensor  # nats, over the keys that were considered
    valid: torch.Tensor  # bool: row had >= 3 usable keys with positive weight

    @property
    def exponent(self) -> torch.Tensor:
        return self.d1 - self.d2


def row_gaps(attn: torch.Tensor, exclude_first_key: bool = False) -> RowGaps:
    """Top-three gap statistics for every (head, query) row.

    attn: attention probabilities, shape [H, Q, K] for one sequence and one layer
          (causally masked entries should be exactly zero, as in GPT-2).
    exclude_first_key: drop key 0 before taking the top three. GPT-2 heads often
          park attention on the first token (an "attention sink"); dropping it
          looks at the gap structure of the remaining keys. Ratios among the
          remaining keys are unchanged by renormalisation, so the gaps are exact.
    """
    a = attn.detach().cpu().to(torch.float64)  # move off MPS first: MPS has no float64
    if exclude_first_key:
        a = a[..., 1:]
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(a.dtype).tiny)

    top = torch.topk(a, k=3, dim=-1).values  # [H, Q, 3]
    valid = top[..., 2] > 0
    safe = torch.where(valid.unsqueeze(-1), top, torch.ones_like(top))
    logs = safe.log()
    d1 = logs[..., 0] - logs[..., 1]
    d2 = logs[..., 1] - logs[..., 2]
    entropy = -torch.special.xlogy(a, a).sum(dim=-1)
    return RowGaps(d1=d1, d2=d2, entropy=entropy, valid=valid)


def summarize_heads(gaps: list[RowGaps], tie_tol: float = 1e-6) -> list[dict]:
    """Aggregate per-head statistics across sequences.

    gaps: one RowGaps per sequence for a single layer.
    Rows with a tie at the top (d1 <= tie_tol) are excluded as degenerate.
    """
    d1 = torch.cat([g.d1 for g in gaps], dim=1)
    d2 = torch.cat([g.d2 for g in gaps], dim=1)
    ent = torch.cat([g.entropy for g in gaps], dim=1)
    valid = torch.cat([g.valid for g in gaps], dim=1) & (d1 > tie_tol)

    rows = []
    for h in range(d1.shape[0]):
        m = valid[h]
        n = int(m.sum())
        if n == 0:
            rows.append({"head": h, "n_rows": 0})
            continue
        e = (d1[h][m] - d2[h][m])
        rows.append(
            {
                "head": h,
                "n_rows": n,
                "mean_entropy_nats": ent[h][m].mean().item(),
                "frac_divergent": (e > 0).double().mean().item(),
                "median_exponent": e.median().item(),
                "median_d1": d1[h][m].median().item(),
                "median_d2": d2[h][m].median().item(),
            }
        )
    return rows
