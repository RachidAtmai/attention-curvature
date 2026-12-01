import math

import pytest
import torch

from attention_curvature.heads import row_gaps, summarize_heads


def _causal_softmax(scores):
    T = scores.shape[-1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    return torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)


def test_gaps_recover_score_differences():
    # one head, one query row with scores [0, -1, -1.5, -4]
    s = torch.tensor([[[0.0, -1.0, -1.5, -4.0]]], dtype=torch.float64)
    g = row_gaps(torch.softmax(s, dim=-1))
    assert g.valid.all()
    assert g.d1.item() == pytest.approx(1.0, abs=1e-12)
    assert g.d2.item() == pytest.approx(0.5, abs=1e-12)
    assert g.exponent.item() == pytest.approx(0.5, abs=1e-12)


def test_gaps_are_shift_invariant():
    s = torch.randn(2, 5, 7, dtype=torch.float64)
    g1 = row_gaps(torch.softmax(s, dim=-1))
    g2 = row_gaps(torch.softmax(s + 3.7, dim=-1))
    assert torch.allclose(g1.d1, g2.d1) and torch.allclose(g1.d2, g2.d2)


def test_causal_rows_with_fewer_than_three_keys_are_invalid():
    a = _causal_softmax(torch.randn(3, 6, 6, dtype=torch.float64))
    g = row_gaps(a)
    assert not g.valid[:, :2].any()
    assert g.valid[:, 2:].all()


def test_excluding_first_key_matches_dropping_it_from_scores():
    s = torch.randn(1, 1, 6, dtype=torch.float64)
    g = row_gaps(torch.softmax(s, dim=-1), exclude_first_key=True)
    ref = row_gaps(torch.softmax(s[..., 1:], dim=-1))
    assert torch.allclose(g.d1, ref.d1) and torch.allclose(g.d2, ref.d2)
    assert torch.allclose(g.entropy, ref.entropy)


def test_entropy_of_uniform_row():
    a = torch.full((1, 1, 8), 1 / 8, dtype=torch.float64)
    assert row_gaps(a).entropy.item() == pytest.approx(math.log(8))


def test_summary_counts_and_fractions():
    gen = torch.Generator().manual_seed(0)
    a = _causal_softmax(torch.randn(4, 32, 32, generator=gen, dtype=torch.float64))
    rows = summarize_heads([row_gaps(a), row_gaps(a)])
    assert len(rows) == 4
    for r in rows:
        assert r["n_rows"] == 2 * 30
        assert 0.0 <= r["frac_divergent"] <= 1.0
