"""Validate the PyTorch implementation against the paper's closed-form results
and an independent mpmath reference."""

import math

import pytest
import torch

from attention_curvature import (
    DEGENERATE,
    DIVERGENT,
    FINITE,
    VANISHING,
    classify_regime,
    double_softmax_family,
    efron_gamma,
    fisher_information,
    gamma0_closed_form,
    saturation_exponent,
)

from reference_mpmath import gamma_and_fisher

DT = torch.float64


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(1234)


# --- Result 1: two-position straightness ------------------------------------


@pytest.mark.parametrize("trial", range(5))
def test_two_positions_have_zero_curvature(gen, trial):
    s = torch.randn(2, generator=gen, dtype=DT)
    beta = 0.2 + 3 * torch.rand(1, generator=gen, dtype=DT).item()
    V = torch.randn(4, 2, generator=gen, dtype=DT)
    f = double_softmax_family(s, beta=beta, values=V)
    theta = torch.linspace(-4, 4, 17, dtype=DT)
    assert efron_gamma(f, theta).abs().max() < 1e-9


def test_two_outcomes_have_zero_curvature(gen):
    # any one-parameter family on two outcomes is an exponential family
    V = torch.randn(2, 4, generator=gen, dtype=DT)
    f = double_softmax_family(torch.randn(4, generator=gen, dtype=DT), beta=2.0, values=V)
    assert efron_gamma(f, torch.linspace(-3, 3, 13, dtype=DT)).abs().max() < 1e-7


def test_three_positions_are_curved():
    f = double_softmax_family([0.0, -1.0, -1.7], beta=1.0)
    assert (efron_gamma(f, torch.linspace(0.1, 5, 20, dtype=DT)) > 1e-3).all()


# --- Result 2: skewness law at theta = 0 ------------------------------------


@pytest.mark.parametrize("trial", range(5))
def test_skewness_law_three_positions(gen, trial):
    s = torch.randn(3, generator=gen, dtype=DT)
    beta = 0.2 + 3 * torch.rand(1, generator=gen, dtype=DT).item()
    c = s - s.mean()
    m2, m3 = (c**2).mean(), (c**3).mean()
    skew2 = (m3**2 / m2**3).item()
    paper_form = (3 / beta) * math.sqrt(0.5 - skew2)  # gamma(0)^2 = (9/beta^2)(1/2 - skew^2)
    g0 = efron_gamma(double_softmax_family(s, beta=beta), 0.0).item()
    assert g0 == pytest.approx(paper_form, rel=1e-10)


def test_three_centred_reals_have_pinned_kurtosis(gen):
    for _ in range(10):
        c = torch.randn(3, generator=gen, dtype=DT)
        c = c - c.mean()
        assert ((c**4).mean() / (c**2).mean() ** 2).item() == pytest.approx(1.5, rel=1e-12)


@pytest.mark.parametrize("n", [3, 4, 6, 9])
def test_skewness_law_general_n(gen, n):
    s = torch.randn(n, generator=gen, dtype=DT)
    beta = 1.7
    g0 = efron_gamma(double_softmax_family(s, beta=beta), 0.0).item()
    assert g0 == pytest.approx(gamma0_closed_form(s, beta), rel=1e-10)


# --- Agreement with an independent high-precision reference ------------------


@pytest.mark.parametrize("trial", range(6))
def test_matches_mpmath_reference(gen, trial):
    n = 3 + trial % 3
    K = 3 + trial % 3
    s = torch.randn(n, generator=gen, dtype=DT)
    V = torch.randn(K, n, generator=gen, dtype=DT)
    beta = 0.5 + trial * 0.4
    f = double_softmax_family(s, beta=beta, values=V)
    for theta in (-2.0, 0.3, 1.5, 4.0):
        g_ref, i_ref = gamma_and_fisher(s.tolist(), beta, V.tolist(), theta)
        assert efron_gamma(f, theta).item() == pytest.approx(g_ref, rel=1e-8)
        assert fisher_information(f, theta).item() == pytest.approx(i_ref, rel=1e-10)


# --- Result 3: saturation trichotomy -----------------------------------------


def _slope(f, t1, t2):
    g = efron_gamma(f, torch.tensor([t1, t2], dtype=DT))
    return ((g[1].log() - g[0].log()) / (t2 - t1)).item()


@pytest.mark.parametrize(
    "scores, regime, window",
    [
        ([0.0, -1.0, -1.5], DIVERGENT, (14.0, 16.0)),   # runner-up pack clustered
        ([0.0, -1.0, -2.0], FINITE, (14.0, 16.0)),      # arithmetic progression
        ([0.0, -1.0, -3.0], VANISHING, (10.0, 12.0)),   # third score far behind
        ([0.0, -1.0, -1.5, -4.0, -5.0], DIVERGENT, (14.0, 16.0)),  # deeper scores irrelevant
        ([0.5, -0.8, -1.0, -3.0, -2.5], DIVERGENT, (30.0, 32.0)),  # small d2: slow approach
    ],
)
@pytest.mark.parametrize("random_values", [False, True])
def test_saturation_exponent(gen, scores, regime, window, random_values):
    n = len(scores)
    V = torch.randn(5, n, generator=gen, dtype=DT) if random_values else None
    f = double_softmax_family(scores, beta=1.5, values=V)
    assert classify_regime(scores) == regime
    assert _slope(f, *window) == pytest.approx(saturation_exponent(scores), abs=1e-2)


def test_finite_regime_converges():
    f = double_softmax_family([0.0, -1.0, -2.0], beta=1.0)
    g = efron_gamma(f, torch.tensor([12.0, 16.0, 20.0], dtype=DT))
    assert (g[2] - g[1]).abs() < (g[1] - g[0]).abs() < 1e-3


def test_top_tie_is_degenerate():
    assert classify_regime([1.0, 1.0, 0.0]) == DEGENERATE


# --- Result 4: 2/3 under i.i.d. exponential scores ---------------------------


def test_two_thirds_divergent_under_exponential_scores(gen):
    scores = torch.empty(400_000, 12, dtype=DT).exponential_(generator=gen)
    top = torch.topk(scores, 3, dim=-1).values
    d1, d2 = top[:, 0] - top[:, 1], top[:, 1] - top[:, 2]
    frac = (d1 > d2).double().mean().item()
    assert frac == pytest.approx(2 / 3, abs=4e-3)
