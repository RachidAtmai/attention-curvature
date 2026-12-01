"""Efron statistical curvature for one-parameter families on a finite outcome set.

A one-parameter family is given as a function ``log_prob_fn`` that maps a scalar
parameter ``theta`` (0-dim tensor) to the vector of log-probabilities over K
outcomes. Derivatives in theta are taken with ``torch.func.jacfwd``, so any
family written in differentiable PyTorch works.

With score l1 = d/dtheta log p and l2 = d^2/dtheta^2 log p, Efron (1975) defines

    nu20 = E[l1^2]            (Fisher information)
    nu11 = E[l1 * l2]
    nu02 = Var(l2)
    gamma^2 = (nu20 * nu02 - nu11^2) / nu20^3

The numerator is a Gram determinant, which suffers from cancellation when
computed as written. We compute it as nu20 * ||r||^2, where r is the residual of
l2 (centred) after projecting out l1, so that

    gamma = ||r|| / nu20,   ||r||^2 = E_p[r^2].

All computations run in float64. Apple's MPS backend has no float64, so run
curvature code on the CPU.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch.func import jacfwd, vmap

LogProbFn = Callable[[torch.Tensor], torch.Tensor]

__all__ = ["LogProbFn", "score_derivatives", "fisher_information", "efron_gamma"]


def score_derivatives(log_prob_fn: LogProbFn, theta: torch.Tensor):
    """Return (p, u, v) at a single theta.

    p: probabilities, shape [K]
    u: centred first derivative of log p (the score), shape [K]
    v: centred second derivative of log p, shape [K]
    """
    log_p = log_prob_fn(theta)
    d1 = jacfwd(log_prob_fn)(theta)
    d2 = jacfwd(jacfwd(log_prob_fn))(theta)
    p = log_p.exp()
    u = d1 - (p * d1).sum()  # E_p[d1] = 0 analytically; re-centre against round-off
    v = d2 - (p * d2).sum()
    return p, u, v


def _as_theta(theta) -> torch.Tensor:
    return torch.as_tensor(theta, dtype=torch.float64)


def _map_over_theta(fn, theta: torch.Tensor) -> torch.Tensor:
    if theta.ndim == 0:
        return fn(theta)
    return vmap(fn)(theta.reshape(-1)).reshape(theta.shape)


def fisher_information(log_prob_fn: LogProbFn, theta) -> torch.Tensor:
    """Fisher information i(theta) = E[(d/dtheta log p)^2]. Accepts scalar or tensor theta."""

    def single(t):
        p, u, _ = score_derivatives(log_prob_fn, t)
        return (p * u * u).sum()

    return _map_over_theta(single, _as_theta(theta))


def efron_gamma(log_prob_fn: LogProbFn, theta) -> torch.Tensor:
    """Efron statistical curvature gamma(theta). Accepts scalar or tensor theta.

    gamma = 0 exactly when the family is (a reparametrisation of) a
    one-parameter exponential family.
    """

    def single(t):
        p, u, v = score_derivatives(log_prob_fn, t)
        nu20 = (p * u * u).sum()
        nu11 = (p * u * v).sum()
        r = v - (nu11 / nu20) * u
        return torch.sqrt((p * r * r).sum()) / nu20

    return _map_over_theta(single, _as_theta(theta))
