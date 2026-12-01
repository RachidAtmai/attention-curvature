"""Efron statistical curvature of attention, in PyTorch."""

from .curvature import efron_gamma, fisher_information, score_derivatives
from .models import double_softmax_family
from .theory import (
    DEGENERATE,
    DIVERGENT,
    FINITE,
    VANISHING,
    classify_regime,
    gamma0_closed_form,
    saturation_exponent,
    top3_gaps,
)

__version__ = "0.1.0"

__all__ = [
    "efron_gamma",
    "fisher_information",
    "score_derivatives",
    "double_softmax_family",
    "gamma0_closed_form",
    "top3_gaps",
    "saturation_exponent",
    "classify_regime",
    "DIVERGENT",
    "FINITE",
    "VANISHING",
    "DEGENERATE",
]
