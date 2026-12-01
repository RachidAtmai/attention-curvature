# attention-curvature

Efron statistical curvature of attention mechanisms, in PyTorch.

This is companion code for *The Statistical Curvature of Attention* (paper in draft). It computes Efron's curvature γ, which measures how far a statistical model bends away from an exponential family, for any one-parameter softmax family written in PyTorch. It checks the paper's closed-form results against autograd and an independent high-precision reference. It then measures the quantity the paper says matters, the gap structure of the top three attention scores, on every head of GPT-2.

![Efron curvature of the minimal attention head for three score configurations](assets/trichotomy.png)

## The result being tested

The minimal attention head attends over n positions with scores s, sharpened by a knob θ, and mixes value vectors into output logits:

```
a(θ) = softmax(θ s),   p_θ = softmax(β V a(θ))
```

As the head saturates (θ → ∞), the curvature behaves like `exp((d1 − d2) θ)`, where `d1 = s1 − s2` and `d2 = s2 − s3` are the gaps between the three largest scores. So γ **diverges** when the runner-up and third score are clustered (d1 > d2), stays **finite** when the top three form an arithmetic progression, and **vanishes** when the third score is far behind. Deeper scores and the value vectors don't enter the exponent.

This gives attention-entropy collapse a statistical reading, beyond the usual optimization one: a saturating head is a statistical singularity or not depending on its gap structure, **at the same entropy**. For i.i.d. exponential scores the divergent case has probability 2/3, which serves as a null reference.

## What's in the repo

| Piece | What it does |
| --- | --- |
| `efron_gamma(log_prob_fn, theta)` | Curvature for any finite softmax family. Derivatives via `torch.func.jacfwd`, vectorised over θ with `vmap`, float64. |
| `double_softmax_family(scores, beta, values)` | The minimal attention head above. `values` defaults to the identity. |
| `theory.py` | Closed forms: skewness law at θ = 0, saturation exponent, regime classification. |
| `heads.py` | Top-three gaps and entropy for every (head, query) row of a real attention tensor. |
| `scripts/gpt2_head_gaps.py` | Runs a pretrained causal LM (GPT-2 by default) and summarises each head. |
| `tests/` | 42 tests: the paper's results, plus agreement with an mpmath reference at 60 digits. |

## Validated results

| Result | Statement | Test |
| --- | --- | --- |
| Two-position straightness | γ ≡ 0 for n = 2, for every β and V | `test_two_positions_have_zero_curvature` |
| Skewness law | γ(0)² = (9/β²)(1/2 − skew²) for n = 3, V = I | `test_skewness_law_three_positions` |
| Skewness law, any n | γ(0)² = (n²/β²)(kurt − 1 − skew²) | `test_skewness_law_general_n` |
| Saturation trichotomy | slope of log γ → d1 − d2, with random V and n = 5 | `test_saturation_exponent` |
| 2/3 law | P(d1 > d2) = 2/3 for i.i.d. exponential scores | `test_two_thirds_divergent_under_exponential_scores` |
| Independent check | autograd γ and Fisher information match closed-form derivatives in mpmath | `test_matches_mpmath_reference` |

## Install

```bash
git clone https://github.com/<your-username>/attention-curvature.git
cd attention-curvature
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,gpt2]"
pytest
```

## Quick start

```python
import torch
from attention_curvature import double_softmax_family, efron_gamma, saturation_exponent

scores = [0.0, -1.0, -1.5]                     # runner-up pack clustered: d1 = 1, d2 = 0.5
f = double_softmax_family(scores, beta=1.5)
theta = torch.linspace(0, 12, 100, dtype=torch.float64)
gamma = efron_gamma(f, theta)                  # shape [100]
saturation_exponent(scores)                    # 0.5, so gamma grows like exp(0.5 θ)
```

`efron_gamma` works for any family written as `theta -> log_probs`, not only attention.

## Measuring real heads

```bash
# GPT-2 small on a text file of your choice
python scripts/gpt2_head_gaps.py --text-file data/sample.txt --out results/gpt2

# the same, ignoring the first token (GPT-2 heads often park attention there)
python scripts/gpt2_head_gaps.py --text-file data/sample.txt --exclude-first-token --out results/gpt2-nosink

# a Pythia training checkpoint
python scripts/gpt2_head_gaps.py --model EleutherAI/pythia-160m --revision step1000 --out results/pythia-step1000
```

Each run writes `head_summary.csv` (one row per head), `rows.npz` (every row's gaps and entropy), `heads.png` and `run.json`. `data/sample.txt` is a short sample for a first run. Use a longer plain-text corpus for real results. `--random-init` runs a tiny untrained model offline, as a smoke test.

### Results

_To be added: fraction of rows in the divergent regime per head, against entropy and the 2/3 null, for GPT-2 small with and without the first token._

## Numerical notes

- **Precision.** Everything runs in float64 on the CPU, because Apple's MPS backend has no float64. Model forward passes can still use MPS.
- **Stability.** The numerator of Efron's formula is a Gram determinant. It is computed as a projection residual to avoid cancellation.
- **Limits.** In the vanishing regime the residual shrinks like exp(−d2 θ) relative to the second derivative, so float64 stops resolving it once that falls below about 1e−13 (for scores (0, −1, −3), past θ ≈ 16). Use `tests/reference_mpmath.py` beyond that.
- **Real heads.** GPT-2 returns float32 attention probabilities, so gaps below about 1e−6 are below resolution. Rows with a tie at the top are excluded.

## Next steps

- **Training dynamics.** Track gap structure across Pythia checkpoints (`--revision`). Do heads move into the divergent regime as they sharpen during training?
- **Attention as an energy model.** The attention update is one step of a modern Hopfield network ([Ramsauer et al., 2020](https://arxiv.org/abs/2008.02217)). Compute γ along the retrieval distribution as the inverse temperature varies, and compare the trichotomy with that paper's retrieval regimes.
- **Sparse attention.** Entmax and sparsemax attention, where the paper finds a second knife edge at α = 3/2.

## Layout

```
src/attention_curvature/
    curvature.py    efron_gamma, fisher_information
    models.py       double_softmax_family
    theory.py       closed forms and regime classification
    heads.py        gap statistics for real attention tensors
scripts/
    gpt2_head_gaps.py
    plot_trichotomy.py
tests/
    test_curvature.py, test_heads.py, reference_mpmath.py
```

## Author

Rachid Atmai. MIT License.
