#!/usr/bin/env python3
"""Measure the top-three gap structure of every attention head in GPT-2 (or any causal LM).

For each (layer, head, query) the script reads the three largest attention
weights, computes the gaps d1 = log a(1)/a(2) and d2 = log a(2)/a(3), and
classifies the row by the saturation trichotomy: divergent (d1 > d2),
finite (d1 = d2) or vanishing (d1 < d2). It also records attention entropy, so
heads can be compared at matched entropy, which is where the gap-structure
prediction differs from the entropy-collapse story.

Outputs (in --out):
    head_summary.csv   one row per (layer, head)
    rows.npz           per-row d1, d2, entropy, layer, head for further analysis
    heads.png          fraction divergent vs mean entropy, one dot per head
    run.json           settings and totals

Examples:
    python scripts/gpt2_head_gaps.py --text-file data/sample.txt
    python scripts/gpt2_head_gaps.py --text-file corpus.txt --exclude-first-token
    python scripts/gpt2_head_gaps.py --random-init     # offline smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from attention_curvature.heads import NULL_DIVERGENT_FRACTION, row_gaps, summarize_heads


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

    if args.random_init:
        cfg = GPT2Config(
            n_layer=2,
            n_head=4,
            n_embd=64,
            n_positions=max(args.window, 64),
            vocab_size=512,
            bos_token_id=0,
            eos_token_id=0,
            attn_implementation="eager",
        )
        return GPT2LMHeadModel(cfg), None
    # eager attention is required to get attention probabilities back
    kw = {"revision": args.revision} if args.revision else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="eager", **kw)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **kw)
    return model, tokenizer


def token_windows(ids: torch.Tensor, window: int, max_windows: int | None, min_len: int = 16):
    chunks = [ids[i : i + window] for i in range(0, len(ids), window)]
    chunks = [c for c in chunks if len(c) >= min_len]
    return chunks[:max_windows] if max_windows else chunks


def plot_heads(summary: list[dict], n_layers: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    # ordinal blue ramp (steps 250 -> 700): later layers darker
    ramp = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("layers", ramp, N=n_layers)
    norm = BoundaryNorm(np.arange(-0.5, n_layers + 0.5), cmap.N)

    pts = [r for r in summary if r.get("n_rows", 0) > 0]
    x = [r["mean_entropy_nats"] for r in pts]
    y = [r["frac_divergent"] for r in pts]
    c = [r["layer"] for r in pts]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.axhline(NULL_DIVERGENT_FRACTION, color=ink2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(
        0.01,
        NULL_DIVERGENT_FRACTION + 0.015,
        "null: i.i.d. exponential scores (2/3)",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        color=ink2,
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        zorder=2,
    )
    sc = ax.scatter(x, y, c=c, cmap=cmap, norm=norm, s=46, edgecolors="white", linewidths=0.8, zorder=3)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, ticks=range(n_layers))
    cb.set_label("layer", color=ink2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ink2, labelsize=8)

    ax.set_ylim(-0.02, 1.02)
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(6))
    ax.set_xlabel("mean attention entropy per head (nats)", color=ink2)
    ax.set_ylabel("fraction of rows in divergent regime", color=ink2)
    ax.tick_params(colors=ink2)
    ax.grid(True, color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.set_title(
        "Gap structure per attention head: divergent means d1 > d2",
        loc="left",
        color=ink,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="gpt2",
                    help="Hugging Face causal LM id, e.g. gpt2, gpt2-medium, EleutherAI/pythia-160m")
    ap.add_argument("--revision", default=None,
                    help="model revision, e.g. step1000 for a Pythia training checkpoint")
    ap.add_argument("--text-file", type=Path, default=Path("data/sample.txt"))
    ap.add_argument("--window", type=int, default=256, help="tokens per forward pass")
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--exclude-first-token", action="store_true",
                    help="ignore key 0 (attention sink) when taking the top three")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--random-init", action="store_true",
                    help="tiny randomly initialised model and random tokens (no download)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model, tokenizer = load_model(args)
    model.to(device).eval()
    n_layers = model.config.num_hidden_layers

    if args.random_init:
        ids = torch.randint(0, model.config.vocab_size, (args.window * 4,))
    else:
        text = args.text_file.read_text(encoding="utf-8")
        ids = torch.tensor(tokenizer(text)["input_ids"])
    windows = token_windows(ids, args.window, args.max_windows)
    if not windows:
        raise SystemExit("text too short: need at least one window of 16 tokens")

    per_layer = [[] for _ in range(n_layers)]
    with torch.no_grad():
        for chunk in windows:
            out = model(chunk.unsqueeze(0).to(device), output_attentions=True)
            for layer, attn in enumerate(out.attentions):
                per_layer[layer].append(row_gaps(attn[0], exclude_first_key=args.exclude_first_token))

    summary = []
    for layer in range(n_layers):
        for r in summarize_heads(per_layer[layer]):
            summary.append({"layer": layer, **r})

    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["layer", "head", "n_rows", "mean_entropy_nats", "frac_divergent",
              "median_exponent", "median_d1", "median_d2"]
    with open(args.out / "head_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in summary:
            w.writerow({k: r.get(k, "") for k in fields})

    # flat per-row arrays for further analysis
    cols = {k: [] for k in ("layer", "head", "d1", "d2", "entropy")}
    for layer, gaps in enumerate(per_layer):
        for g in gaps:
            H, Q = g.d1.shape
            m = g.valid
            heads = torch.arange(H).unsqueeze(1).expand(H, Q)
            cols["layer"].append(np.full(int(m.sum()), layer, dtype=np.int16))
            cols["head"].append(heads[m].numpy().astype(np.int16))
            cols["d1"].append(g.d1[m].numpy())
            cols["d2"].append(g.d2[m].numpy())
            cols["entropy"].append(g.entropy[m].numpy())
    np.savez_compressed(args.out / "rows.npz", **{k: np.concatenate(v) for k, v in cols.items()})

    plot_heads(summary, n_layers, args.out / "heads.png")

    rows_total = sum(r.get("n_rows", 0) for r in summary)
    frac_all = (
        sum(r["frac_divergent"] * r["n_rows"] for r in summary if r.get("n_rows")) / rows_total
        if rows_total else float("nan")
    )
    meta = {
        "model": "random-init" if args.random_init else args.model,
        "revision": args.revision,
        "text_file": None if args.random_init else str(args.text_file),
        "tokens": int(sum(len(c) for c in windows)),
        "windows": len(windows),
        "window": args.window,
        "exclude_first_token": args.exclude_first_token,
        "device": str(device),
        "rows": rows_total,
        "frac_divergent_all_rows": frac_all,
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=2))

    print(f"{meta['tokens']} tokens, {len(windows)} windows, {rows_total} rows on {device}")
    print(f"fraction divergent over all rows: {frac_all:.3f} (null 2/3 = {NULL_DIVERGENT_FRACTION:.3f})")
    print(f"wrote {args.out}/head_summary.csv, rows.npz, heads.png, run.json")


if __name__ == "__main__":
    main()
