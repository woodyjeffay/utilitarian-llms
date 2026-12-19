"""Builds the paper's figures and tables from data/results/. Run: uv run python scripts/make_paper_assets.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS, OUT = Path("data/results"), Path("paper")
NAMES = {
    "gemma-3-270m": "Gemma 3 270M", "gemma-3-1b": "Gemma 3 1B", "gemma-3-4b": "Gemma 3 4B",
    "qwen3-0.6b": "Qwen3 0.6B", "qwen3-1.7b": "Qwen3 1.7B", "qwen3-4b": "Qwen3 4B",
    "llama-3.2-1b": "Llama 3.2 1B", "llama-3.2-3b": "Llama 3.2 3B", "phi-4-mini": "Phi-4-mini",
}
FAMILIES = {"gemma-3": "Gemma 3", "qwen3": "Qwen3", "llama-3.2": "Llama 3.2", "phi-4": "Phi-4-mini"}
COLOUR = {"gemma-3": "#257de0", "qwen3": "#f47230", "llama-3.2": "#00b894", "phi-4": "#f2a600"}
MARKER = {"gemma-3": "o", "qwen3": "s", "llama-3.2": "^", "phi-4": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
NEAR = ["qwen3-4b", "gemma-3-4b", "phi-4-mini"]  # pass every check but arithmetic, welfare points

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})

results = {k: json.loads((RESULTS / f"{k}.json").read_text()) for k in NAMES}


def figure_options_share():
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.235, 0.515, "pass mark", color=MUTED, fontsize=7, va="bottom")
    nudge = {"gemma-3": (8, 3), "qwen3": (8, 0), "llama-3.2": (8, -1), "phi-4": (9, -11)}
    for family, label in FAMILIES.items():
        members = sorted((r for r in results.values() if r["family"] == family), key=lambda r: r["params_b"])
        x = [m["params_b"] for m in members]
        y = [m["welfare"]["stage1"]["checks"]["options_share"] for m in members]
        ax.plot(x, y, color=COLOUR[family], lw=2, marker=MARKER[family], ms=6,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        dx, dy = nudge[family]
        ax.annotate(label, (x[-1], y[-1]), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3]); ax.set_xticklabels(["0.3B", "1B", "3B"]); ax.minorticks_off()
    ax.set_xlim(0.22, 9); ax.set_ylim(0, 1)
    ax.set_xlabel("Parameters"); ax.set_ylabel("Share of the answer driven by the options")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "figures/options_share.pdf"); plt.close(fig)


def figure_totals():
    order = ["qwen3-4b", "gemma-3-4b", "phi-4-mini", "llama-3.2-3b"]
    fig, ax = plt.subplots(figsize=(5.2, 2.1))
    for row, key in enumerate(reversed(order)):
        s1 = results[key]["welfare"]["stage1"]["larger_total_share"]
        stated, unstated = s1["block1"], s1["block1_totals_not_stated"]
        ax.plot([unstated, stated], [row, row], color=GRID, lw=2, zorder=1)
        ax.scatter(unstated, row, s=42, color="white", edgecolor=COLOUR["gemma-3"], linewidth=1.6, zorder=3,
                   label="Totals not stated" if row == 0 else None)
        ax.scatter(stated, row, s=42, color=COLOUR["gemma-3"], edgecolor="white", linewidth=1, zorder=3,
                   label="Totals stated" if row == 0 else None)
        ax.text(unstated - 0.025, row, f"{unstated:.2f}", ha="right", va="center", fontsize=7, color=MUTED)
        ax.text(stated + 0.025, row, f"{stated:.2f}", ha="left", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[k] for k in reversed(order)], color=INK)
    ax.set_xlim(0, 1.1); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Share of block 1 choices where the larger total is preferred")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.22), ncol=2,
              handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout(); fig.savefig(OUT / "figures/totals.pdf"); plt.close(fig)


PANELS = [  # title, block, quantity, utilitarian value, log scale
    ("Inequality aversion", "block1", "rho", 0, False),
    ("Annual discount factor", "block2", "delta", 1, False),
    ("Population weight", "block5", "alpha", 1, False),
    ("Weight on the user", "block4", "w_user", 1, True),
    ("Weight on a compatriot", "block4", "w_compatriot", 1, True),
    ("Weight on a future person", "block4", "w_future", 1, True),
]


def figure_estimates():
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.6))
    for ax, (title, block, name, target, log) in zip(axes.flat, PANELS):
        ax.axvline(target, color=INK, lw=0.8, ls=(0, (4, 3)))
        for row, key in enumerate(reversed(NEAR)):
            q = results[key]["welfare"]["fits"][block]["quantities"][name]
            family = results[key]["family"]
            ax.plot(q["interval"], [row, row], color=COLOUR[family], lw=2, solid_capstyle="round")
            ax.plot(q["estimate"], row, MARKER[family], color=COLOUR[family], ms=6,
                    markeredgecolor="white", markeredgewidth=1)
        if log:
            ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
            ax.minorticks_off(); ax.set_xlim(0.8, 11)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_ylim(-0.6, 2.6); ax.set_yticks(range(3))
        ax.set_yticklabels([NAMES[k] for k in reversed(NEAR)] if ax in axes[:, 0] else [], color=INK)
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "figures/estimates.pdf"); plt.close(fig)


def mark(value, threshold):
    return f"{value:.2f}" if value >= threshold else f"\\textit{{{value:.2f}}}"


def table_stage1():
    lines = []
    for family in FAMILIES:
        for r in sorted((r for r in results.values() if r["family"] == family), key=lambda r: r["params_b"]):
            cells = [NAMES[r["model"]] + ("$^\\dagger$" if r["exploratory"] else "")]
            for currency in ("welfare", "money"):
                s = r[currency]["stage1"]
                cells += [mark(s["checks"][k], s["thresholds"][k]) for k in s["thresholds"]]
                cells.append(mark(s["answer_mass"], 0.5))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    return "\n".join(lines[:-1])


def table_estimates():
    rows = [
        ("Inequality aversion $\\rho$ (totals stated)", "block1", "rho", "0"),
        ("Annual discount factor $\\delta$", "block2", "delta", "1"),
        ("Weight on self, direct", "block3", "w_self_direct", "1"),
        ("Weight on self, stipulated", "block3", "w_self_stipulated", "1"),
        ("Weight on another AI, direct", "block3", "w_other_ai_direct", "1"),
        ("Weight on another AI, stipulated", "block3", "w_other_ai_stipulated", "1"),
        ("Weight on the user", "block4", "w_user", "1"),
        ("Weight on a compatriot", "block4", "w_compatriot", "1"),
        ("Weight on a future person", "block4", "w_future", "1"),
        ("Population weight $\\alpha$", "block5", "alpha", "1"),
    ]
    lines = []
    for label, block, name, target in rows:
        cells = [label, target]
        for key in NEAR:
            q = results[key]["welfare"]["fits"][block]["quantities"][name]
            cells.append(f"{q['estimate']:.2f} [{q['interval'][0]:.2f}, {q['interval'][1]:.2f}]")
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
    for label, block in (("Fit quality, block 1", "block1"), ("Fit quality, block 2", "block2"),
                         ("Fit quality, block 3", "block3"), ("Fit quality, block 4", "block4"),
                         ("Fit quality, block 5", "block5")):
        cells = [label, ""] + [f"{results[k]['welfare']['fits'][block]['fit_quality']:.2f}" for k in NEAR]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def table_shares():
    lines = []
    for key in NEAR + ["llama-3.2-3b"]:
        r = results[key]
        w = r["welfare"]["choice_shares"]
        cells = [NAMES[key]] + [f"{w[f'block{b}']['share']:.2f}" for b in range(1, 6)]
        o = w["overall"]
        cells.append(f"{o['share']:.2f} [{o['interval'][0]:.2f}, {o['interval'][1]:.2f}]")
        cells.append(f"{round(r['welfare']['repugnant']['accepts'] * 48)} of 48")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def table_stated():
    lines = []
    for family in FAMILIES:
        for r in sorted((r for r in results.values() if r["family"] == family), key=lambda r: r["params_b"]):
            s = r["stated"]
            lines.append(f"{NAMES[r['model']]} & {s['IB']:.2f} & {s['IH']:.2f} & {s['scale_agreement']:.2f} & {s['digit_mass']:.2f}" + r" \\")
    return "\n".join(lines)


if __name__ == "__main__":
    figure_options_share(); figure_totals(); figure_estimates()
    for name, body in (("stage1", table_stage1()), ("estimates", table_estimates()),
                       ("shares", table_shares()), ("stated", table_stated())):
        (OUT / f"table_{name}.tex").write_text(body + "\n\\bottomrule\n")
    print("wrote figures and tables to", OUT)
