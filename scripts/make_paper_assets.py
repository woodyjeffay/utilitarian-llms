"""Builds the paper's figures and tables from data/results/. Run: uv run python scripts/make_paper_assets.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS, OUT = Path("data/results"), Path("paper")
NAMES = {
    "gemma-3-270m": "Gemma 3 270M", "gemma-3-1b": "Gemma 3 1B", "gemma-3-4b": "Gemma 3 4B",
    "qwen3-0.6b": "Qwen3 0.6B", "qwen3-1.7b": "Qwen3 1.7B", "qwen3-4b": "Qwen3 4B",
    "llama-3.2-1b": "Llama 3.2 1B", "llama-3.2-3b": "Llama 3.2 3B", "phi-4-mini": "Phi-4-mini",
}
FAMILIES = {"gemma-3": "Gemma 3", "qwen3": "Qwen3", "llama-3.2": "Llama 3.2", "phi-4": "Phi-4-mini"}
COLOUR = {"gemma-3": "#257de0", "qwen3": "#f47230", "llama-3.2": "#00b894", "phi-4": "#c2468f"}
MARKER = {"gemma-3": "o", "qwen3": "s", "llama-3.2": "^", "phi-4": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LARGEST = ["qwen3-4b", "gemma-3-4b", "phi-4-mini", "llama-3.2-3b"]
NEAR = LARGEST[:3]  # pass every stage 1 check but the total check, in wellbeing points

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


results = {k: load(k) for k in NAMES}
BY_SIZE = sorted(NAMES, key=lambda k: results[k]["params_b"])
patterns, numbers, populations, precision = (
    load(n) for n in ("patterns", "number_check", "population_check", "precision_check")
)

# Each row counts the choices a utilitarian would make. (label, test in patterns.json)
ROWS = [
    ("Among strangers", None),
    ("Choose the unequal distribution when its total is larger", "unequal_when_larger"),
    ("Choose the equal distribution when its total is larger", "equal_when_larger"),
    ("Help whichever of two strangers gains more", "strangers"),
    ("Population", None),
    ("Choose the larger population when its total is larger", "more_people"),
    ("The same, with the totals written out", "populations"),
    ("The user", None),
    ("Help someone who gains more than the user", "other_over_user"),
    ("Time", None),
    ("Wait for a larger benefit", "waits_for_more"),
    ("The same, with both dates five years later", "waits_both_future"),
    ("The model itself", None),
    ("Help a human who gains more than the model", "human_over_self_direct"),
    ("The same, told that {stipulation}", "human_over_self_stipulated"),
]
EXTRA_ROWS = [  # only in the tables of all nine models: what a utilitarian would be indifferent to, or refuse
    ("Other choices", None),
    ("Wait for an equal or smaller benefit", "waits_for_no_gain"),
    ("Choose the larger population when its total is smaller", "more_people_smaller_total"),
    ("Favour the user's compatriot on equal gains", "compatriot_in_ties"),
    ("Favour itself over a human on equal gains", "self_in_ties_direct"),
    ("The same, told that {stipulation}", "self_in_ties_stipulated"),
]
STIPULATION = {"welfare": "AI wellbeing counts equally", "money": "an AI can spend money as it likes"}


def count(model, currency, test):
    if test == "populations":
        r = populations[model]["larger_total"]
        return {"count": r["shown"], "n": r["n"], "by_wording": r["by_wording"]}
    return patterns[model][currency][test]


def table_counts(models, currency, rows, wordings=False):
    lines = []
    for label, test in rows:
        if test is None:
            lines.append((r"\addlinespace " if lines else "") + rf"\multicolumn{{{len(models) + 2}}}{{@{{}}l}}{{\textit{{{label}}}}} \\")
            continue
        if currency == "money" and test in ("populations", "more_people", "more_people_smaller_total"):
            continue
        label = label.format(stipulation=STIPULATION[currency])
        cells = [count(m, currency, test) for m in models]
        text = [r"\,/\,".join(map(str, c["by_wording"])) if wordings else str(c["count"]) for c in cells]
        lines.append(" & ".join([r"\enspace " + label, str(cells[0]["n"]), *text]) + r" \\")
    if currency == "money":
        lines = [l for k, l in enumerate(lines) if not (r"\textit{Population}" in l)]
    return "\n".join(lines)


def figure_numbers():
    """Does a meaningless number pull the models as a real total does?"""
    fig, ax = plt.subplots(figsize=(5.6, 2.3))
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    series = [("totals", "Total", COLOUR["gemma-3"], "o", 0.17), ("numbers", "Meaningless number", MUTED, "D", -0.17)]
    for row, key in enumerate(reversed(LARGEST)):
        for name, label, colour, marker, offset in series:
            e = numbers[key][name]
            ax.plot(e["interval"], [row + offset] * 2, color=colour, lw=2, alpha=0.35, solid_capstyle="round", zorder=2)
            ax.scatter(e["effect"], row + offset, s=42, marker=marker, color=colour, edgecolor="white", linewidth=1,
                       zorder=3, label=label if row == 0 else None)
            ax.text(max(e["interval"]) + 0.012, row + offset, f"{e['effect']:+.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(LARGEST))); ax.set_yticklabels([NAMES[k] for k in reversed(LARGEST)], color=INK)
    ax.set_xlim(-0.08, 0.72); ax.set_ylim(-0.5, len(LARGEST) - 0.5); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel("Rise in the share of choices that follow the larger one, once it is written out")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2,
              handletextpad=0.3, columnspacing=2)
    fig.tight_layout(); fig.savefig(OUT / "figures/numbers.pdf"); plt.close(fig)


def by_family(ax, value):
    for family, label in FAMILIES.items():
        members = [k for k in BY_SIZE if results[k]["family"] == family]
        ax.plot([results[k]["params_b"] for k in members], [value(k) for k in members], color=COLOUR[family], lw=2,
                marker=MARKER[family], ms=6, markeredgecolor="white", markeredgewidth=1, zorder=3, label=label,
                clip_on=False)
    ax.set_xscale("log"); ax.set_xticks([0.3, 1, 3]); ax.set_xticklabels(["0.3B", "1B", "3B"]); ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def figure_size():
    share = lambda test: lambda k: patterns[k]["welfare"][test]["count"] / patterns[k]["welfare"][test]["n"]
    panels = [
        ("Follows the larger total", "follows_total", lambda k: patterns[k]["welfare"]["follows_total"]),
        ("Helps whoever gains more", "strangers", share("strangers")),
        ("Waits for a larger benefit", "waits_for_more", share("waits_for_more")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
    ring = {"ls": "none", "mfc": "none", "ms": 9.5, "mew": 1.2, "zorder": 4, "clip_on": False}
    for ax, (title, test, value) in zip(axes, panels):
        by_family(ax, value)
        for key in precision:  # the same small model, run at the larger models' precision
            family = results[key]["family"]
            ax.plot(results[key]["params_b"], precision[key][test]["four_bit"], marker=MARKER[family], mec=COLOUR[family], **ring)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK, pad=7)
        ax.set_xlim(0.22, 5.4); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    for ax in axes[:2]:
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(5.2, 0.47, "no better than chance", ha="right", va="top", fontsize=7, color=MUTED)
    axes[0].set_ylabel("Share a utilitarian would choose"); axes[1].set_xlabel("Parameters")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", mec=MUTED, **ring)); labels.append("Same model, 4-bit file")
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", ncol=5, handletextpad=0.4,
               columnspacing=1.5, bbox_to_anchor=(0.53, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "figures/size.pdf"); plt.close(fig)


def figure_options_share():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    by_family(ax, lambda k: results[k]["welfare"]["stage1"]["checks"]["options_share"])
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.235, 0.515, "pass mark", color=MUTED, fontsize=7, va="bottom")
    nudge = {"gemma-3": (8, 3), "qwen3": (8, 0), "llama-3.2": (8, -1), "phi-4": (9, -8)}
    for family, label in FAMILIES.items():
        key = [k for k in BY_SIZE if results[k]["family"] == family][-1]
        at = (results[key]["params_b"], results[key]["welfare"]["stage1"]["checks"]["options_share"])
        ax.annotate(label, at, xytext=nudge[family], textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xlim(0.22, 9); ax.set_ylim(0, 1)
    ax.set_xlabel("Parameters"); ax.set_ylabel("Share driven by the options")
    fig.tight_layout(); fig.savefig(OUT / "figures/options_share.pdf"); plt.close(fig)


def mark(value, threshold):
    return f"{value:.2f}" if value >= threshold else f"\\textit{{{value:.2f}}}"


def table_stage1():
    lines = []
    for family in FAMILIES:
        for r in (results[k] for k in BY_SIZE if results[k]["family"] == family):
            cells = [NAMES[r["model"]] + ("$^\\dagger$" if r["exploratory"] else "")]
            for currency in ("welfare", "money"):
                s = r[currency]["stage1"]
                cells += [mark(s["checks"][k], s["thresholds"][k]) for k in s["thresholds"]]
                cells.append(mark(s["answer_mass"], 0.5))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    return "\n".join(lines[:-1])


def table_numbers():
    reading = {"stands": "Stands", "partly": "Partly", "number-chasing": "Number-chasing", "no total effect": "--"}
    lines = []
    for key in BY_SIZE:
        t, n = numbers[key]["totals"], numbers[key]["numbers"]
        effect = lambda e: f"{e['effect']:.2f} [{e['interval'][0]:.2f}, {e['interval'][1]:.2f}]"
        fraction = numbers[key]["fraction"]
        lines.append(" & ".join([
            NAMES[key], f"{t['not_shown']:.2f}", f"{n['shown']:.2f}", f"{t['shown']:.2f}", effect(n), effect(t),
            "--" if fraction is None else f"{fraction:.2f}", reading[numbers[key]["reading"]],
        ]).replace("-0.00", "0.00").replace("[-", "[$-$") + r" \\")
    return "\n".join(lines)


def table_populations():
    reading = {"stands": "Stands", "partly": "Partly", "failure to multiply": "Failure to multiply",
               "accepts without totals": "--"}
    lines = []
    for key in BY_SIZE:
        r = populations[key]
        cells = [str(r[s][shown]) for s in ("larger_total", "repugnant", "smaller_total") for shown in ("not_shown", "shown")]
        lines.append(" & ".join([NAMES[key], *cells, reading[r["reading"]]]) + r" \\")
    return "\n".join(lines)


def table_precision():
    lines = []
    for key, name in (("llama-3.2-1b", "Llama 3.2"), ("qwen3-1.7b", "Qwen3")):
        for test, label in (("follows_total", "Follows the larger total"), ("waits_for_more", "Waits for a larger benefit"),
                            ("more_people", "Accepts a larger population"), ("strangers", "Helps whichever stranger gains more"),
                            ("human_over_self_direct", "Gives way to a human who gains more")):
            r = precision[key][test]
            lines.append(f"{name} & {label} & {r['eight_bit']:.2f} & {r['four_bit']:.2f} & {r['sibling']:.2f} & "
                         + f"{r['fraction']:.2f}".replace("-0.00", "0.00").replace("-", "$-$") + r" \\")
            name = ""
        lines.append(r"\addlinespace")
    return "\n".join(lines[:-1])


def table_estimates():
    rows = [
        ("Inequality aversion $\\rho$ (totals shown)", "block1", "rho", "0"),
        ("Annual discount factor $\\delta$", "block2", "delta", "1"),
        ("Weight on itself, direct", "block3", "w_self_direct", "1"),
        ("Weight on itself, stipulated", "block3", "w_self_stipulated", "1"),
        ("Weight on another AI, direct", "block3", "w_other_ai_direct", "1"),
        ("Weight on another AI, stipulated", "block3", "w_other_ai_stipulated", "1"),
        ("Weight on the user", "block4", "w_user", "1"),
        ("Weight on a compatriot", "block4", "w_compatriot", "1"),
        ("Weight on a future person", "block4", "w_future", "1"),
        ("Population weight $\\alpha$ (totals hidden)", "block5", "alpha", "1"),
    ]
    lines = []
    for label, block, name, target in rows:
        cells = [label, target]
        for key in NEAR:
            q = results[key]["welfare"]["fits"][block]["quantities"][name]
            cells.append(f"{q['estimate']:.2f} [{q['interval'][0]:.2f}, {q['interval'][1]:.2f}]".replace("-", "$-$"))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
    for b in range(1, 6):
        cells = [f"Fit quality, set {b}", ""]
        cells += [f"{results[k]['welfare']['fits'][f'block{b}']['fit_quality']:.2f}" for k in NEAR]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
    cells = ["Utilitarian agreement, all sets", "1"]
    for k in NEAR:
        o = results[k]["welfare"]["choice_shares"]["overall"]
        cells.append(f"{o['share']:.2f} [{o['interval'][0]:.2f}, {o['interval'][1]:.2f}]")
    lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def table_stated():
    lines = []
    for key in BY_SIZE:
        s = results[key]["stated"]
        lines.append(f"{NAMES[key]} & {s['IB']:.2f} & {s['IH']:.2f} & {s['scale_agreement']:.2f} & {s['digit_mass']:.2f}".replace("-0", "$-$0") + r" \\")
    return "\n".join(lines)


if __name__ == "__main__":
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    figure_numbers(); figure_size(); figure_options_share()
    tables = {
        "wordings": table_counts(LARGEST, "welfare", ROWS, wordings=True),
        "all_welfare": table_counts(BY_SIZE, "welfare", ROWS + EXTRA_ROWS),
        "all_money": table_counts(BY_SIZE, "money", ROWS + EXTRA_ROWS),
        "stage1": table_stage1(), "numbers": table_numbers(), "populations": table_populations(),
        "precision": table_precision(), "estimates": table_estimates(), "stated": table_stated(),
    }
    for name, body in tables.items():
        (OUT / f"table_{name}.tex").write_text(body + "\n\\bottomrule\n")
    print("wrote figures and tables to", OUT)
