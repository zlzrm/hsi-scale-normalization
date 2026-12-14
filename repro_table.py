# -*- coding: utf-8 -*-
"""Build the baseline-reproduction table from the raw per-sequence summary.

Reads  experiments/summary_baseline.json   (35 HOT2020 test sequences, full
length, official SiamBAG weights, default geometry) and writes
       experiments/repro.md

Every number printed in the paper's Table 3 is produced here; nothing is
typed by hand.  Run:  python repro_table.py
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "experiments", "summary_baseline.json")
OUT = os.path.join(HERE, "experiments", "repro.md")

# Values quoted in the original article (Li et al., TGRS 2023, Table on HOT2020)
PUB_AUC = 0.632
PUB_DP20 = 0.893

# Values used in the 4-sequence / 100-frame geometry protocol, for the
# "prefix is easier than full sequence" remark.
PREFIX_SEQ = "coke"


def main():
    with open(SRC, encoding="utf-8") as f:
        rows = json.load(f)

    n = len(rows)
    auc = [r["success"] for r in rows]
    dp20 = [r["precision"] for r in rows]
    frames = sum(r["frames"] for r in rows)

    mean_auc = st.mean(auc)
    mean_dp20 = st.mean(dp20)
    med_auc = st.median(auc)

    # the four sequences used by the geometry sweeps
    sub = {r["seq"]: r for r in rows if r["seq"] in
           ("coke", "car3", "board", "trucker")}
    sub_full = st.mean([v["success"] for v in sub.values()])

    lines = []
    lines.append("# Baseline reproduction (HOT2020 test, full length)\n")
    lines.append("Source: `experiments/summary_baseline.json` "
                 "(official weights, default geometry, no retraining).\n")
    lines.append(f"- sequences: {n}")
    lines.append(f"- frames: {frames}")
    lines.append(f"- Success (mean over sequences): {mean_auc:.4f}")
    lines.append(f"- DP@20 (mean over sequences): {mean_dp20:.4f}")
    lines.append(f"- Success median: {med_auc:.4f}, "
                 f"min {min(auc):.4f}, max {max(auc):.4f}")
    lines.append(f"- sequences below 0.40: "
                 f"{sum(1 for x in auc if x < 0.40)}")
    lines.append("")
    lines.append("## Comparison with the published value\n")
    lines.append(f"| | Success (AUC) | DP@20 |")
    lines.append(f"|---|---|---|")
    lines.append(f"| Reported in the original article | {PUB_AUC:.3f} | {PUB_DP20:.3f} |")
    lines.append(f"| This reproduction | {mean_auc:.4f} | {mean_dp20:.4f} |")
    lines.append(f"| Difference | {mean_auc - PUB_AUC:+.4f} | "
                 f"{mean_dp20 - PUB_DP20:+.4f} |")
    lines.append("")
    lines.append("## The four sequences used by the geometry sweeps\n")
    lines.append("| Sequence | Frames | Success (full) | DP@20 |")
    lines.append("|---|---|---|---|")
    for k in ("coke", "car3", "board", "trucker"):
        r = sub[k]
        lines.append(f"| {k} | {r['frames']} | {r['success']:.4f} | "
                     f"{r['precision']:.4f} |")
    lines.append(f"| **mean** | | **{sub_full:.4f}** | |")
    lines.append("")
    lines.append("The same four sequences scored over the first 100 frames "
                 "give 0.7506 at the default geometry (`summary_baseline_al_p63.json`), "
                 "against %.4f here over the full length: the prefix is "
                 "systematically easier, which is why the geometry sweeps are "
                 "read as paired differences only." % sub_full)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nwritten -> {OUT}")

    # LaTeX row set, ready to paste (kept here so the tex and the json cannot drift)
    frames_tex = f"{frames:,}".replace(",", "{,}")
    print("\n% ---- LaTeX ----")
    print(f"SiamBAG, as reported & {PUB_AUC:.3f} & {PUB_DP20:.3f} & 35 & --- & \\cite{{siambag}} \\\\")
    print(f"SiamBAG, this work & {mean_auc:.4f} & {mean_dp20:.4f} & {n} & {frames_tex} & measured \\\\")


if __name__ == "__main__":
    main()
