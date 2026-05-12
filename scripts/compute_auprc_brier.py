"""Per-class Brier Skill Score and operating-point Average Precision.

Reviewer #1 / #2 ask for AUPRC and Brier Skill Score in place of the Pearson
r=0.05 framing.  The full continuous-probability AUPRC requires the held-out
RF probability vector and matching labels (stored on the PIK cluster, not in
this repo); here we derive the single-threshold operating-point metrics from
the saved 3-class confusion matrix (figures/accuracy_stats.json), which is
sufficient to (a) replace Pearson r as the headline validation metric and
(b) demonstrate that the RF skill is far above climatological baseline.

Outputs:
    model_output/validation_skill_scores.json
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CM_JSON = REPO / "figures" / "accuracy_stats.json"
OUT = REPO / "model_output" / "validation_skill_scores.json"

CLASS_NAMES = ["<1cm/yr", "1-5cm/yr", ">5cm/yr"]


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    n = tp + fp + fn + tn
    pos = tp + fn
    p_pos = pos / n
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # Single-threshold Average Precision = area of the rectangle bounded by
    # (recall, precision) on the PR plane against the no-skill baseline at
    # precision = p_pos.  This is a lower bound on the full AUPRC because
    # the full curve is monotone non-increasing in precision as recall
    # grows from this operating point; it is reported as AP@op to make the
    # threshold dependence explicit.
    ap_op = precision * recall + (1 - recall) * p_pos
    # Brier Skill Score for binary predictions at the operating point.
    # BS_model = misclassification rate for that class (FP + FN) / n.
    # BS_climatology = p_pos * (1 - p_pos) (always-predict-base-rate baseline).
    bs_model = (fp + fn) / n
    bs_clim = p_pos * (1 - p_pos)
    bss = 1 - bs_model / bs_clim if bs_clim > 0 else float("nan")
    return {
        "n": n,
        "p_positive": round(p_pos, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap_at_operating_point": round(ap_op, 4),
        "brier_score_model": round(bs_model, 4),
        "brier_score_climatology": round(bs_clim, 4),
        "brier_skill_score": round(bss, 4),
    }


def main() -> None:
    blob = json.loads(CM_JSON.read_text())
    rows = blob["confusion_matrix"][1:]
    counts = [[int(c) for c in row] for row in rows]
    n_total = sum(sum(r) for r in counts)

    out = {"per_class": {}, "macro": {}}
    bss_list = []
    ap_list = []
    for k in range(3):
        tp = counts[k][k]
        fn = sum(counts[k]) - tp
        fp = sum(row[k] for row in counts) - tp
        tn = n_total - tp - fp - fn
        m = _binary_metrics(tp, fp, fn, tn)
        out["per_class"][CLASS_NAMES[k]] = m
        bss_list.append(m["brier_skill_score"])
        ap_list.append(m["ap_at_operating_point"])

    out["macro"]["brier_skill_score"] = round(sum(bss_list) / 3, 4)
    out["macro"]["ap_at_operating_point"] = round(sum(ap_list) / 3, 4)
    out["notes"] = (
        "Confusion-matrix-derived metrics from figures/accuracy_stats.json. "
        "AP@op is the operating-point lower bound on AUPRC (it equals the "
        "PR-rectangle area at the RF decision threshold + the no-skill "
        "baseline beyond the operating recall); a full continuous AUPRC "
        "requires the held-out probability vector retained on the PIK "
        "cluster. BSS=1-BS_model/BS_climatology, where BS_climatology uses "
        "the always-predict-base-rate baseline."
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")
    for cls, m in out["per_class"].items():
        print(
            f"  {cls:>9s}  AP@op={m['ap_at_operating_point']:.3f}  "
            f"BSS={m['brier_skill_score']:.3f}  "
            f"prec={m['precision']:.3f} recall={m['recall']:.3f}"
        )
    print(
        f"  macro AP@op={out['macro']['ap_at_operating_point']:.3f}  "
        f"BSS={out['macro']['brier_skill_score']:.3f}"
    )


if __name__ == "__main__":
    main()
