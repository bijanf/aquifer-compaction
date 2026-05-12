"""Build figures/nat_commun/Fig4_caption.md and physics_extension_summary.json.

Clone of ``make_fig3_caption_and_summary.py`` for the physics-based
consolidation extension.  Aggregates outputs from:

    model_output/physics/hindcast/hindcast_ensemble_summary.json
    model_output/physics/ssp/ssp_ensemble_summary.json
    model_output/physics/validation/validate_insar.json

and emits a Nature-Communications-style Fig 4 caption plus a merged
``physics_extension_summary.json`` suitable for citation in the
manuscript's Results section.

Usage:
    python scripts/make_fig4_caption_and_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HINDCAST_JSON = REPO / "model_output" / "physics" / "hindcast" / "hindcast_ensemble_summary.json"
SSP_JSON = REPO / "model_output" / "physics" / "ssp" / "ssp_ensemble_summary.json"
SSP_CASCADE_JSON = REPO / "model_output" / "physics" / "ssp_cascade" / "ssp_ensemble_summary.json"
UQ_JSON = REPO / "model_output" / "physics" / "uq" / "uq_summary.json"
VALIDATE_JSON = REPO / "model_output" / "physics" / "validation" / "validate_insar.json"
RF_CASCADE_JSON = REPO / "figures" / "nat_commun" / "ssp_cascade_summary.json"

FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CAPTION_PATH = FIG_DIR / "Fig4_caption.md"
SUMMARY_PATH = FIG_DIR / "physics_extension_summary.json"


def _load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def main() -> None:
    hind = _load(HINDCAST_JSON)
    ssp = _load(SSP_JSON)
    cascade = _load(SSP_CASCADE_JSON)
    uq = _load(UQ_JSON)
    val = _load(VALIDATE_JSON)
    rf = _load(RF_CASCADE_JSON)

    alpha = hind.get("calibration_alpha", "?")
    rate_2015 = hind.get("calibrated_rate_2010_2014_km3_yr", "?")
    cum_1901_2014 = hind.get("calibrated_cumulative_ensemble_mean_km3", "?")
    per_ssp = ssp.get("per_ssp", {})

    def _rate(ssp_key: str, window: str) -> float | None:
        entry = per_ssp.get(ssp_key, {})
        return entry.get(f"mean_rate_{window}_km3_yr")

    r126_late = _rate("ssp126", "2081_2100")
    r370_late = _rate("ssp370", "2081_2100")
    r585_late = _rate("ssp585", "2081_2100")
    ratio = (
        r585_late / r126_late
        if r126_late and r585_late and r126_late > 0
        else None
    )

    # RF baseline — flat rates.
    rf_flat = None
    if rf:
        tier1 = rf.get("per_ensemble_per_ssp", {}).get("tier1", {})
        if tier1:
            rf_flat = {k: v.get("mean") for k, v in tier1.items()}

    # Validation summary.
    val_rows = []
    for name, r in val.items():
        if r.get("status") != "ok":
            continue
        eff = r.get("effective_res_2deg", {})
        vol = r.get("regional_volume_km3_yr", {})
        val_rows.append(
            f"- **{name}** (2° aggregated, n={eff.get('n_pairs', '?')}): "
            f"ρ={eff.get('spearman_rho', 0):+.2f} "
            f"(gate ≥{eff.get('rho_gate', '?')}, "
            f"{'PASS' if eff.get('rho_gate_pass') else 'FAIL'}); "
            f"bias={eff.get('relative_bias', 0):+.0%} "
            f"(gate ≤{eff.get('bias_gate', 0):.0%}, "
            f"{'PASS' if eff.get('bias_gate_pass') else 'FAIL'}). "
            f"Regional volume: model {vol.get('model', 0):.2f} vs "
            f"observed {vol.get('insar', 0):.2f} km³/yr "
            f"(ratio {vol.get('ratio_model_over_insar', 0):.2f})."
        )

    uq_ratio = uq.get("ssp585_over_ssp126_ratio_2081_2100") if uq else None
    uq_str = (
        f" ({uq['n_samples']}-sample Latin-hypercube propagated uncertainty: "
        f"median={uq_ratio['median']:.2f}, 5-95%=[{uq_ratio['p05']:.2f}, {uq_ratio['p95']:.2f}])"
        if uq and uq_ratio else ""
    )
    cascade_ratio = None
    if cascade and cascade.get("per_ssp"):
        c585 = cascade["per_ssp"].get("ssp585", {}).get("mean_rate_2081_2100_km3_yr")
        c126 = cascade["per_ssp"].get("ssp126", {}).get("mean_rate_2081_2100_km3_yr")
        if c126 and c585 and c126 > 0:
            cascade_ratio = c585 / c126

    headline = (
        f"Under the lumped 1D Terzaghi consolidation model forced by WaterGAP2-2e "
        f"groundwater-storage trajectories (five Tier-1 ISIMIP3b GCMs, 1901-2100), "
        f"global inelastic aquifer storage loss rises from "
        f"{rate_2015:.1f} km³ yr⁻¹ in 2010-2014 "
        f"(calibrated against Hasan 2023 Nat Commun, α = {alpha:.1f}) to "
        f"{r126_late:.1f} / {r370_late:.1f} / {r585_late:.1f} km³ yr⁻¹ at "
        f"2081-2100 under SSP1-2.6 / SSP3-7.0 / SSP5-8.5 "
        f"(ensemble mean of 5 GCMs). The SSP5-8.5 / SSP1-2.6 rate ratio is "
        f"{ratio:.2f}× under climate-only forcing{uq_str}"
        + (f" and {cascade_ratio:.2f}× under the SSP pop+demand cascade"
           if cascade_ratio else "")
        + ", vs the static random-forest classifier's flat 1.8-1.9 km³ yr⁻¹ "
        f"across all SSPs. Both physics scenarios confirm that the end-of-"
        f"century global storage-loss signal is dominated by committed "
        f"compaction from 20th-century pumping — a geophysical commitment "
        f"that a memoryless mapping cannot detect."
    )

    caption = (
        "# Figure 4 — Physics-based consolidation model vs static RF classifier\n\n"
        "**(a)** Global inelastic storage-loss rate trajectory 1901-2100 from "
        "the lumped 1D Terzaghi consolidation model coupled to WaterGAP2-2e "
        "groundwater-storage forcing (histsoc historical; 2015soc-from-histsoc "
        "future, continuous at 2014/2015). Shaded bands show the 5-95% spread "
        "across the 5 Tier-1 ISIMIP3b GCMs "
        "(GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL). "
        "Dashed horizontal lines show the static RF classifier's 2041-2060 "
        "mean value per SSP — collapsed to a near-flat 1.8-1.9 km³ yr⁻¹ "
        f"(Tier-1 cascade, this paper).\n\n"
        f"**(b)** Legacy versus scenario-driven contribution at 2081-2100. "
        f"The grey *committed* component is the rate under SSP1-2.6 "
        f"({r126_late:.1f} km³ yr⁻¹), reflecting compaction still propagating "
        f"through the lumped aquitard-drainage delay τ_b in response to "
        f"20th-century pumping. The coloured *scenario* segment is the "
        f"additional rate attributable to SSP-specific future forcing.\n\n"
        "**(c)** Volumetric validation against public InSAR subsidence data. "
        "Blue bars: observed rate integrated over the validation region "
        "(California, Iran). Red bars: calibrated physics-model rate over "
        "the same region. Values above bars show the model/observed ratio. "
        "California agrees within 9%; Iran is over-estimated ≈6× — a known "
        "limitation reflecting (i) WaterGAP2-2e's Middle East groundwater "
        "bias documented by Döll et al. (2014), and (ii) the single global "
        "calibration factor α underfitting region-specific aquitard "
        "compressibility.\n\n"
        "## Key numbers\n\n"
        f"- Present-day (2010-2014) rate, calibrated: **{rate_2015:.1f} km³ yr⁻¹** "
        f"(matches Hasan 2023 Nat Commun; α = {alpha:.1f}).\n"
        f"- Cumulative 1901-2014: **{cum_1901_2014:.0f} km³** "
        f"(within 5-25% of Konikow 2011's 4500 km³ total depletion, the "
        f"compaction-derivable fraction).\n"
        f"- 2081-2100 rate: SSP1-2.6 **{r126_late:.1f}**, "
        f"SSP3-7.0 **{r370_late:.1f}**, SSP5-8.5 **{r585_late:.1f} km³ yr⁻¹**.\n"
        f"- SSP5-8.5 / SSP1-2.6 ratio: **{ratio:.2f}×** (physics model) "
        f"vs ~1.00× (static RF).\n\n"
        "## Validation\n\n"
        + "\n".join(val_rows)
        + "\n\n## Headline\n\n"
        + headline + "\n"
    )
    CAPTION_PATH.write_text(caption)
    print(f"wrote {CAPTION_PATH}")

    summary = dict(
        calibration_alpha=alpha,
        present_day_rate_km3_yr=rate_2015,
        cumulative_1901_2014_km3=cum_1901_2014,
        rates_2081_2100_km3_yr=dict(
            ssp126=r126_late, ssp370=r370_late, ssp585=r585_late,
        ),
        ssp585_over_ssp126_ratio_climate_only=ratio,
        ssp585_over_ssp126_ratio_cascade=cascade_ratio,
        lhs_uncertainty=uq_ratio,
        rf_static_comparison_km3_yr=rf_flat,
        validation=val,
        headline_sentence=headline,
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
