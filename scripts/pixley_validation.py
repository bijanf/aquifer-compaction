"""Per-year cumulative inelastic compaction at the Pixley CA 0.5deg cell,
plus alpha-calibrated values, and a comparison vs the historical extensometer
record for the Pixley site (Helm 1975; Sneed et al. 2013, 2018).
"""
import sys, json, math
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")

from src.consolidation import ConsolidationState, step_compaction
from physics_hindcast import (
    aggregate_aquitard_to_halfdeg,
    _effective_storage_coef,
    _load_head_series,
    GHM_SPEC,
    GCMS,
)

LAT_AX = 89.75 - 0.5 * np.arange(360)
LON_AX = -179.75 + 0.5 * np.arange(720)
ROW = int(np.argmin(np.abs(LAT_AX - 35.97)))
COL = int(np.argmin(np.abs(LON_AX - (-119.29))))
print(f"Cell row={ROW} col={COL} -> ({LAT_AX[ROW]:.2f}, {LON_AX[COL]:.2f})")

aq = aggregate_aquitard_to_halfdeg()
b = float(aq["b"][ROW, COL])
sskv = float(aq["Sskv"][ROW, COL])
sske = float(aq["Sske"][ROW, COL])
tau = float(aq["tau_b"][ROW, COL])
print(f"b={b:.2f} m, Sskv={sskv:.3e}, Sske={sske:.3e}, tau={tau:.2f} yr")

s_eff_global = _effective_storage_coef(aq)
ghm = "watergap"
heads = []
for gcm in GCMS:
    h = _load_head_series(gcm, s_eff_global, ghm=ghm)
    heads.append(h[:, ROW, COL].astype(np.float64))

T = heads[0].shape[0]
years = 1901 + np.arange(T)
print(f"T={T}, years 1901..{1901+T-1}")

mins = [np.nanmin(h) for h in heads]
h_pc = float(np.nanmedian(mins))
print(f"h_pc(ensemble-median min head) = {h_pc:.2f} m")

# Run per-GCM, record year-by-year cumulative inelastic compaction
tracks = np.zeros((len(GCMS), T))
breach_years = {}
for k, (gcm, h_series) in enumerate(zip(GCMS, heads)):
    h0 = float(h_series[0]) if np.isfinite(h_series[0]) else h_pc
    h_eff0 = min(h0, h_pc)
    state = ConsolidationState(
        h_eff=np.array(h_eff0, dtype=np.float32),
        h_pc=np.array(h_pc, dtype=np.float32),
        delta_inel=np.array(0.0, dtype=np.float32),
        delta_elas=np.array(0.0, dtype=np.float32),
    )
    breach = None
    for t in range(1, T):
        h_t = float(h_series[t]) if np.isfinite(h_series[t]) else float(state.h_eff)
        res = step_compaction(
            state, np.array(h_t, dtype=np.float32), 1.0,
            np.array(b, dtype=np.float32), np.array(sskv, dtype=np.float32),
            np.array(sske, dtype=np.float32), np.array(tau, dtype=np.float32),
        )
        state = res.state
        tracks[k, t] = float(state.delta_inel)
        if breach is None and float(state.delta_inel) > 1e-4:
            breach = int(years[t])
    breach_years[gcm] = breach
    print(f"  {gcm}: breach={breach}, final={tracks[k,-1]*1000:.1f} mm raw")

# Mean across 5 GCMs (matches the raster aggregation in physics_hindcast)
mean_track = tracks.mean(axis=0)
# After alpha=9.9 (Central Valley regional alpha)
ALPHA_REG = 9.9
calib_track = mean_track * ALPHA_REG

# Find "first year cumulative > 1 cm raw" as a stricter breach metric
def first_year_above(arr, threshold):
    idx = np.where(arr > threshold)[0]
    return int(years[idx[0]]) if len(idx) else None

print()
print("=== ENSEMBLE-MEAN (5 GCMs) ===")
print(f"Year cumul_raw_m (mean) cumul_alpha9.9_m")
for t in range(0, T, 10):
    print(f"  {years[t]}: {mean_track[t]:.4f} m raw, {calib_track[t]:.4f} m × alpha=9.9")
print(f"  {years[-1]}: {mean_track[-1]:.4f} m raw, {calib_track[-1]:.4f} m × alpha=9.9")

print()
print("Ensemble-mean breach years (first year cumulative > floor):")
for thresh, label in [(1e-4, "0.1 mm"), (1e-3, "1 mm"), (1e-2, "1 cm"), (1e-1, "10 cm")]:
    raw = first_year_above(mean_track, thresh)
    cal = first_year_above(calib_track, thresh)
    print(f"  raw>{label}: {raw} ; alpha9.9>{label}: {cal}")

# Save to npz for plotting + provenance
out = Path("model_output/physics/pixley_validation.npz")
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    out,
    years=years,
    cumulative_per_gcm_m=tracks,
    cumulative_mean_m=mean_track,
    cumulative_alpha_reg_m=calib_track,
    head_per_gcm_m=np.stack(heads),
    h_pc_m=np.array(h_pc),
    cell_lat=LAT_AX[ROW],
    cell_lon=LON_AX[COL],
    aquitard_b_m=b,
    aquitard_Sskv=sskv,
    alpha_reg=ALPHA_REG,
    gcm_names=np.array(GCMS),
)
meta = {
    "cell_lat": float(LAT_AX[ROW]),
    "cell_lon": float(LON_AX[COL]),
    "row": ROW, "col": COL,
    "aquitard_b_m": b, "aquitard_Sskv": sskv, "aquitard_Sske": sske, "aquitard_tau_yr": tau,
    "h_pc_m": h_pc,
    "T_years": T,
    "year_first": 1901, "year_last": 1901+T-1,
    "alpha_reg_central_valley": ALPHA_REG,
    "breach_years_per_gcm": breach_years,
    "ensemble_mean_breach_first_year_above_0.1mm": first_year_above(mean_track, 1e-4),
    "ensemble_mean_breach_first_year_above_1mm": first_year_above(mean_track, 1e-3),
    "ensemble_mean_breach_first_year_above_1cm_alpha_calibrated": first_year_above(calib_track, 1e-2),
    "ensemble_mean_breach_first_year_above_10cm_alpha_calibrated": first_year_above(calib_track, 1e-1),
    "cumulative_2014_raw_mm": float(mean_track[-1] * 1000),
    "cumulative_2014_alpha_calibrated_mm": float(calib_track[-1] * 1000),
}
with open("model_output/physics/pixley_validation.json", "w") as f:
    json.dump(meta, f, indent=2)
print()
print("Saved:", out)
print("Saved: model_output/physics/pixley_validation.json")
print(json.dumps(meta, indent=2))
