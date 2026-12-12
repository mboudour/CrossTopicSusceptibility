"""Write the fold table of the pseudo-arclength continuation (CSV) and compare fold sets
between the default run (ds_max = 0.005) and the refined run (ds_max = 0.0025)."""
import json, csv, numpy as np
base = json.load(open("../data/v3_continuation_ER_g20.json"))
try:
    fine = json.load(open("../data/v3_continuation_ER_g20_ds0.0025.json"))
except FileNotFoundError:
    fine = None
keys = ["h", "gap", "lam_closest_zero", "second_smallest_abs_eig", "npos_before", "npos_after", "th_before", "th_after", "resid"]
with open("../data/v3_fold_table.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["index"] + keys)
    for k, f in enumerate(base["folds"]):
        w.writerow([k] + [f.get(key, "") for key in keys])
B = base["branch"]
summ = dict(n_folds=len(base["folds"]), n_points=len(B),
            max_resid=max(p["resid"] for p in B),
            morse_jumps=sorted({abs(f["npos_after"] - f["npos_before"]) for f in base["folds"]}) if "npos_after" in base["folds"][0] else None,
            min_second_smallest_abs_eig_at_folds=min(f["second_smallest_abs_eig"] for f in base["folds"]) if "second_smallest_abs_eig" in base["folds"][0] else None,
            min_abs_eig_at_stable_points=min(p["min_abs_eig"] for p in B if p["npos"] == 0) if "min_abs_eig" in B[0] else None)
if fine is not None:
    hb = np.array([f["h"] for f in base["folds"]]); gb = np.array([f["gap"] for f in base["folds"]])
    hf = np.array([f["h"] for f in fine["folds"]]); gf = np.array([f["gap"] for f in fine["folds"]])
    summ["n_folds_refined"] = len(hf)
    if len(hf) == len(hb):
        summ["max_fold_h_difference"] = float(np.abs(hb - hf).max())
        summ["max_fold_gap_difference"] = float(np.abs(gb - gf).max())
json.dump(summ, open("../data/v3_fold_summary.json", "w"), indent=1)
print(summ)
