"""Simulate 14 weeks of production traffic with a drift event in week 7."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import make_customers
from detectors import feature_drift_report
from feature_store import store
from monitor import ModelMonitor

WEEKS = 14
DRIFT_WEEK = 7


def main() -> None:
    # ---- train the production model on week-0 data ---- #
    raw0 = make_customers(n=8000, seed=0)
    X0, y0, names = store.get_training_frame(raw0, "churned")
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(X0, y0)
    s0 = model.predict_proba(X0)[:, 1]
    ref_auc = roc_auc_score(y0, s0)
    print(f"Reference model trained: ROC-AUC {ref_auc:.4f} on {len(X0):,} rows")
    print(f"Simulating {WEEKS} weeks; drift is injected from week {DRIFT_WEEK}.\n")

    mon = ModelMonitor(X0, s0, ref_auc, names)
    retrained_at = None
    last_retrain = -99
    retrain_log = []

    print(f"{'wk':>3} {'rows':>5} {'ROC-AUC':>8} {'maxPSI':>7} {'feature':>20}  alerts")
    for wk in range(1, WEEKS + 1):
        # drift ramps in gradually, as it does in reality
        d = 0.0 if wk < DRIFT_WEEK else min(1.0, (wk - DRIFT_WEEK + 1) * 0.28)
        raw = make_customers(n=1200, seed=100 + wk, drift=d)
        X, y, _ = store.get_training_frame(raw, "churned")
        scores = model.predict_proba(X)[:, 1]

        alerts = mon.observe_week(wk, X, y, scores)
        rep = feature_drift_report(X0, X, names)
        auc = roc_auc_score(y, scores)
        tag = " ".join(f"{a.kind}:{a.severity}" for a in alerts) or "-"
        print(f"{wk:3d} {len(X):5d} {auc:8.4f} {rep[0].psi:7.3f} "
              f"{rep[0].feature:>20}  {tag}")

        do, why = mon.should_retrain(wk)
        if do and wk - last_retrain >= 3:        # cooldown between retrains
            last_retrain = wk
            retrained_at = retrained_at or wk
            print(f"      >> AUTO-RETRAIN TRIGGERED ({why})")
            raw_new = make_customers(n=6000, seed=500 + wk, drift=d)
            Xn, yn, _ = store.get_training_frame(raw_new, "churned")
            new_model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced"))
            new_model.fit(Xn, yn)
            # validate the challenger on the *current* week before swapping
            old_auc = roc_auc_score(y, scores)
            new_auc = roc_auc_score(y, new_model.predict_proba(X)[:, 1])
            if new_auc > old_auc + 0.005:
                model = new_model
                mon.ref_X, mon.ref_scores = Xn, new_model.predict_proba(Xn)[:, 1]
                retrain_log.append((wk, "promoted", old_auc, new_auc))
                print(f"      >> challenger PROMOTED: ROC-AUC "
                      f"{old_auc:.4f} -> {new_auc:.4f} (+{new_auc-old_auc:.4f})")
            else:
                retrain_log.append((wk, "rejected", old_auc, new_auc))
                print(f"      >> challenger rejected: {new_auc:.4f} vs {old_auc:.4f} "
                      f"(gain below +0.005)")

    print("\nDRIFT DIAGNOSIS at the final week")
    raw_f = make_customers(n=3000, seed=999, drift=1.0)
    Xf, yf, _ = store.get_training_frame(raw_f, "churned")
    print(f"{'feature':24s} {'PSI':>7} {'KL':>7} {'JS':>7} {'KS':>7} "
          f"{'KS p':>9}  severity")
    for d in feature_drift_report(X0, Xf, names)[:8]:
        print(f"{d.feature:24s} {d.psi:7.3f} {d.kl:7.3f} {d.js:7.4f} "
              f"{d.ks_stat:7.3f} {d.ks_p:9.2e}  {d.severity}")

    print(f"\nALERT SUMMARY ({len(mon.state.alerts)} alerts)")
    kinds = {}
    for a in mon.state.alerts:
        kinds.setdefault((a.kind, a.severity), []).append(a.week)
    for (k, s), wks in sorted(kinds.items()):
        print(f"  {k:20s} {s:6s} weeks {wks}")
    print("  retrain attempts:")
    for wk, outcome, o, n in retrain_log:
        print(f"    week {wk:2d}  {outcome:9s} {o:.4f} -> {n:.4f}")
    print(f"  first retrain triggered: week {retrained_at}")
    print(f"  detection lag after drift onset (week {DRIFT_WEEK}): "
          f"{retrained_at - DRIFT_WEEK} weeks")


if __name__ == "__main__":
    main()
