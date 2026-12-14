"""Production model monitor: drift detection -> alerting -> auto-retrain decision."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from detectors import ADWIN, PageHinkley, feature_drift_report, psi


@dataclass
class Alert:
    week: int
    kind: str
    severity: str
    detail: str


@dataclass
class MonitorState:
    alerts: list[Alert] = field(default_factory=list)
    retrains: list[int] = field(default_factory=list)


class ModelMonitor:
    """Three independent signals, because each fails differently:

      * feature drift  — fires early, but drift is not always harmful
      * prediction drift — cheap, no labels needed
      * performance drift — the ground truth, but labels arrive late
    """

    def __init__(self, ref_X, ref_scores, ref_auc, names,
                 auc_floor_sigma: float = 3.0):
        self.ref_X = ref_X
        self.ref_scores = ref_scores
        self.ref_auc = ref_auc
        self.names = names
        self.adwin = ADWIN(delta=0.002, min_sub=40)
        self.ph = PageHinkley(delta=0.004, threshold=10.0)
        self.auc_history: list[float] = []
        self.auc_floor_sigma = auc_floor_sigma
        self.state = MonitorState()

    def observe_week(self, week: int, X, y, scores) -> list[Alert]:
        new: list[Alert] = []

        # 1. covariate drift
        report = feature_drift_report(self.ref_X, X, self.names)
        alarms = [d for d in report if d.severity == "ALARM"]
        watches = [d for d in report if d.severity == "WATCH"]
        if alarms:
            top = ", ".join(f"{d.feature} (PSI {d.psi:.3f})" for d in alarms[:3])
            new.append(Alert(week, "feature_drift", "ALARM",
                             f"{len(alarms)} features drifted: {top}"))
        elif watches:
            new.append(Alert(week, "feature_drift", "WATCH",
                             f"{len(watches)} features in watch band: "
                             + ", ".join(d.feature for d in watches[:3])))

        # 2. prediction drift (label-free)
        p = psi(self.ref_scores, scores)
        if p >= 0.25:
            new.append(Alert(week, "prediction_drift", "ALARM",
                             f"score PSI {p:.3f}"))
        elif p >= 0.10:
            new.append(Alert(week, "prediction_drift", "WATCH",
                             f"score PSI {p:.3f}"))

        # 3. performance drift once labels land
        auc = roc_auc_score(y, scores)
        brier = brier_score_loss(y, scores)
        self.auc_history.append(auc)
        if len(self.auc_history) >= 4:
            hist = np.array(self.auc_history[:-1])
            lo = hist.mean() - self.auc_floor_sigma * (hist.std() + 1e-6)
            if auc < min(lo, self.ref_auc - 0.03):
                new.append(Alert(week, "performance_drift", "ALARM",
                                 f"ROC-AUC {auc:.4f} below control limit {lo:.4f} "
                                 f"(reference {self.ref_auc:.4f})"))

        # 4. concept drift on the per-record error stream
        err = np.abs(y - scores)
        conc = False
        for e in err:
            conc |= self.adwin.update(float(e))
            conc |= self.ph.update(float(e))
        if conc:
            new.append(Alert(week, "concept_drift", "ALARM",
                             "ADWIN/Page-Hinkley change point on the error stream"))

        self.state.alerts.extend(new)
        return new

    def should_retrain(self, week: int, window: int = 2) -> tuple[bool, str]:
        """Retrain policy: performance OR concept drift alarms immediately;
        covariate drift alone must persist for two consecutive weeks (drift
        without harm is not a reason to burn a training run)."""
        recent = [a for a in self.state.alerts if a.week > week - window]
        if any(a.kind in ("performance_drift", "concept_drift")
               and a.severity == "ALARM" for a in recent):
            return True, "performance/concept drift alarm"
        weeks = {a.week for a in recent
                 if a.kind == "feature_drift" and a.severity == "ALARM"}
        if len(weeks) >= window:
            return True, f"covariate drift alarm sustained for {len(weeks)} weeks"
        return False, "within tolerance"
