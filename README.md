# Production Drift Monitoring & Automated Retraining

A monitoring service that watches a deployed model for 14 simulated weeks,
detects a drift event, and decides *whether* retraining is actually warranted.

## Detectors implemented from first principles
| Signal | Method | Why it is needed |
|---|---|---|
| Covariate drift | **PSI**, KL divergence, **Jensen-Shannon**, KS 2-sample, Chi-square | fires early, no labels required |
| Prediction drift | PSI on the score distribution | label-free, catches silent failure |
| Performance drift | rolling ROC-AUC / Brier on a **3σ control chart** | ground truth, but labels arrive late |
| Concept drift | **ADWIN** adaptive windowing + **Page-Hinkley** change-point test | catches P(y\|x) change when P(x) looks fine |

ADWIN's cut search is vectorised with prefix sums and amortised, turning an
O(n²) per-record scan into a bounded O(n/k) check.

## Retrain policy
Not every drift is worth a training run. Performance or concept-drift alarms
trigger immediately; **covariate drift alone must persist two consecutive weeks**.
A 3-week cooldown prevents thrashing, and every challenger is validated on current
traffic before it is allowed to replace the incumbent.

## Result
```
weeks 1-6    no alerts                      <- zero false alarms before drift
week  7      drift injected -> ALARM same week   (detection lag: 0 weeks)
week  7      retrain attempted -> REJECTED  (0.7198 -> 0.7206, gain < +0.005)
week 10      retrain attempted -> PROMOTED  (0.6993 -> 0.7259, +0.0266)
weeks 11-14  alerts cease, AUC recovered to ~0.73
```
Top drifted feature correctly identified: `payment_failures_90d`
(PSI 0.552, KS p = 2.7e-220).

KS thresholds are deliberately tightened to 1e-3 / 1e-6 — at n > 1000 the
textbook p < 0.05 flags sampling noise as drift several times a month.

## Run
```
python main.py
```
