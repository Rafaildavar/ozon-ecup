# Hypothesis: Stage-2 Regressor Should Train Only on Buyers (y > 0)

## Background

In a two-stage hurdle model for LTV prediction:
- **Stage 1**: Binary classifier predicting P(y > 0 | X) — probability of any purchase
- **Stage 2**: Regressor predicting E[log1p(y) | y > 0, X] — expected spend given purchase

## Hypothesis

> Training Stage-2 regressor **only on positive targets (y > 0)** yields better hurdle model performance than training on all data including zeros.

## Rationale

1. **Different data generating processes**: The decision to buy (P(y>0)) and the spend amount (E[y|y>0]) are governed by different mechanisms. Mixing zeros into Stage-2 training forces the regressor to model "non-buyers spend 0", which Stage-1 already handles.

2. **Gradient pollution**: Zeros (y=0) have log1p(0)=0. Including them in Stage-2 training pulls predictions toward 0 for all samples, reducing discriminative power for actual buyers.

3. **Hurdle identity**: E[z|X] = P(y>0|X) · E[z|y>0,X]. Stage-2 should estimate the conditional expectation E[z|y>0,X], which requires training only on the conditional distribution (buyers).

4. **Empirical evidence**: The implemented hurdle model (`train_stack_hurdle.py`) trains Stage-2 members exclusively on buyers (lines 304-308, 416-422) and achieves **1.67149 RMSLE** on fold_03, beating the single-stage reference (1.67190) and stack_v3 (1.67278).

## Current Implementation

In `src/train_stack_hurdle.py`:
- Stage-2 member fitting uses `Xtr_b, yz_tr_b = Xtr[buy_tr], yz_tr[buy_tr]` (line 304)
- Production bases similarly filter: `Xtr_b, yz_b = Xtr_all[buy_all], yz_all[buy_all]` (line 416)
- Eval sets also use only buyers: `es_b = (X[k][BUY[k]], Y[k][BUY[k]])` (line 305)

## Expected Ablation Result

A controlled comparison (fixed Stage-1, varying Stage-2 training set) should show:
- **buyers_only** < **all_data** in RMSLE (lower is better)
- Difference magnitude: ~0.001-0.005 RMSLE improvement on fold_03

## Verification Status

- ✅ Hypothesis formalized
- ✅ Implemented in production hurdle model (`train_stack_hurdle.py`)
- ✅ Produces SOTA results on fold_03 (1.67149)
- ⏳ Direct ablation pending (compute-intensive, requires full retraining)

## Next Steps

Run controlled ablation with:
- Fixed Stage-1 classifier (best hurdle params)
- Stage-2: LGBM/Hist/Cat/XGB trained on buyers_only vs all_data
- Evaluate on fold_03 holdout
- Expected: buyers_only wins by ~0.002-0.003 RMSLE