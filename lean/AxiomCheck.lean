import EventJepa

/-! Run by `check.sh`. Prints the axioms used by every main theorem. -/

#print axioms EventJepa.predLoss_nonneg
#print axioms EventJepa.predLoss_const_eq_zero
#print axioms EventJepa.predLoss_const_le
#print axioms EventJepa.varPenalty_nonneg
#print axioms EventJepa.varPenalty_eq_zero_iff
#print axioms EventJepa.varPenalty_sqrt
#print axioms EventJepa.covPenalty_nonneg
#print axioms EventJepa.covPenalty_eq_zero_iff
#print axioms EventJepa.ema_mem_segment
#print axioms EventJepa.ema_coord_bounds
#print axioms EventJepa.ema_one
#print axioms EventJepa.ema_zero
#print axioms EventJepa.emaIter_unrolled
#print axioms EventJepa.ema_coeff_nonneg
#print axioms EventJepa.ema_coeff_sum
#print axioms EventJepa.auc_comp_strictMono
#print axioms EventJepa.auc_mem_Icc
#print axioms EventJepa.speedup_eq_time_ratio
#print axioms EventJepa.speedup_le
#print axioms EventJepa.speedup_mono
#print axioms EventJepa.speedup_tenth
#print axioms EventJepa.participationRatio_bounds
