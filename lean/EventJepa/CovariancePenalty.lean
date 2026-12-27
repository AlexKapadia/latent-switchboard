import Mathlib

/-! # Statement 3: the covariance penalty -/

namespace EventJepa

/-- `c(C) = (1/d) ∑_{i ≠ j} (C i j)²`, summed over ordered pairs. -/
noncomputable def covPenalty {d : ℕ} (C : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  (1 / (d : ℝ)) * ∑ q : Fin d × Fin d with q.1 ≠ q.2, C q.1 q.2 ^ 2

theorem covPenalty_nonneg {d : ℕ} (C : Matrix (Fin d) (Fin d) ℝ) : 0 ≤ covPenalty C := by
  unfold covPenalty
  positivity

theorem covPenalty_eq_zero_iff {d : ℕ} (hd : 0 < d) (C : Matrix (Fin d) (Fin d) ℝ) :
    covPenalty C = 0 ↔ ∀ i j, i ≠ j → C i j = 0 := by
  have h : (1 / (d : ℝ)) ≠ 0 := by positivity
  rw [covPenalty, mul_eq_zero, or_iff_right h,
    Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _]
  simp

end EventJepa
