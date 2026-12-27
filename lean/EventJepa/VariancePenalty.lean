import Mathlib

/-! # Statement 2: the variance penalty -/

namespace EventJepa

/-- `v(s) = (1/d) ∑ j, max(0, 1 - s j)`. -/
noncomputable def varPenalty {d : ℕ} (s : Fin d → ℝ) : ℝ :=
  (1 / (d : ℝ)) * ∑ j, max 0 (1 - s j)

theorem varPenalty_nonneg {d : ℕ} (s : Fin d → ℝ) : 0 ≤ varPenalty s :=
  mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => le_max_left _ _)

theorem varPenalty_eq_zero_iff {d : ℕ} (hd : 0 < d) (s : Fin d → ℝ) :
    varPenalty s = 0 ↔ ∀ j, 1 ≤ s j := by
  have h : (1 / (d : ℝ)) ≠ 0 := by positivity
  rw [varPenalty, mul_eq_zero, or_iff_right h,
    Finset.sum_eq_zero_iff_of_nonneg fun _ _ => le_max_left _ _]
  simp

/-- Corollary for `s j = √(σ²_j + ε)`, where `v j` stands for the variance `σ²_j`:
the penalty is non-negative, and zero exactly when every `σ²_j + ε ≥ 1`. -/
theorem varPenalty_sqrt {d : ℕ} (hd : 0 < d) (v : Fin d → ℝ) (ε : ℝ)
    (_hv : ∀ j, 0 ≤ v j) (_hε : 0 ≤ ε) :
    0 ≤ varPenalty (fun j => √(v j + ε)) ∧
      (varPenalty (fun j => √(v j + ε)) = 0 ↔ ∀ j, 1 ≤ v j + ε) := by
  refine ⟨varPenalty_nonneg _, ?_⟩
  rw [varPenalty_eq_zero_iff hd]
  simp only [Real.one_le_sqrt]

end EventJepa
