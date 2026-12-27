import Mathlib

/-! # Statement 7: participation ratio bounds -/

namespace EventJepa

/-- `PR = (∑ j, l j)² / ∑ j, (l j)²`. -/
noncomputable def participationRatio {d : ℕ} (l : Fin d → ℝ) : ℝ :=
  (∑ j, l j) ^ 2 / ∑ j, l j ^ 2

theorem participationRatio_bounds {d : ℕ} (l : Fin d → ℝ)
    (hl : ∀ j, 0 ≤ l j) (hne : ∃ j, l j ≠ 0) :
    1 ≤ participationRatio l ∧ participationRatio l ≤ d := by
  obtain ⟨j₀, hj₀⟩ := hne
  have hpos : 0 < ∑ j, l j ^ 2 :=
    Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨j₀, Finset.mem_univ _, by positivity⟩
  constructor
  · rw [participationRatio, le_div_iff₀ hpos, one_mul]
    exact Finset.sum_sq_le_sq_sum_of_nonneg fun j _ => hl j
  · rw [participationRatio, div_le_iff₀ hpos]
    simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := l)

end EventJepa
