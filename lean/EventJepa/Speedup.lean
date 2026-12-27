import Mathlib

/-! # Statement 6: the speed-up bound for the ceiling check -/

namespace EventJepa

/-- Time of a task of original time `T` with routing share `p`, once routing is
`k` times faster and nothing else changes. -/
noncomputable def newTime (T p k : ℝ) : ℝ := T * ((1 - p) + p / k)

/-- `S(k) = 1 / ((1 - p) + p / k)`. -/
noncomputable def speedup (p k : ℝ) : ℝ := 1 / ((1 - p) + p / k)

/-- The speed-up is the old time divided by the new time. -/
theorem speedup_eq_time_ratio {T : ℝ} (hT : 0 < T) (p k : ℝ) :
    T / newTime T p k = speedup p k := by
  rw [newTime, speedup, div_mul_eq_div_div, div_self hT.ne']

theorem speedup_le {p k : ℝ} (hp0 : 0 ≤ p) (hp1 : p < 1) (hk : 1 ≤ k) :
    speedup p k ≤ 1 / (1 - p) := by
  have hk0 : 0 < k := by linarith
  have h : 0 ≤ p / k := by positivity
  exact one_div_le_one_div_of_le (by linarith) (by linarith)

theorem speedup_mono {p k₁ k₂ : ℝ} (hp0 : 0 ≤ p) (hp1 : p < 1) (hk : 1 ≤ k₁) (h12 : k₁ ≤ k₂) :
    speedup p k₁ ≤ speedup p k₂ := by
  have hk1 : 0 < k₁ := by linarith
  have hk2 : 0 < k₂ := by linarith
  have h : 0 ≤ p / k₂ := by positivity
  have h' : p / k₂ ≤ p / k₁ := div_le_div_of_nonneg_left hp0 hk1 h12
  exact one_div_le_one_div_of_le (by linarith) (by linarith)

/-- Worked instance: a routing share of `1/10` gives the bound `10/9`. -/
theorem speedup_tenth :
    1 / (1 - (1 / 10 : ℝ)) = 10 / 9 ∧ ∀ k : ℝ, 1 ≤ k → speedup (1 / 10) k ≤ 10 / 9 := by
  have h : 1 / (1 - (1 / 10 : ℝ)) = 10 / 9 := by norm_num
  exact ⟨h, fun k hk => h ▸ speedup_le (by norm_num) (by norm_num) hk⟩

end EventJepa
