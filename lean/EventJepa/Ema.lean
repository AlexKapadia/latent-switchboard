import Mathlib

/-! # Statement 4: the EMA update is a convex combination -/

namespace EventJepa

/-- One EMA update of a weight vector: `θ' = τ θ + (1 - τ) φ`. -/
def ema {m : ℕ} (τ : ℝ) (θ φ : Fin m → ℝ) : Fin m → ℝ :=
  τ • θ + (1 - τ) • φ

/-- Target weights after `T` updates from `θ₀`, with online weights `φ 0, φ 1, …`. -/
def emaIter {m : ℕ} (τ : ℝ) (θ₀ : Fin m → ℝ) (φ : ℕ → Fin m → ℝ) : ℕ → Fin m → ℝ
  | 0 => θ₀
  | T + 1 => ema τ (emaIter τ θ₀ φ T) (φ T)

/-- (a) The update lies in the segment between `θ` and `φ`. -/
theorem ema_mem_segment {m : ℕ} {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) (θ φ : Fin m → ℝ) :
    ema τ θ φ ∈ segment ℝ θ φ :=
  ⟨τ, 1 - τ, h0, sub_nonneg.mpr h1, by ring, rfl⟩

/-- (a) Coordinatewise, the update lies between the minimum and the maximum. -/
theorem ema_coord_bounds {m : ℕ} {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) (θ φ : Fin m → ℝ)
    (j : Fin m) :
    min (θ j) (φ j) ≤ ema τ θ φ j ∧ ema τ θ φ j ≤ max (θ j) (φ j) := by
  have h2 : 0 ≤ 1 - τ := sub_nonneg.mpr h1
  simp only [ema, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left (min_le_left (θ j) (φ j)) h0,
      mul_le_mul_of_nonneg_left (min_le_right (θ j) (φ j)) h2]
  · nlinarith [mul_le_mul_of_nonneg_left (le_max_left (θ j) (φ j)) h0,
      mul_le_mul_of_nonneg_left (le_max_right (θ j) (φ j)) h2]

/-- (b) `τ = 1` leaves the target weights unchanged. -/
theorem ema_one {m : ℕ} (θ φ : Fin m → ℝ) : ema 1 θ φ = θ := by
  simp [ema]

/-- (b) `τ = 0` copies the online weights. -/
theorem ema_zero {m : ℕ} (θ φ : Fin m → ℝ) : ema 0 θ φ = φ := by
  simp [ema]

/-- (c) The unrolled form:
`θ_T = τ^T θ₀ + (1 - τ) ∑_{k < T} τ^(T-1-k) φ_k`. It holds for every real `τ`. -/
theorem emaIter_unrolled {m : ℕ} (τ : ℝ) (θ₀ : Fin m → ℝ) (φ : ℕ → Fin m → ℝ) (T : ℕ) :
    emaIter τ θ₀ φ T =
      τ ^ T • θ₀ + (1 - τ) • ∑ k ∈ Finset.range T, τ ^ (T - 1 - k) • φ k := by
  induction T with
  | zero => simp [emaIter]
  | succ T ih =>
    have hs : ∑ k ∈ Finset.range T, τ ^ (T + 1 - 1 - k) • φ k
        = τ • ∑ k ∈ Finset.range T, τ ^ (T - 1 - k) • φ k := by
      rw [Finset.smul_sum]
      refine Finset.sum_congr rfl fun k hk => ?_
      have hk' : T + 1 - 1 - k = (T - 1 - k) + 1 := by
        have := Finset.mem_range.mp hk
        omega
      rw [hk', pow_succ', mul_smul]
    rw [emaIter, ih, ema, Finset.sum_range_succ, hs]
    simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_smul]
    rw [pow_succ']
    module

/-- (c) The coefficients of the unrolled form are non-negative. -/
theorem ema_coeff_nonneg {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) (T : ℕ) :
    0 ≤ τ ^ T ∧ ∀ k < T, 0 ≤ (1 - τ) * τ ^ (T - 1 - k) :=
  ⟨pow_nonneg h0 _, fun _ _ => mul_nonneg (sub_nonneg.mpr h1) (pow_nonneg h0 _)⟩

/-- (c) The coefficients of the unrolled form sum to one. -/
theorem ema_coeff_sum (τ : ℝ) (T : ℕ) :
    τ ^ T + ∑ k ∈ Finset.range T, (1 - τ) * τ ^ (T - 1 - k) = 1 := by
  rw [← Finset.mul_sum, Finset.sum_range_reflect (fun k => τ ^ k) T, mul_neg_geom_sum]
  ring

end EventJepa
