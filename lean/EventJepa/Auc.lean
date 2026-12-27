import Mathlib

/-! # Statement 5: AUC is invariant to strictly increasing transforms -/

namespace EventJepa

/-- `AUC = (1/(|P||N|)) ∑_{i,j} [1(p i > n j) + ½ 1(p i = n j)]`. -/
noncomputable def auc {P N : Type*} [Fintype P] [Fintype N] (p : P → ℝ) (n : N → ℝ) : ℝ :=
  (1 / ((Fintype.card P : ℝ) * (Fintype.card N : ℝ))) *
    ∑ i, ∑ j, ((if p i > n j then (1 : ℝ) else 0) + 1 / 2 * (if p i = n j then (1 : ℝ) else 0))

theorem auc_comp_strictMono {P N : Type*} [Fintype P] [Fintype N]
    (p : P → ℝ) (n : N → ℝ) {h : ℝ → ℝ} (hh : StrictMono h) :
    auc (h ∘ p) (h ∘ n) = auc p n := by
  simp only [auc, Function.comp_apply, gt_iff_lt, hh.lt_iff_lt, hh.injective.eq_iff]

theorem auc_mem_Icc {P N : Type*} [Fintype P] [Fintype N] [Nonempty P] [Nonempty N]
    (p : P → ℝ) (n : N → ℝ) : 0 ≤ auc p n ∧ auc p n ≤ 1 := by
  have hP : (0 : ℝ) < Fintype.card P := by exact_mod_cast Fintype.card_pos
  have hN : (0 : ℝ) < Fintype.card N := by exact_mod_cast Fintype.card_pos
  constructor
  · unfold auc
    positivity
  · have hterm : ∀ i j, ((if p i > n j then (1 : ℝ) else 0)
        + 1 / 2 * (if p i = n j then (1 : ℝ) else 0)) ≤ 1 := by
      intro i j
      split_ifs with h1 h2
      · exact absurd h2 (ne_of_gt h1)
      all_goals norm_num
    have hsum : ∑ i, ∑ j, ((if p i > n j then (1 : ℝ) else 0)
        + 1 / 2 * (if p i = n j then (1 : ℝ) else 0))
        ≤ (Fintype.card P : ℝ) * (Fintype.card N : ℝ) := by
      calc _ ≤ ∑ _i : P, ∑ _j : N, (1 : ℝ) :=
            Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hterm i j
        _ = _ := by simp
    rw [auc, one_div, inv_mul_le_iff₀ (mul_pos hP hN), mul_one]
    exact hsum

end EventJepa
