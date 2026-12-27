import Mathlib

/-! # Statement 1: collapse is a global minimiser of the unregularised loss -/

namespace EventJepa

/-- Mean squared prediction loss over `n` transitions `(x i, a i, x' i)`:
`L = (1/n) ∑ i, ‖g (f (x i)) (a i) - f (x' i)‖²`, with the Euclidean norm on `ℝ^d`. -/
noncomputable def predLoss {X A : Type*} {n d : ℕ}
    (f : X → EuclideanSpace ℝ (Fin d))
    (g : EuclideanSpace ℝ (Fin d) → A → EuclideanSpace ℝ (Fin d))
    (x : Fin n → X) (a : Fin n → A) (x' : Fin n → X) : ℝ :=
  (1 / (n : ℝ)) * ∑ i, ‖g (f (x i)) (a i) - f (x' i)‖ ^ 2

/-- (a) The loss is non-negative for every encoder and predictor. -/
theorem predLoss_nonneg {X A : Type*} {n d : ℕ}
    (f : X → EuclideanSpace ℝ (Fin d))
    (g : EuclideanSpace ℝ (Fin d) → A → EuclideanSpace ℝ (Fin d))
    (x : Fin n → X) (a : Fin n → A) (x' : Fin n → X) :
    0 ≤ predLoss f g x a x' := by
  unfold predLoss
  positivity

/-- (b) A constant encoder `f ≡ c`, with a predictor fixing `c`, has zero loss. -/
theorem predLoss_const_eq_zero {X A : Type*} {n d : ℕ}
    (c : EuclideanSpace ℝ (Fin d))
    (g : EuclideanSpace ℝ (Fin d) → A → EuclideanSpace ℝ (Fin d))
    (hg : ∀ a, g c a = c)
    (x : Fin n → X) (a : Fin n → A) (x' : Fin n → X) :
    predLoss (fun _ => c) g x a x' = 0 := by
  simp [predLoss, hg]

/-- Hence the collapsed pair attains the global minimum over all encoders and predictors. -/
theorem predLoss_const_le {X A : Type*} {n d : ℕ}
    (c : EuclideanSpace ℝ (Fin d))
    (g : EuclideanSpace ℝ (Fin d) → A → EuclideanSpace ℝ (Fin d))
    (hg : ∀ a, g c a = c)
    (x : Fin n → X) (a : Fin n → A) (x' : Fin n → X)
    (f₂ : X → EuclideanSpace ℝ (Fin d))
    (g₂ : EuclideanSpace ℝ (Fin d) → A → EuclideanSpace ℝ (Fin d)) :
    predLoss (fun _ => c) g x a x' ≤ predLoss f₂ g₂ x a x' := by
  rw [predLoss_const_eq_zero c g hg]
  exact predLoss_nonneg f₂ g₂ x a x'

end EventJepa
