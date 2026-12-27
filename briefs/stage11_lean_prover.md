# Brief for the Lean prover (Stage 11)

You are the Lean prover on a research project. You work alone and share no context with anyone. The manager will rerun your build and a second agent will check that each formal statement says what the paper says, so state things plainly and report honestly.

## Goal

A Lean 4 project with Mathlib in `lean/` that proves the small mathematical claims our paper relies on. `lake build` passes with no `sorry` and no axioms beyond Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`).

Scope, stated honestly: Lean verifies these lemmas. It does not verify the Python code or any empirical result.

## Context

The paper studies a small transformer trained with a Joint-Embedding Predictive Architecture (JEPA) objective. An online encoder f and a predictor g are trained so that g(f(x_t), a_t) matches the embedding of the next state from a target encoder, whose weights are an exponential moving average (EMA) of the online weights. A variance penalty and a covariance penalty discourage collapse (all embeddings equal). Models are scored by AUC. A "ceiling check" bounds the speed-up available from removing the routing step of a multi-agent system.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path).
- `elan`, `lake` and `lean` are on the PATH (installed with Homebrew). No toolchain may be installed yet; elan will fetch one.
- You own everything under `lean/` and nothing else. Do not touch the Makefile or any other file. Do not run git commands that change the outer repository. Lake's own fetching of Mathlib into `lean/.lake/` is fine. If `lake init` or `lake new` creates a nested `lean/.git`, remove that nested folder only.

## Setup

- Mathlib as a dependency, pinned to a specific release tag or commit, with `lean-toolchain` matching what that Mathlib needs. Commit-ready `lakefile` and `lake-manifest.json`.
- Fetch the prebuilt Mathlib cache with `lake exe cache get` (a multi-gigabyte download is expected and allowed). Do not compile Mathlib from source.
- Library name `EventJepa`, one file per topic under `lean/EventJepa/`.

## Statements to prove

Use real numbers and finite index types (`Fin d`, `Finset`). Prefer simple, readable statements over generality. Where a choice of formalisation is needed, choose the one closest to the informal statement and record the choice.

1. **Collapse is a global minimiser of the unregularised loss.** The prediction loss is L = (1/n) Σ_i ‖g(f(x_i), a_i) − f(x'_i)‖², a mean of squared Euclidean distances over n ≥ 1 transitions (x_i, a_i, x'_i). Prove (a) L ≥ 0 for every f and g; (b) for a constant encoder f ≡ c and any predictor with g(c, a) = c for all a, L = 0. So a constant encoder attains the minimum when there is no regulariser.
2. **Variance penalty.** For s ∈ ℝ^d (the per-dimension standard deviations, d ≥ 1), v(s) = (1/d) Σ_j max(0, 1 − s_j). Prove v(s) ≥ 0, and v(s) = 0 if and only if s_j ≥ 1 for every j. Also state the corollary for s_j = √(σ²_j + ε) with σ²_j ≥ 0 and ε ≥ 0.
3. **Covariance penalty.** For a d×d real matrix C, c(C) = (1/d) Σ_{i≠j} C_ij². Prove c(C) ≥ 0, and c(C) = 0 if and only if every off-diagonal entry is zero.
4. **EMA is a convex combination.** For τ ∈ [0, 1], θ' = τ θ + (1 − τ) φ. Prove (a) θ' lies in the segment between θ and φ (coordinatewise between min and max); (b) τ = 1 gives θ' = θ and τ = 0 gives θ' = φ; (c) the unrolled form: after T updates with online weights φ_0, …, φ_{T−1}, θ_T = τ^T θ_0 + (1 − τ) Σ_{k<T} τ^{T−1−k} φ_k, and the coefficients τ^T and (1 − τ) τ^{T−1−k} are non-negative and sum to 1.
5. **AUC is invariant to strictly increasing transforms.** For finite families of positive scores p_i (i ∈ P) and negative scores n_j (j ∈ N), both non-empty, AUC = (1/(|P||N|)) Σ_{i,j} [1(p_i > n_j) + ½·1(p_i = n_j)]. Prove that for every strictly increasing h : ℝ → ℝ, the AUC of (h∘p, h∘n) equals the AUC of (p, n). Also prove 0 ≤ AUC ≤ 1.
6. **Speed-up bound for the ceiling check.** A task takes time T > 0, of which a share p ∈ [0, 1) is routing. If routing is made k ≥ 1 times faster and nothing else changes, the new time is T((1 − p) + p/k) and the speed-up is S(k) = 1/((1 − p) + p/k). Prove S(k) ≤ 1/(1 − p) for all k ≥ 1, that S is non-decreasing in k, and the worked instance: p = 1/10 gives the bound 10/9.
7. **Participation ratio bounds.** For eigenvalues λ_1, …, λ_d ≥ 0, not all zero, PR = (Σ λ_j)² / Σ λ_j². Prove 1 ≤ PR ≤ d.

If one statement proves hard, finish the others first, then return to it. Do not weaken a statement silently: if you must change one, say exactly how and why.

## Checks

- `lean/check.sh`: runs `lake build`, fails if any `sorry` or `admit` appears in `lean/EventJepa/`, and runs a Lean file that calls `#print axioms` on every main theorem and fails if anything other than `propext`, `Classical.choice`, `Quot.sound` appears. It must exit non-zero on any failure.
- `lean/STATEMENTS.md`: for each theorem, its Lean name, the file, the informal statement, the exact statement in LaTeX (so the paper can copy it), and any formalisation choice made. This file is what the paper's equations will be checked against.
- `lean/README.md`: how to build, the pinned versions, and the scope sentence above.

## Definition of done

`bash lean/check.sh` exits 0 from a state where `lean/.lake/` already holds the Mathlib cache.

## Report back (at most 400 words)

Pinned Lean and Mathlib versions; download size; build time; the list of theorem names with one line each; the `#print axioms` output; every statement you changed or could not prove and why; anything you are unsure about.
