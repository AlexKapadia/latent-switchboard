# EventJepa: Lean proofs

Lean 4 proofs of the small mathematical claims the paper relies on.

Lean verifies these lemmas. It does not verify the Python code or any empirical result.

## Pinned versions

- Lean: `leanprover/lean4:v4.37.1` (`lean-toolchain`)
- Mathlib: tag `v4.37.1` (`lakefile.toml`), exact commit in `lake-manifest.json`

## Build

Needs `elan` on the PATH. From the repository root:

```bash
cd lean
lake exe cache get   # downloads prebuilt Mathlib, several GB; first time only
cd ..
bash lean/check.sh
```

Do not run `lake update`: it can change the pinned dependencies.

`check.sh` runs `lake build`, looks for `sorry` and `admit`, checks that every theorem is listed in `AxiomCheck.lean`, and fails if any theorem uses an axiom other than `propext`, `Classical.choice` or `Quot.sound`.

`STATEMENTS.md` lists every theorem with its LaTeX statement.
