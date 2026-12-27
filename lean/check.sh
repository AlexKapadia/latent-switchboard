#!/usr/bin/env bash
# Builds the proofs, then checks for unfinished proofs and unexpected axioms.
# Exits non-zero on any failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "== lake build"
lake build

echo "== sorry / admit"
status=0
grep -rnwE --include='*.lean' 'sorry|admit' EventJepa EventJepa.lean || status=$?
case "$status" in
  0) echo "FAIL: sorry or admit found"; exit 1 ;;
  1) echo "none" ;;
  *) echo "FAIL: grep error"; exit 1 ;;
esac

echo "== every theorem is listed in AxiomCheck.lean"
declared=$(grep -rhoE --include='*.lean' '(theorem|lemma) +[^ :({]+' EventJepa | awk '{print $2}' | sort)
listed=$(sed -n 's/^#print axioms EventJepa\.//p' AxiomCheck.lean | sort)
if [ -z "$declared" ] || [ "$declared" != "$listed" ]; then
  echo "FAIL: AxiomCheck.lean does not match the theorems declared"
  diff <(echo "$declared") <(echo "$listed") || true
  exit 1
fi
echo "$(echo "$declared" | wc -l | tr -d ' ') theorems"

echo "== #print axioms"
out=$(lake env lean AxiomCheck.lean) || { echo "$out"; echo "FAIL: AxiomCheck.lean"; exit 1; }
echo "$out"
# Join wrapped lines, then check one report per theorem and the axiom names.
flat=$(echo "$out" | tr '\n' ' ')
reports=$(echo "$flat" | grep -oE "depends on axioms:|does not depend on any axioms" | wc -l | tr -d ' ')
expected=$(echo "$listed" | wc -l | tr -d ' ')
if [ "$reports" != "$expected" ]; then
  echo "FAIL: $reports axiom reports for $expected theorems"; exit 1
fi
bad=$(echo "$flat" | awk '{
  while (match($0, /axioms: \[[^]]*\]/)) {
    names = substr($0, RSTART + 9, RLENGTH - 10); $0 = substr($0, RSTART + RLENGTH)
    n = split(names, a, /[ ,]+/)
    for (i = 1; i <= n; i++)
      if (a[i] != "" && a[i] != "propext" && a[i] != "Classical.choice" && a[i] != "Quot.sound") print a[i]
  }
}')
if [ -n "$bad" ]; then
  echo "FAIL: unexpected axioms:"; echo "$bad"; exit 1
fi
echo "OK"
