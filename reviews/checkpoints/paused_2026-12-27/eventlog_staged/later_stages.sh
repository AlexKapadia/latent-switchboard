#!/bin/bash
# after the search: install the staged runner, record code hashes, reproduction check, selection, seeds, diagnostics, tables
cd "/Users/kapadia/dev/JEPA Multi Agent Orchestration " || exit 1
D=runs/dev_eventlog; W=$D/staged
while pgrep -f 'run_eventlog.py search' >/dev/null; do sleep 20; done
grep -q '^finished in .* 0 failed' $D/search.log || { echo "search did not finish cleanly"; tail -5 $D/search.log; exit 1; }
cp $W/run_eventlog.py scripts/run_eventlog.py.swap && mv scripts/run_eventlog.py.swap scripts/run_eventlog.py
{ date; shasum -a 256 src/eventjepa/*.py scripts/run_eventlog.py configs/eventlog/protocol.yaml configs/eventlog/search/*.yaml; } > $D/code_after_search.txt
R="uv run python scripts/run_eventlog.py"
$R verify > $D/verify.log 2>&1 || { echo "reproduction check failed"; tail -6 $D/verify.log; exit 1; }
$R select > $D/select.log 2>&1 || { echo "select failed"; tail -5 $D/select.log; exit 1; }
$R final > $D/final.log 2>&1; $R length > $D/length.log 2>&1; $R tables; echo "final and diagnostics done"
