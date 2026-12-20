#!/usr/bin/env bash
# Run every Maxima derivation and fail if any of them did not complete.
#
# `maxima -b` exits 0 even when the batch aborts on a parse error, and exits 0 after an
# interactive question hits EOF -- it also still echoes the batch filename on the way out.
# So neither the exit code nor the last line is a check; the output is. Before this runner
# existed, three derivations had been dead since their first commit.
#
# A derivation that runs to the end can still print a failed check: "(FAIL)", "(INVALID)" or
# "(NOT CONCAVE)". Maxima echoes each batch line, so the source's own `else "(FAIL)"` is in the
# output too; a verdict is the marker not inside quotes.
#
# A derivation that runs out of time is a failure, not a pass: its output holds no marker. SBCL
# can sit in a long simplification without acting on SIGTERM, so `timeout` follows it with
# SIGKILL. RUN_ALL_TIMEOUT sets the seconds a derivation may take.
set -uo pipefail

cd "$(dirname "$0")/.."
outdir="${1:-$(mktemp -d)}"
mkdir -p "$outdir"

limit="${RUN_ALL_TIMEOUT:-900}"
broken='incorrect syntax|-- an error\.|Lisp error|^MAXIMA>|(^|[^"])\((FAIL|INVALID|NOT CONCAVE)\)'
fail=0
total=0

for f in validation/*.mac; do
  total=$((total + 1))
  name=$(basename "$f" .mac)
  timeout -k 30 "$limit" maxima --very-quiet -b "$f" >"$outdir/$name.out" 2>&1
  status=$?
  if ((status == 124 || status == 137)); then
    fail=$((fail + 1))
    echo "FAIL $f: did not finish within ${limit} s"
    tail -n 3 "$outdir/$name.out" | sed 's/^/       /'
  elif grep -qE "$broken" "$outdir/$name.out"; then
    fail=$((fail + 1))
    echo "FAIL $f"
    # -B4: the marker line alone says only "-- an error.", which is not diagnosable from a CI log.
    grep -nE -B4 "$broken" "$outdir/$name.out" | head -15 | sed 's/^/       /'
  fi
done

echo "-----------------------------------------------------"
echo "$((total - fail))/$total complete    (output in $outdir)"
exit $((fail > 0))
