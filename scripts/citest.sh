#!/usr/bin/env bash
# Runs the root package's tests as one process per CPU, each with every nth
# test, then the other packages. Few tests call t.Parallel, so one process
# would leave most CPUs idle.
#
# Usage: scripts/citest.sh [build flags, such as -race]
# Env: SHARDS (default the number of CPUs).
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
shards=${SHARDS:-$(getconf _NPROCESSORS_ONLN)}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

go test "$@" -c -o "$out/root.test" .
"$out/root.test" -test.list '^(Test|Fuzz|Example)' >"$out/tests"
test -s "$out/tests"

pids=()
for ((i = 0; i < shards; i++)); do
	run=$(awk -v n="$shards" -v i="$i" 'NR % n == i { printf "%s%s", sep, $0; sep = "|" }' "$out/tests")
	[ -n "$run" ] || continue
	"$out/root.test" -test.run "^($run)\$" -test.v -test.timeout 40m >"$out/$i.log" 2>&1 &
	pids+=("$!:$i")
done

status=0
for p in "${pids[@]}"; do
	i=${p#*:}
	if wait "${p%%:*}"; then
		echo "shard $i: ok"
	else
		echo "shard $i: FAIL"
		grep -E '^(--- FAIL|panic:|fatal error:|WARNING: DATA RACE)' "$out/$i.log" || true
		echo "::group::shard $i log"
		cat "$out/$i.log"
		echo "::endgroup::"
		status=1
	fi
done
echo "slowest tests:"
cat "$out"/*.log | sed -n 's/^--- [A-Z]*: \([^ ]*\) (\([0-9.]*\)s)$/\2 \1/p' | sort -rn | awk 'NR <= 15 { print } END { print NR " of the listed tests reported" }'
wc -l <"$out/tests" | awk '{ print $1 " listed" }'

root=$(go list .)
others=$(go list ./... | grep -vxF "$root" || true)
# shellcheck disable=SC2086
[ -z "$others" ] || go test "$@" $others || status=1
exit $status
