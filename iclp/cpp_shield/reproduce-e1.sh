#!/bin/sh
set -eu

cd "$(dirname "$0")"
source_dir=$PWD
mode=${1:-}
if [ "$#" -ne 1 ] || { [ "$mode" != standard ] && [ "$mode" != tsan ]; }; then
    printf 'Usage: sh %s standard|tsan\n' "$0" >&2
    exit 2
fi

mkdir -p .build ../referat
build=$(mktemp -d "$source_dir/.build/$mode.XXXXXX")
evidence=$(mktemp -d "$source_dir/../referat/e1-$mode.XXXXXX")
printf 'Build: %s\nLoguri: %s\n' "$build" "$evidence"
mkdir -p "$build/tmp" "$build/module-cache"
export TMPDIR="$build/tmp"
export CLANG_MODULE_CACHE_PATH="$build/module-cache"
export TSAN_OPTIONS=halt_on_error=1:exitcode=66:log_path=stderr
compiler=${CXX:-clang++}
cd "$build"

run() {
    step=$1
    expected=$2
    shift 2
    result=0
    (set -x; "$@") > "$evidence/$step.log" 2>&1 || result=$?
    printf '%s %s\n' "$step" "$result" | tee -a "$evidence/exit-codes.txt"
    if [ "$result" -ne "$expected" ]; then
        cat "$evidence/$step.log" >&2
        # An unexpected success still fails the reproduction command.
        if [ "$result" -eq 0 ]; then
            return 1
        fi
        return "$result"
    fi
}

run compiler 0 "$compiler" --version
set -- -std=c++20 -pthread -Wall -Wextra -Wpedantic -Werror -O1 -g
if [ "$mode" = tsan ]; then
    set -- "$@" -fsanitize=thread
fi

run production-object 0 "$compiler" "$@" -c "$source_dir/reservation_manager.cpp" -o production.o
run production-tests 0 "$compiler" "$@" production.o \
    "$source_dir/tests/contract_tests.cpp" "$source_dir/tests/concurrency_tests.cpp" -o production-tests
run fault-tests 0 "$compiler" "$@" -DAEGIS_TEST_EXPIRY_FAULT \
    "$source_dir/reservation_manager.cpp" "$source_dir/tests/contract_tests.cpp" \
    "$source_dir/tests/concurrency_tests.cpp" -o fault-tests

cat > fault_api.cpp <<'CPP'
#include "reservation_manager.hpp"
int main() {
    using aegis::ReservationManager;
    ReservationManager manager({1, 2}, {1, 2}, 2,
                               ReservationManager::TestFault::ReleaseOnOccupiedExpiry);
}
CPP
run injection-test-api 0 "$compiler" "$@" -I "$source_dir" -DAEGIS_TEST_EXPIRY_FAULT -fsyntax-only fault_api.cpp
run injection-production-api 1 "$compiler" "$@" -I "$source_dir" -fsyntax-only fault_api.cpp
grep -E 'error:.*TestFault' "$evidence/injection-production-api.log"

run contract 0 ./production-tests
for id in T01 T02 T03 T04 T05 T07 T08 T09 T10 T11 T12; do
    grep -Fx "$id protocol PASS" "$evidence/contract.log"
done
run expiry-control 12 ./fault-tests T06
grep -Fx 'T06 state=6 zone=Z1 phase=FREE physical=A gen=1' "$evidence/expiry-control.log"
grep -Fx 'T06 state=8 zone=Z1 phase=OCCUPIED holder=B gen=2 physical=A,B' "$evidence/expiry-control.log"
grep -Fx 'T06 protocol FAIL (expected control): PhysicalExclusion zone=Z1 occupants=A,B count=2' \
    "$evidence/expiry-control.log"

if [ "$mode" = tsan ]; then
    if grep -E 'WARNING: ThreadSanitizer|FATAL: ThreadSanitizer|SUMMARY: ThreadSanitizer' \
        "$evidence/contract.log" "$evidence/expiry-control.log"; then
        exit 1
    fi
    printf 'TSan: zero diagnostice în cele două procese instrumentate.\n' | tee "$evidence/tsan-result.txt"
fi
