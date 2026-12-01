#!/bin/sh
set -eu

cd "$(dirname "$0")"
crate_dir=$PWD
case "${1:-}" in
    standard|loom) mode=$1 ;;
    *) printf 'Usage: sh %s standard|loom\n' "$0" >&2; exit 2 ;;
esac
test "$#" -eq 1

mkdir -p .build/cargo-home
build=$(mktemp -d "$crate_dir/.build/$mode.XXXXXX")
evidence=$(mktemp -d "$crate_dir/../referat/e2-$mode.XXXXXX")
mkdir -p "$build/tmp"
export CARGO_HOME="$crate_dir/.build/cargo-home"
export CARGO_TARGET_DIR="$build/target"
export TMPDIR="$build/tmp"
export RUSTFLAGS=
unset CARGO_ENCODED_RUSTFLAGS
printf 'Build: %s\nLoguri: %s\n' "$build" "$evidence"

run() {
    step=$1
    expected=$2
    shift 2
    code=0
    (set -x; "$@") > "$evidence/$step.log" 2>&1 || code=$?
    printf '%s %s\n' "$step" "$code" | tee -a "$evidence/exit-codes.txt"
    if [ "$code" -ne "$expected" ]; then
        cat "$evidence/$step.log" >&2
        if [ "$code" -eq 0 ]; then return 1; fi
        return "$code"
    fi
}

run rustc 0 rustc -Vv
run cargo 0 cargo -V
run rustfmt 0 cargo fmt --version
run format 0 cargo fmt --check
production=$(find src -type f -name '*.rs' -exec cat {} + | wc -l | tr -d ' ')
tests=$(find tests -type f -name '*.rs' -exec cat {} + | wc -l | tr -d ' ')
printf 'production=%s\ntests=%s\ntotal=%s\n' "$production" "$tests" "$((production + tests))" > "$evidence/lines.txt"
test "$production" -le 299

if [ "$mode" = standard ]; then
    run production-build 0 cargo build --offline --locked --lib
    run production-release-all-features 0 cargo build --offline --locked --release --all-features --lib
    cat > "$evidence/fault_api.rs" <<'RUST'
pub fn inject(client: &aegis_shield::Client) {
    client.enable_expiry_fault();
}
RUST
    reject_injection() {
        profile=$1
        probe=$2
        run "$probe" 1 rustc --edition=2024 --crate-type lib --emit metadata \
            --extern "aegis_shield=$CARGO_TARGET_DIR/$profile/libaegis_shield.rlib" \
            --out-dir "$build" "$evidence/fault_api.rs"
        grep -F 'error[E0599]: no method named `enable_expiry_fault`' "$evidence/$probe.log"
    }
    reject_injection debug injection-production-api
    reject_injection release injection-release-all-features-api
    run contract 0 cargo test --offline --locked --test contract -- --nocapture --test-threads=1
    grep -F '11 passed; 0 failed' "$evidence/contract.log"
    run release-corrected-replay 0 cargo test --offline --locked --release --all-features \
        --test contract t07_corrected_replay -- --exact --nocapture --test-threads=1
    grep -F '1 passed; 0 failed' "$evidence/release-corrected-replay.log"
else
    run loom 0 env RUSTFLAGS='--cfg loom' cargo test --offline --locked \
        --test loom -- --nocapture --test-threads=1
    grep -F '3 passed; 0 failed' "$evidence/loom.log"
    export RUSTFLAGS='--cfg loom'
fi

run expiry-control 0 cargo test --offline --locked --lib \
    expiry_fault::t06_faulty_replay -- --exact --nocapture --test-threads=1
fault_log="$evidence/expiry-control.log"
grep -F '1 passed; 0 failed' "$fault_log"
for observation in \
    'T06 state=6 zone=Z1 phase=FREE physical=A gen=1' \
    'T06 state=8 zone=Z1 phase=OCCUPIED holder=B gen=2 physical=A,B' \
    'T06 protocol FAIL (expected control): PhysicalExclusion zone=Z1 occupants=A,B count=2'
do
    grep -F "$observation" "$fault_log"
done
printf 'reproduction 0\n' >> "$evidence/exit-codes.txt"
