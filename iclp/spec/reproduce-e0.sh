#!/bin/sh
# Din orice director. Un director nou pentru fiecare pereche de rulări.
set -eu
cd "$(dirname "$0")"
spec_dir=$PWD
mkdir -p .tlc ../referat
jar="$spec_dir/.tlc/tla2tools.jar"
if [ ! -f "$jar" ]; then
    curl -q -fL -o "$jar.part" https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
    mv "$jar.part" "$jar"
fi
printf '%s\n' 'bee4a54f3ee3d4afc347c3240ec2d9e93b075104  .tlc/tla2tools.jar' | shasum -a 1 -c -
work=$(mktemp -d "$spec_dir/.tlc/e0.XXXXXX")
logs=$(mktemp -d "$spec_dir/../referat/e0-tlc.XXXXXX")
printf 'Loguri TLC: %s\n' "$logs"
mkdir -p "$work/tmp" "$work/home"
cd "$work"
export TMPDIR="$work/tmp"
run_java() {
    java -XX:-UsePerfData -XX:+UseParallelGC -Xmx512m \
        -Djava.io.tmpdir="$TMPDIR" -Duser.home="$work/home" -cp "$jar" "$@"
}
run_java -version > "$logs/java.log" 2>&1
for cfg in ExpiryBug Correct; do
    rc=0
    run_java tlc2.TLC -workers 1 -fp 0 -seed 1 -metadir "$work/$cfg" \
        -config "$spec_dir/$cfg.cfg" "$spec_dir/AEGIS.tla" > "$logs/$cfg.log" 2>&1 || rc=$?
    printf '%s %s\n' "$cfg" "$rc" >> "$logs/exit-codes.txt"
done
cat "$logs/exit-codes.txt"
test "$(cat "$logs/exit-codes.txt")" = "$(printf 'ExpiryBug 12\nCorrect 0\n')"
# Compară toate variabilele celor opt stări, fără antetul dependent de mașină.
trace() { sed -n '/^State 1:/,/^372 states generated/p' "$1"; }
trace "$spec_dir/counterexample_expiry.txt" > "$work/expected.trace"
trace "$logs/ExpiryBug.log" > "$work/observed.trace"
diff -u "$work/expected.trace" "$work/observed.trace"
grep -F 'Invariant PhysicalExclusion is violated.' "$logs/ExpiryBug.log"
grep -F 'Model checking completed. No error has been found.' "$logs/Correct.log"
grep -F '1617 states generated, 663 distinct states found, 0 states left on queue.' "$logs/Correct.log"
grep -F 'depth of the complete state graph search is 13.' "$logs/Correct.log"
grep -F 'Checking 6 branches of temporal properties' "$logs/Correct.log"
