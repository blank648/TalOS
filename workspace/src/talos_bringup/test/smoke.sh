#!/usr/bin/env bash
# Smoke test for sim_replay: launches the stack for 10 s and checks obs rate, shield mode, cmd_applied.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EPISODE="${EPISODE:-/thesis/tests/fixtures/ep_small.npz}"

ros2 launch talos_bringup sim_replay.launch.py episode:="$EPISODE" duration:=10 &
LAUNCH_PID=$!

python3 "$HERE/smoke_check.py" 6.0 20.0
CHECK_RC=$?

# The launch must stop by itself at duration; bound the wait.
for _ in $(seq 1 300); do
  kill -0 "$LAUNCH_PID" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$LAUNCH_PID" 2>/dev/null; then
  echo "[smoke] launch did not stop at duration; interrupting"
  kill -INT "$LAUNCH_PID"
  wait "$LAUNCH_PID"
  LAUNCH_RC=124
else
  wait "$LAUNCH_PID"
  LAUNCH_RC=$?
fi
echo "[smoke] checks rc=$CHECK_RC launch rc=$LAUNCH_RC"
if [ "$CHECK_RC" -eq 0 ] && [ "$LAUNCH_RC" -eq 0 ]; then
  echo "[smoke] PASS"; exit 0
fi
echo "[smoke] FAIL"; exit 1
