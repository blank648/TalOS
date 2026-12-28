#!/usr/bin/env bash
# Run in the repository's Humble image with a writable evidence mount.
set -eo pipefail

: "${CCR09_EXECUTION_COMMIT:?Set the clean execution commit from the host}"
: "${CCR09_DOCKER_IMAGE:?Set the Humble image ID from the host}"
: "${CCR09_ROS_EVIDENCE:?Set the evidence mount}"
export MAKEFLAGS="-j2"
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=228
export PYTHONDONTWRITEBYTECODE=1

work="$(mktemp -d)"
ln -s /workspace/src "$work/src"
cd "$work"
source /opt/ros/humble/setup.bash
colcon build --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release | tee "$CCR09_ROS_EVIDENCE/build.log"
source install/setup.bash
colcon test --executor sequential --return-code-on-test-failure | tee "$CCR09_ROS_EVIDENCE/test.log"
colcon test-result --verbose | tee "$CCR09_ROS_EVIDENCE/test-result.log"
colcon test-result --verbose --test-result-base build/odom_estimator | tee "$CCR09_ROS_EVIDENCE/odom-test-result.log"
bash src/talos_bringup/test/smoke.sh | tee "$CCR09_ROS_EVIDENCE/smoke.log"

driver=build/odom_estimator/odom_contract_driver
package=src/odom_estimator/test
"$driver" parity "$package/fixtures" > "$CCR09_ROS_EVIDENCE/parity.json"
"$driver" timing "$package/fixtures" > "$CCR09_ROS_EVIDENCE/timing_samples.json"
python3 "$package/g9_report.py" "$package/fixtures"
