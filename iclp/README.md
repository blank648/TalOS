# AEGIS (`TalOS/iclp`) — Formally Verified Conflict-Zone Reservation Core

**AEGIS** is the formally verified concurrency and safety reservation module used as the deterministic safety shield (`safety_shield`) in **TalOS**. It was developed for the optional formal-verification project (**ICLP**, Variant B) and models exclusive multi-robot conflict-zone access with lease semantics across **PlusCal/TLA+**, **C++20**, and **synchronous Rust**.

## Design & Formal Verification Summary

- **Physical vs. arbiter state separation (`spec/AEGIS.tla`):** Agent physical position (`pos[a] ∈ {before_line, in_zone, exited}`) is modeled explicitly and separately from the arbiter table (`phase[z] ∈ {FREE, RESERVED, OCCUPIED}`, `holder[z]`, `gen[z]`, `expired[z]`). Physical exclusion counts occupants strictly from `pos[a]`, ensuring a buggy table release cannot hide a robot still occupying a conflict zone.
- **Lease lifecycle:**
  1. `request` / `try_grant`: reserve a `FREE` zone with a monotonically increasing generation (`RESERVED`).
  2. `try_cross` / `observe_entry`: atomically validate the active token before expiry and commit occupation (`OCCUPIED`) before crossing the stop line.
  3. `advance_to`: reclaim expired `RESERVED` grants only before crossing authorization; mark expired `OCCUPIED` grants without releasing the zone.
  4. `observe_exit` / `deliver`: release the zone only upon receiving an exit acknowledgment matching the current `(agent, zone, gen)` triplet. Stale or duplicate acknowledgments are ignored.
- **Verified defect & fix (`TLC`):**
  - With `ReleaseOnExpiry = TRUE` (`spec/ExpiryBug.cfg`), `TLC` reproduces a physical-exclusion violation at **State 8** (`spec/counterexample_expiry.txt`): agent `A` enters `Z1`, its grant expires, `B` receives a grant and enters while `A` is still inside.
  - With `ReleaseOnExpiry = FALSE` (`spec/Correct.cfg`), `TLC` checks **1,617 generated states (663 distinct, depth 13)** with zero invariant violations and passing weak-fairness liveness properties (`Service`, `Clearance`) (`spec/corrected_tlc.txt`).

## Dual Implementations

1. **Pure C++20 (`cpp_shield/`):** `aegis::ReservationManager` (`reservation_manager.hpp` / `.cpp`) with zero ROS 2 dependencies (`no rclcpp`), tested with standard builds and Clang `ThreadSanitizer` (`-fsanitize=thread`). Reused 1:1 by the `safety_shield` ROS 2 node in `workspace/src/safety_shield/`.
2. **Synchronous Rust (`rust_shield/`):** Dependency-minimal synchronous implementation (`std::thread`, `std::sync::mpsc`, `Arc<Mutex<T>>`; no `async`/`tokio`), verified statically by `rustc` and exhaustively over thread interleavings with **`Loom`**. Test fault-injection hooks are isolated behind `cfg(test)` and excluded from production release builds.

## Directory Structure

| Path | Contents |
|---|---|
| `CONTRACT_E0.md` | Frozen API contract and acceptance test matrix (`T01`–`T12`) |
| `PLAN_AEGIS.md` | Formal verification and implementation plan |
| `spec/` | PlusCal/TLA+ model (`AEGIS.tla`), `TLC` configs, counterexample trace, and `reproduce-e0.sh` |
| `cpp_shield/` | Pure C++20 `ReservationManager`, contract/concurrency tests, and `reproduce-e1.sh` |
| `rust_shield/` | Synchronous Rust crate, contract/`Loom` tests, and `reproduce-e2.sh` |
| `referat/` | Final report (`REFERAT_AEGIS.md`), execution summary (`EXECUTION_STATUS.md`), and error log (`ERROR_LOG.md`) |

## Reproduction

```sh
# E0: PlusCal/TLA+ model checking with TLC (faulty + corrected configs)
bash iclp/spec/reproduce-e0.sh

# E1: Pure C++20 contract & ThreadSanitizer test suite
bash iclp/cpp_shield/reproduce-e1.sh

# E2: Synchronous Rust contract & Loom exhaustive permutation tests
bash iclp/rust_shield/reproduce-e2.sh
```
