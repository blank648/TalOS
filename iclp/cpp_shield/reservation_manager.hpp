#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

namespace aegis {

using AgentId = std::uint32_t;
using ZoneId = std::uint32_t;
using Tick = std::uint64_t;
using Generation = std::uint64_t;

enum class Phase { Free, Reserved, Occupied };
enum class Stage { Ready, Waiting, Reserved, Authorized, Inside, AwaitAck, Finished };
enum class Position { BeforeLine, InZone, Exited };
enum class RequestResult { InvalidId, Busy, Queued, AlreadyQueued };
enum class TimeResult { Backwards, Unchanged, Advanced };

struct Lease {
    AgentId agent;
    ZoneId zone;
    Generation gen;
    bool operator==(const Lease&) const = default;
};

struct ExitAck {
    AgentId agent;
    ZoneId zone;
    Generation gen;
    bool operator==(const ExitAck&) const = default;
};

struct AgentState {
    Stage stage = Stage::Ready;
    Position position = Position::BeforeLine;
    std::optional<ZoneId> requested;
    std::optional<Lease> token;
    std::optional<Lease> traversal;
    bool operator==(const AgentState&) const = default;
};

struct ZoneState {
    Phase phase = Phase::Free;
    std::optional<AgentId> holder;
    Generation gen = 0;
    std::optional<Tick> deadline;
    bool expired = false;
    bool operator==(const ZoneState&) const = default;
};

struct Snapshot {
    Tick now = 0;
    std::map<AgentId, AgentState> agents;
    std::map<ZoneId, ZoneState> zones;
    bool operator==(const Snapshot&) const = default;
};

class ReservationManager {
public:
    ReservationManager(
        std::vector<AgentId> agents, std::vector<ZoneId> zones,
        Generation generation_limit = std::numeric_limits<Generation>::max());

#ifdef AEGIS_TEST_EXPIRY_FAULT
    enum class TestFault { ReleaseOnOccupiedExpiry };
    ReservationManager(std::vector<AgentId> agents, std::vector<ZoneId> zones,
                       Generation generation_limit, TestFault);
#endif

    RequestResult request(AgentId agent, ZoneId zone);
    std::optional<Lease> try_grant(AgentId agent, Tick ttl);
    TimeResult advance_to(Tick now);
    bool try_cross(Lease lease, Tick tick);
    bool observe_entry(Lease lease);
    std::optional<ExitAck> observe_exit(Lease lease);
    bool deliver(ExitAck ack);
    bool rearm(Lease lease);
    Snapshot snapshot() const;

private:
    // Caller holds mutex_. Finds matching traversal while the zone is held.
    AgentState* occupied_traversal(Lease lease);

    const Generation generation_limit_;
    mutable std::mutex mutex_;
    Snapshot state_;
#ifdef AEGIS_TEST_EXPIRY_FAULT
    bool release_on_occupied_expiry_ = false;
#endif
};

// One owner invokes rounds in response to requests and releases. It forwards each
// returned lease after the corresponding manager operation has unlocked.
class RoundRobinDispatcher {
public:
    explicit RoundRobinDispatcher(ReservationManager& manager) : manager_(manager) {}
    std::vector<Lease> serve_round(Tick ttl);

private:
    ReservationManager& manager_;
    std::size_t next_start_ = 0;
};

}  // namespace aegis
