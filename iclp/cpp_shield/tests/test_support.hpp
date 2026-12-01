#pragma once

#include "../reservation_manager.hpp"

#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

namespace aegis::test {

inline constexpr AgentId A = 1;
inline constexpr AgentId B = 2;
inline constexpr ZoneId Z1 = 1;
inline constexpr ZoneId Z2 = 2;

inline void check(bool result, const char* condition,
                  std::source_location loc = std::source_location::current()) {
    if (!result) {
        throw std::runtime_error(std::string(loc.file_name()) + ":" +
                                 std::to_string(loc.line()) + ": " + condition);
    }
}
#define CHECK(...) ::aegis::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__)

template<class Result, class Operation>
void unchanged(ReservationManager& manager, Result expected, Operation operation) {
    const auto before = manager.snapshot();
    CHECK(operation() == expected);
    CHECK(manager.snapshot() == before);
}

inline Lease grant(ReservationManager& manager, AgentId agent, ZoneId zone, Tick ttl = 10) {
    CHECK(manager.request(agent, zone) == RequestResult::Queued);
    const auto result = manager.try_grant(agent, ttl);
    CHECK(result && result->agent == agent && result->zone == zone);
    return *result;
}

struct PhysicalViolation : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The chassis changes only when the test applies an explicit motion event.
// The independent travel record is never populated from a snapshot.
class ChassisWorld {
public:
    void enter(ReservationManager& manager, Lease lease, Tick tick) {
        CHECK(manager.try_cross(lease, tick));
        observe_authorized_entry(manager, lease);
    }

    void observe_authorized_entry(ReservationManager& manager, Lease lease) {
        auto& chassis = fleet_.at(lease.agent);
        CHECK(chassis.position == Position::BeforeLine);
        chassis = {Position::InZone, lease};
        CHECK(manager.observe_entry(lease));
    }

    ExitAck leave(ReservationManager& manager, Lease lease) {
        auto& chassis = fleet_.at(lease.agent);
        CHECK(chassis.position == Position::InZone && chassis.travel == lease);
        chassis.position = Position::Exited;
        const auto ack = manager.observe_exit(lease);
        CHECK(ack == ExitAck{lease.agent, lease.zone, lease.gen});
        return *ack;
    }

    void return_before_line(ReservationManager& manager, Lease lease) {
        auto& chassis = fleet_.at(lease.agent);
        CHECK(chassis.position == Position::Exited && chassis.travel == lease);
        chassis = {};
        CHECK(manager.rearm(lease));
    }

    std::vector<AgentId> occupants(ZoneId zone) const {
        std::vector<AgentId> result;
        for (const auto& [agent, chassis] : fleet_) {
            if (chassis.position == Position::InZone && chassis.travel->zone == zone) {
                result.push_back(agent);
            }
        }
        return result;
    }

    void assert_exclusive() const {
        for (const auto zone : {Z1, Z2}) {
            const auto present = occupants(zone);
            if (present.size() > 1) {
                const std::string names = present == std::vector<AgentId>{A, B} ? "A,B" : "other";
                throw PhysicalViolation("PhysicalExclusion zone=Z" + std::to_string(zone) +
                                        " occupants=" + names +
                                        " count=" + std::to_string(present.size()));
            }
        }
    }

    void assert_agreement(const Snapshot& snapshot) const {
        assert_exclusive();
        for (const auto& [agent, chassis] : fleet_) {
            const auto& client = snapshot.agents.at(agent);
            CHECK(client.position == chassis.position);
            if (chassis.position == Position::InZone) {
                const auto lease = *chassis.travel;
                const auto& zone = snapshot.zones.at(lease.zone);
                CHECK(client.stage == Stage::Inside && client.traversal == lease && client.token == lease);
                CHECK(zone.phase == Phase::Occupied && zone.holder == agent && zone.gen == lease.gen);
            }
        }
    }

private:
    struct Chassis {
        Position position = Position::BeforeLine;
        std::optional<Lease> travel;
    };
    std::map<AgentId, Chassis> fleet_{{A, {}}, {B, {}}};
};

void concurrency();
void linearization();

}  // namespace aegis::test
