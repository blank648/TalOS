#include "test_support.hpp"

#include <iostream>
#include <string_view>

namespace aegis::test {
namespace {

void assert_table(const Snapshot& snapshot, Generation max_gen) {
    for (const auto& [id, zone] : snapshot.zones) {
        CHECK(zone.gen <= max_gen);
        if (zone.phase == Phase::Free) {
            CHECK(zone == ZoneState{Phase::Free, {}, zone.gen, {}, false});
            continue;
        }
        CHECK(zone.holder && zone.gen > 0 && zone.deadline);
        CHECK(zone.expired == (*zone.deadline <= snapshot.now));
        const Lease lease{*zone.holder, id, zone.gen};
        const auto& agent = snapshot.agents.at(lease.agent);
        CHECK(agent.requested == id);
        if (zone.phase == Phase::Reserved) {
            CHECK(agent.stage == Stage::Reserved && !agent.traversal && !zone.expired);
            CHECK(agent.position == Position::BeforeLine && agent.token == lease);
        } else {
            CHECK(zone.phase == Phase::Occupied && agent.traversal == lease);
            switch (agent.stage) {
                case Stage::Authorized:
                    CHECK(agent.position == Position::BeforeLine && agent.token == lease);
                    break;
                case Stage::Inside:
                    CHECK(agent.position == Position::InZone && agent.token == lease);
                    break;
                case Stage::AwaitAck:
                    CHECK(agent.position == Position::Exited && !agent.token);
                    break;
                default:
                    CHECK(false);
            }
        }
    }
    for (const auto& [id, agent] : snapshot.agents) {
        if (agent.stage == Stage::Ready) {
            CHECK(agent == AgentState{});
            continue;
        }
        CHECK(agent.requested && snapshot.zones.contains(*agent.requested));
        if (agent.stage == Stage::Waiting) {
            CHECK(agent.position == Position::BeforeLine && !agent.token && !agent.traversal);
            continue;
        }
        const auto& zone = snapshot.zones.at(*agent.requested);
        if (agent.stage == Stage::Finished) {
            CHECK(agent.position == Position::Exited && !agent.token && agent.traversal);
            CHECK(agent.traversal->agent == id && agent.traversal->zone == *agent.requested);
            CHECK(agent.traversal->gen > 0 && agent.traversal->gen <= zone.gen);
            continue;
        }
        CHECK(zone.holder == id);
        CHECK(zone.phase == (agent.stage == Stage::Reserved ? Phase::Reserved : Phase::Occupied));
    }
}

void initialization() {
    ReservationManager manager({A, B}, {Z1, Z2});
    const Snapshot expected{0, {{A, {}}, {B, {}}}, {{Z1, {}}, {Z2, {}}}};
    CHECK(manager.snapshot() == expected);
    auto copy = manager.snapshot();
    copy.agents.at(A).position = Position::InZone;
    copy.zones.clear();
    copy.now = 7;
    CHECK(manager.snapshot() == expected);
    const auto reject = [](std::vector<AgentId> agents, std::vector<ZoneId> zones, Generation limit) {
        try {
            ReservationManager invalid(std::move(agents), std::move(zones), limit);
        } catch (const std::invalid_argument&) {
            return;
        }
        CHECK(false);
    };
    reject({A}, {}, 2);
    reject({}, {Z1}, 2);
    reject({A}, {Z1}, 0);
    reject({A, A}, {Z1}, 2);
    reject({A}, {Z1, Z1}, 2);
}

void request_and_grant() {
    ReservationManager manager({A, B}, {Z1, Z2});
    ChassisWorld world;
    CHECK(manager.request(A, Z1) == RequestResult::Queued);
    unchanged(manager, RequestResult::AlreadyQueued, [&] { return manager.request(A, Z1); });
    unchanged(manager, RequestResult::Busy, [&] { return manager.request(A, Z2); });
    const auto lease = manager.try_grant(A, 5);
    CHECK(lease == Lease{A, Z1, 1});
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(A, 9); });
    CHECK(manager.request(B, Z1) == RequestResult::Queued);
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(B, 5); });
    CHECK(manager.snapshot().agents.at(B).stage == Stage::Waiting);
    world.enter(manager, *lease, 0);
    world.assert_agreement(manager.snapshot());
    CHECK(manager.deliver(world.leave(manager, *lease)));
    world.assert_agreement(manager.snapshot());
    CHECK(manager.try_grant(B, 5) == Lease{B, Z1, 2});
}

void deadlines() {
    for (const Tick tick : {1, 2, 9}) {
        ReservationManager manager({A, B}, {Z1, Z2}, 2);
        const auto lease = grant(manager, A, Z1, 2);
        CHECK(manager.advance_to(tick) == TimeResult::Advanced);
        if (tick == 1) {
            CHECK(manager.try_cross(lease, tick));
            unchanged(manager, false, [&] { return manager.try_cross(lease, tick); });
        } else {
            CHECK(manager.snapshot().zones.at(Z1) == ZoneState{Phase::Free, {}, 1, {}, false});
            CHECK(manager.snapshot().agents.at(A) == AgentState{});
            unchanged(manager, false, [&] { return manager.try_cross(lease, tick); });
            if (tick == 9) {
                CHECK(manager.request(A, Z2) == RequestResult::Queued);
                CHECK(manager.try_grant(A, 2) == Lease{A, Z2, 1});
                CHECK(manager.advance_to(11) == TimeResult::Advanced);
            }
            CHECK(grant(manager, A, Z1).gen == 2);
            const auto now = manager.snapshot().now;
            unchanged(manager, false, [&] { return manager.try_cross(lease, now); });
        }
    }
}

void copies() {
    for (const bool reverse : {false, true}) {
        ReservationManager manager({A, B}, {Z1, Z2});
        ChassisWorld world;
        const auto lease = grant(manager, A, Z1, 1);
        world.enter(manager, lease, 0);
        world.assert_agreement(manager.snapshot());
        unchanged(manager, false, [&] { return manager.deliver({A, Z1, 1}); });
        const auto first = world.leave(manager, lease);
        world.assert_agreement(manager.snapshot());
        CHECK(world.occupants(Z1).empty());
        CHECK(manager.snapshot().zones.at(Z1).phase == Phase::Occupied);
        CHECK(manager.advance_to(1) == TimeResult::Advanced);
        CHECK(manager.snapshot().zones.at(Z1) == ZoneState{Phase::Occupied, A, 1, 1, true});
        const auto before_copy = manager.snapshot();
        const auto second = manager.observe_exit(lease);
        CHECK(second == first && manager.snapshot() == before_copy);
        CHECK(manager.deliver(reverse ? *second : first));
        unchanged(manager, false, [&] { return manager.deliver(reverse ? first : *second); });
        unchanged(manager, std::nullopt, [&] { return manager.observe_exit(lease); });
    }
}

void replay(ReservationManager& manager, bool faulty) {
    ChassisWorld world;
    const auto verify = [&] {
        world.assert_exclusive();
        if (!faulty) {
            const auto snapshot = manager.snapshot();
            assert_table(snapshot, 2);
            world.assert_agreement(snapshot);
        }
    };
    verify();  // TLC state 1
    CHECK(manager.request(A, Z1) == RequestResult::Queued);
    verify();
    const auto first = manager.try_grant(A, 2);
    CHECK(first == Lease{A, Z1, 1});
    verify();
    world.enter(manager, *first, 0);
    verify();
    CHECK(manager.request(B, Z1) == RequestResult::Queued);
    verify();
    CHECK(manager.advance_to(2) == TimeResult::Advanced);
    verify();  // TLC state 6
    CHECK(world.occupants(Z1) == std::vector<AgentId>{A});
    if (faulty) {
        const auto snapshot = manager.snapshot();
        CHECK(snapshot.zones.at(Z1) == ZoneState{Phase::Free, {}, 1, {}, false});
        CHECK(snapshot.agents.at(A).token == first && snapshot.agents.at(A).traversal == first);
        std::cout << "T06 state=6 zone=Z1 phase=FREE physical=A gen=1\n";
        const auto second = manager.try_grant(B, 2);
        CHECK(second == Lease{B, Z1, 2});
        verify();
        std::cout << "T06 state=7 zone=Z1 phase=RESERVED holder=B gen=2 physical=A\n";
        world.enter(manager, *second, 2);
        CHECK(world.occupants(Z1) == std::vector<AgentId>{A, B});
        std::cout << "T06 state=8 zone=Z1 phase=OCCUPIED holder=B gen=2 physical=A,B\n";
        verify();
        CHECK(false);  // The physical oracle must throw at state 8.
    }
    CHECK(manager.snapshot().zones.at(Z1) == ZoneState{Phase::Occupied, A, 1, 2, true});
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(B, 2); });
    CHECK(manager.advance_to(5) == TimeResult::Advanced);
    verify();
    CHECK(world.occupants(Z1) == std::vector<AgentId>{A});
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(B, 2); });
    const auto ack = world.leave(manager, *first);
    verify();
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(B, 2); });
    CHECK(manager.deliver(ack));
    verify();
    const auto second = manager.try_grant(B, 2);
    CHECK(second == Lease{B, Z1, 2});
    verify();
    world.enter(manager, *second, 5);
    verify();
    const auto ack_second = world.leave(manager, *second);
    verify();
    CHECK(manager.deliver(ack_second));
    verify();
}

void progress() {
    for (const bool shared : {true, false}) {
        ReservationManager manager({B, A}, {Z1, Z2});
        RoundRobinDispatcher dispatcher(manager);
        ChassisWorld world;
        CHECK(manager.request(A, Z1) == RequestResult::Queued);
        const auto b_zone = shared ? Z1 : Z2;
        CHECK(manager.request(B, b_zone) == RequestResult::Queued);
        const Lease first{A, Z1, 1};
        const Lease second{B, b_zone, shared ? Generation{2} : Generation{1}};
        const auto offered = dispatcher.serve_round(2);
        CHECK(offered == (shared ? std::vector<Lease>{first} : std::vector<Lease>{first, second}));
        world.enter(manager, first, 0);
        world.assert_agreement(manager.snapshot());
        if (shared) {
            CHECK(dispatcher.serve_round(2).empty());
            const auto ack = world.leave(manager, first);
            world.assert_agreement(manager.snapshot());
            CHECK(dispatcher.serve_round(2).empty());
            CHECK(manager.deliver(ack));
            unchanged(manager, false, [&] { return manager.deliver(ack); });
            CHECK(dispatcher.serve_round(2) == std::vector<Lease>{second});
        }
        world.enter(manager, second, 0);
        world.assert_agreement(manager.snapshot());
        if (!shared) {
            CHECK(world.occupants(Z1) == std::vector<AgentId>{A});
            CHECK(world.occupants(Z2) == std::vector<AgentId>{B});
            CHECK(manager.advance_to(2) == TimeResult::Advanced);
        }
        const auto ack = world.leave(manager, second);
        world.assert_agreement(manager.snapshot());
        CHECK(manager.deliver(ack));
        unchanged(manager, false, [&] { return manager.deliver(ack); });
        const auto snapshot = manager.snapshot();
        CHECK(snapshot.zones.at(b_zone).phase == Phase::Free);
        CHECK(snapshot.zones.at(Z1).phase == (shared ? Phase::Free : Phase::Occupied));
        CHECK(snapshot.agents.at(B).stage == Stage::Finished);
        CHECK(snapshot.agents.at(A).stage == (shared ? Stage::Finished : Stage::Inside));
        CHECK(dispatcher.serve_round(2).empty());
    }
    // A first round advances the starting point for the next shared-zone contest.
    ReservationManager rotating({A, B}, {Z1, Z2});
    RoundRobinDispatcher dispatcher(rotating);
    CHECK(dispatcher.serve_round(2).empty());
    CHECK(rotating.request(A, Z1) == RequestResult::Queued);
    CHECK(rotating.request(B, Z1) == RequestResult::Queued);
    CHECK(dispatcher.serve_round(2) == std::vector<Lease>{{B, Z1, 1}});
}

void reuse() {
    for (const ZoneId next : {Z1, Z2}) {
        ReservationManager manager({A, B}, {Z1, Z2});
        ChassisWorld world;
        const auto first = grant(manager, A, Z1);
        world.enter(manager, first, 0);
        world.assert_agreement(manager.snapshot());
        const auto initial = world.leave(manager, first);
        world.assert_agreement(manager.snapshot());
        const auto copy = manager.observe_exit(first);
        CHECK(copy == initial);
        unchanged(manager, false, [&] { return manager.rearm(first); });
        CHECK(manager.deliver(initial));
        world.return_before_line(manager, first);
        world.assert_agreement(manager.snapshot());
        const auto second = grant(manager, A, next);
        CHECK(second.gen == (next == Z1 ? 2 : 1));
        CHECK(manager.try_cross(second, 0));
        unchanged(manager, false, [&] { return manager.observe_entry(first); });
        world.observe_authorized_entry(manager, second);
        world.assert_agreement(manager.snapshot());
        unchanged(manager, false, [&] { return manager.deliver(*copy); });
        unchanged(manager, std::nullopt, [&] { return manager.observe_exit(first); });
        unchanged(manager, false, [&] { return manager.rearm(first); });
        const auto final = world.leave(manager, second);
        world.assert_agreement(manager.snapshot());
        // Another replay of the delayed copy reaches the arbiter after A2 exits.
        unchanged(manager, false, [&] { return manager.deliver(*copy); });
        unchanged(manager, std::nullopt, [&] { return manager.observe_exit(first); });
        CHECK(manager.deliver(final));
        unchanged(manager, false, [&] { return manager.rearm(first); });
        world.return_before_line(manager, second);
        world.assert_agreement(manager.snapshot());
    }

    ReservationManager manager({A, B}, {Z1, Z2});
    ChassisWorld world;
    const auto first = grant(manager, A, Z1);
    world.enter(manager, first, 0);
    world.assert_agreement(manager.snapshot());
    CHECK(manager.deliver(world.leave(manager, first)));
    world.assert_agreement(manager.snapshot());
    const auto other = grant(manager, B, Z1);
    world.return_before_line(manager, first);
    world.assert_agreement(manager.snapshot());
    CHECK(manager.snapshot().zones.at(Z1).holder == other.agent);
}

void arithmetic() {
    constexpr auto max = std::numeric_limits<Tick>::max();
    ReservationManager manager({A, B}, {Z1, Z2});
    CHECK(manager.request(A, Z1) == RequestResult::Queued);
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(A, 0); });
    CHECK(manager.advance_to(max - 1) == TimeResult::Advanced);
    unchanged(manager, TimeResult::Unchanged, [&] { return manager.advance_to(max - 1); });
    unchanged(manager, TimeResult::Backwards, [&] { return manager.advance_to(max - 2); });
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(A, 2); });
    CHECK(manager.try_grant(A, 1) == Lease{A, Z1, 1});
    CHECK(grant(manager, B, Z2, 1) == Lease{B, Z2, 1});
    CHECK(manager.snapshot().zones.at(Z1).deadline == max);
    CHECK(manager.advance_to(max) == TimeResult::Advanced);
    const auto renewed = manager.snapshot();
    CHECK(renewed.now == max);
    for (const auto zone : {Z1, Z2}) {
        CHECK(renewed.zones.at(zone) == ZoneState{Phase::Free, {}, 1, {}, false});
    }
    CHECK(manager.request(A, Z1) == RequestResult::Queued);
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(A, 1); });

    ReservationManager limited({A, B}, {Z1, Z2}, 1);
    ChassisWorld world;
    const auto lease = grant(limited, A, Z1);
    world.enter(limited, lease, 0);
    world.assert_agreement(limited.snapshot());
    CHECK(limited.deliver(world.leave(limited, lease)));
    world.assert_agreement(limited.snapshot());
    CHECK(limited.request(B, Z1) == RequestResult::Queued);
    unchanged(limited, std::nullopt, [&] { return limited.try_grant(B, 1); });
    CHECK(limited.snapshot().zones.at(Z1).gen == 1);
}

void observation_errors() {
    ReservationManager manager({A, B}, {Z1, Z2});
    ChassisWorld world;
    unchanged(manager, RequestResult::InvalidId, [&] { return manager.request(9, Z1); });
    unchanged(manager, RequestResult::InvalidId, [&] { return manager.request(A, 9); });
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(9, 1); });
    unchanged(manager, std::nullopt, [&] { return manager.try_grant(A, 1); });
    const auto lease = grant(manager, A, Z1, 1);
    const auto busy = [&] {
        unchanged(manager, RequestResult::Busy, [&] { return manager.request(A, Z1); });
        unchanged(manager, RequestResult::Busy, [&] { return manager.request(A, Z2); });
        unchanged(manager, RequestResult::InvalidId, [&] { return manager.request(A, 9); });
    };
    const auto reject_wrong = [&] {
        for (const Lease wrong : {Lease{9, Z1, 1}, Lease{A, 9, 1}, Lease{B, Z1, 1},
                                  Lease{A, Z2, 1}, Lease{A, Z1, 0}, Lease{A, Z1, 2}}) {
            unchanged(manager, false, [&] { return manager.try_cross(wrong, 0); });
            unchanged(manager, false, [&] { return manager.observe_entry(wrong); });
            unchanged(manager, std::nullopt, [&] { return manager.observe_exit(wrong); });
            unchanged(manager, false, [&] { return manager.deliver({wrong.agent, wrong.zone, wrong.gen}); });
            unchanged(manager, false, [&] { return manager.rearm(wrong); });
        }
    };
    busy();  // Reserved
    reject_wrong();
    const auto copied = manager.snapshot().agents.at(A).token;
    CHECK(copied == lease && world.occupants(Z1).empty());
    unchanged(manager, false, [&] { return manager.observe_entry(*copied); });
    CHECK(manager.try_cross(lease, 0));
    busy();  // Authorized
    reject_wrong();
    unchanged(manager, std::nullopt, [&] { return manager.observe_exit(lease); });
    CHECK(manager.advance_to(1) == TimeResult::Advanced);
    const auto stalled = manager.snapshot();
    CHECK(stalled.zones.at(Z1) == ZoneState{Phase::Occupied, A, 1, 1, true});
    CHECK(stalled.agents.at(A).position == Position::BeforeLine && world.occupants(Z1).empty());
    world.observe_authorized_entry(manager, lease);
    world.assert_agreement(manager.snapshot());
    busy();  // Inside
    unchanged(manager, false, [&] { return manager.observe_entry(lease); });
    const auto ack = world.leave(manager, lease);
    world.assert_agreement(manager.snapshot());
    busy();  // AwaitAck
    reject_wrong();
    CHECK(manager.deliver(ack));
    busy();  // Finished
    reject_wrong();
    world.return_before_line(manager, lease);
    world.assert_agreement(manager.snapshot());
    unchanged(manager, false, [&] { return manager.rearm(lease); });
}

}  // namespace
}  // namespace aegis::test

int main(int argc, char** argv) {
    using namespace aegis;
    using namespace aegis::test;
    try {
        const std::string_view selection = argc == 2 ? argv[1] : "";
#ifdef AEGIS_TEST_EXPIRY_FAULT
        if (selection == "T06") {
            ReservationManager manager({A, B}, {Z1, Z2}, 2,
                                       ReservationManager::TestFault::ReleaseOnOccupiedExpiry);
            try {
                replay(manager, true);
            } catch (const PhysicalViolation& violation) {
                std::cerr << "T06 protocol FAIL (expected control): " << violation.what() << '\n';
                return 12;
            }
            CHECK(false);
        }
#endif
        const std::pair<std::string_view, void(*)()> cases[] = {
            {"T01", initialization}, {"T02", request_and_grant}, {"T03", deadlines},
            {"T04", concurrency}, {"T05", copies},
            {"T07", [] { ReservationManager manager({A, B}, {Z1, Z2}, 2); replay(manager, false); }},
            {"T08", progress}, {"T09", reuse}, {"T10", arithmetic},
            {"T11", observation_errors}, {"T12", linearization},
        };
        bool found = false;
        for (const auto& [id, run] : cases) {
            if (selection.empty() || selection == id) {
                run();
                std::cout << id << " protocol PASS\n";
                found = true;
            }
        }
        CHECK(found);
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "Test failure: " << failure.what() << '\n';
        return 1;
    }
}
