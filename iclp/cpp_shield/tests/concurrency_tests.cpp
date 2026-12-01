#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <iostream>
#include <latch>
#include <numeric>
#include <sstream>
#include <string_view>
#include <thread>
#include <variant>

namespace aegis::test {

void concurrency() {
    enum class Order { CrossFirst, AdvanceFirst, Race };
    unsigned cross_wins = 0;
    unsigned advance_wins = 0;
    for (const auto order : {Order::CrossFirst, Order::AdvanceFirst, Order::Race}) {
        const int trials = order == Order::Race ? 32 : 1;
        for (int trial = 0; trial < trials; ++trial) {
            ReservationManager manager({A, B}, {Z1, Z2});
            ChassisWorld world;
            const auto lease = grant(manager, A, Z1, 2);
            CHECK(manager.advance_to(1) == TimeResult::Advanced);
            unchanged(manager, false, [&] { return manager.try_cross(lease, 2); });
            std::barrier start(2);
            std::latch first_done(1);
            bool crossed = false;
            TimeResult advanced = TimeResult::Unchanged;
            {
                std::jthread cross([&] {
                    start.arrive_and_wait();
                    if (order == Order::AdvanceFirst) {
                        first_done.wait();
                    }
                    crossed = manager.try_cross(lease, 1);
                    if (order == Order::CrossFirst) {
                        first_done.count_down();
                    }
                });
                std::jthread advance([&] {
                    start.arrive_and_wait();
                    if (order == Order::CrossFirst) {
                        first_done.wait();
                    }
                    advanced = manager.advance_to(2);
                    if (order == Order::AdvanceFirst) {
                        first_done.count_down();
                    }
                });
            }
            CHECK(advanced == TimeResult::Advanced);
            CHECK(order != Order::CrossFirst || crossed);
            CHECK(order != Order::AdvanceFirst || !crossed);
            const auto after = manager.snapshot();
            CHECK(after.now == 2);
            CHECK(world.occupants(Z1).empty());
            if (crossed) {
                CHECK(after.zones.at(Z1) == ZoneState{Phase::Occupied, A, 1, 2, true});
                CHECK(after.agents.at(A) == AgentState{Stage::Authorized, Position::BeforeLine, Z1, lease, lease});
                ++cross_wins;
            } else {
                CHECK(after.zones.at(Z1) == ZoneState{Phase::Free, {}, 1, {}, false});
                CHECK(after.agents.at(A) == AgentState{});
                ++advance_wins;
            }
            unchanged(manager, false, [&] { return manager.try_cross(lease, 1); });
        }
    }
    std::cout << "T04 cross_wins=" << cross_wins << " expiry_wins=" << advance_wins
              << " forced_orders=2 free_races=32\n";
}

namespace {

enum class Action { Grant, Cross, Deliver, Advance, Read };
using Result = std::variant<std::optional<Lease>, bool, TimeResult, Snapshot>;

struct Call {
    Action action;
    AgentId contender = A;
    unsigned invocation = 0;
    unsigned response = 0;
    Result result{};
};

class History {
public:
    void invoke(Call& call) {
        const std::lock_guard lock(mutex_);
        call.invocation = ++clock_;
    }

    void respond(Call& call, Result result) {
        const std::lock_guard lock(mutex_);
        call.result = std::move(result);
        call.response = ++clock_;
    }

private:
    std::mutex mutex_;
    unsigned clock_ = 0;
};

// A small independent sequential oracle for the cases below. Start states,
// deadlines and allowed transitions are prescribed by the T12 fixtures.
Result apply(Snapshot& state, const Call& call, Lease lease) {
    auto& zone = state.zones.at(Z1);
    auto& client = state.agents.at(lease.agent);
    switch (call.action) {
        case Action::Grant: {
            if (zone.phase == Phase::Reserved) {
                return std::optional<Lease>{};
            }
            const Lease winner{call.contender, Z1, 1};
            state.agents.at(winner.agent) = {Stage::Reserved, Position::BeforeLine, Z1, winner, {}};
            zone = {Phase::Reserved, winner.agent, 1, 2, false};
            return std::optional{winner};
        }
        case Action::Cross:
            if (zone.phase == Phase::Occupied) {
                return false;
            }
            zone.phase = Phase::Occupied;
            client.stage = Stage::Authorized;
            client.traversal = lease;
            return true;
        case Action::Deliver:
            if (zone.phase == Phase::Free) {
                return false;
            }
            zone = {Phase::Free, {}, 1, {}, false};
            client.stage = Stage::Finished;
            return true;
        case Action::Advance:
            state.now = 3;
            state.agents.at(A) = {};
            state.agents.at(B) = {};
            state.zones.at(Z1) = {Phase::Free, {}, 1, {}, false};
            state.zones.at(Z2) = {Phase::Free, {}, 1, {}, false};
            return TimeResult::Advanced;
        case Action::Read:
            return state;
    }
    throw std::logic_error("unknown T12 action");
}

template<std::size_t N>
auto witness(const std::array<Call, N>& calls, const Snapshot& initial,
             const Snapshot& final, Lease lease) {
    for (const auto& call : calls) {
        CHECK(call.invocation > 0 && call.response > call.invocation);
    }
    std::array<std::size_t, N> order{};
    std::iota(order.begin(), order.end(), 0);
    do {
        auto state = initial;
        bool matches = true;
        for (std::size_t index = 0; index < N; ++index) {
            const auto& current = calls[order[index]];
            const auto later = order.begin() + index + 1;
            const auto violates_precedence = std::any_of(later, order.end(), [&](auto later_index) {
                return calls[later_index].response < current.invocation;
            });
            if (violates_precedence || apply(state, current, lease) != current.result) {
                matches = false;
                break;
            }
        }
        if (matches && state == final) {
            return std::optional{order};
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return std::optional<decltype(order)>{};
}

std::ostream& operator<<(std::ostream& out, const Lease& lease) {
    return out << lease.agent << '/' << lease.zone << '/' << lease.gen;
}

template<class Value>
void print_optional(std::ostream& out, const std::optional<Value>& value) {
    if (value) {
        out << *value;
    } else {
        out << '-';
    }
}

std::string describe(const Result& result) {
    std::ostringstream out;
    if (const auto* lease = std::get_if<std::optional<Lease>>(&result)) {
        print_optional(out, *lease);
    } else if (const auto* flag = std::get_if<bool>(&result)) {
        out << std::boolalpha << *flag;
    } else if (std::holds_alternative<TimeResult>(result)) {
        out << static_cast<int>(std::get<TimeResult>(result));
    } else {
        const auto& state = std::get<Snapshot>(result);
        out << "tick=" << state.now;
        for (const auto& [id, agent] : state.agents) {
            out << " agent=" << id << ',' << static_cast<int>(agent.stage)
                << ',' << static_cast<int>(agent.position) << ',';
            print_optional(out, agent.requested);
            out << ',';
            print_optional(out, agent.token);
            out << ',';
            print_optional(out, agent.traversal);
        }
        for (const auto& [id, zone] : state.zones) {
            out << " zone=" << id << ',' << static_cast<int>(zone.phase) << ',';
            print_optional(out, zone.holder);
            out << ',' << zone.gen << ',';
            print_optional(out, zone.deadline);
            out << ',' << zone.expired;
        }
    }
    return out.str();
}

template<std::size_t N>
void verify_history(std::string_view label, const std::array<Call, N>& calls,
                    const Snapshot& initial, const Snapshot& final, Lease lease) {
    const auto order = witness(calls, initial, final, lease);
    std::cout << "T12 " << label << " lease=" << lease << '\n'
              << "  initial {" << describe(initial) << "}\n";
    for (std::size_t id = 0; id < N; ++id) {
        const auto& call = calls[id];
        std::cout << "  call=" << id << " action=" << static_cast<int>(call.action)
                  << " contender=" << call.contender << " inv=" << call.invocation
                  << " rsp=" << call.response << " result={" << describe(call.result) << "}\n";
    }
    std::cout << "  final {" << describe(final) << "}\n";
    CHECK(order);
    std::cout << "  witness";
    for (const auto id : *order) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
}

template<class Execute>
auto race_pair(Action action, Execute execute, ReservationManager& manager) {
    std::array calls{Call{action, A}, Call{action, B}, Call{Action::Read}, Call{Action::Read}};
    History history;
    std::barrier invoked(3);
    const auto invoke = [&](std::size_t index, bool first_call) {
        auto& call = calls[index];
        history.invoke(call);
        if (first_call) {
            invoked.arrive_and_wait();
        }
        history.respond(call, call.action == Action::Read ? Result{manager.snapshot()} : execute(call));
    };
    {
        std::jthread first([&] { invoke(0, true); });
        std::jthread second([&] { invoke(1, true); });
        std::jthread reader([&] { invoke(2, true); invoke(3, false); });
    }
    return calls;
}

Snapshot queued_state() {
    constexpr AgentState waiting{Stage::Waiting, Position::BeforeLine, Z1, {}, {}};
    return {0, {{A, waiting}, {B, waiting}}, {{Z1, {}}, {Z2, {}}}};
}

void pending_response() {
    ReservationManager manager({A, B}, {Z1, Z2});
    CHECK(manager.request(A, Z1) == RequestResult::Queued);
    CHECK(manager.request(B, Z1) == RequestResult::Queued);
    const auto initial = queued_state();
    constexpr Lease lease{A, Z1, 1};
    std::array calls{Call{Action::Grant, A}, Call{Action::Read}};
    History history;
    std::latch committed(1);
    std::latch read_responded(1);
    {
        std::jthread client([&] {
            // Capture the caller-visible command interval. The wrapper delays
            // its response after the manager commits, outside the manager lock.
            history.invoke(calls[0]);
            const auto result = manager.try_grant(A, 2);
            committed.count_down();
            read_responded.wait();
            history.respond(calls[0], result);
        });
        committed.wait();
        history.invoke(calls[1]);
        history.respond(calls[1], manager.snapshot());
        read_responded.count_down();
    }
    CHECK(calls[1].response < calls[0].response);
    CHECK(std::get<Snapshot>(calls[1].result).agents.at(A).token == lease);
    verify_history("grant visible before caller receives response", calls, initial, manager.snapshot(), lease);

    // The same read becomes impossible if it completed before grant invocation.
    auto impossible = calls;
    impossible[1].invocation = 1;
    impossible[1].response = 2;
    impossible[0].invocation = 3;
    impossible[0].response = 4;
    CHECK(!witness(impossible, initial, manager.snapshot(), lease));
    std::cout << "T12 negative history rejected: read completed before grant invocation\n";
}

void batch_recovery() {
    ReservationManager manager({A, B}, {Z1, Z2});
    const auto first = grant(manager, A, Z1, 2);
    const auto second = grant(manager, B, Z2, 2);
    const Snapshot initial{0,
        {{A, {Stage::Reserved, Position::BeforeLine, Z1, first, {}}},
         {B, {Stage::Reserved, Position::BeforeLine, Z2, second, {}}}},
        {{Z1, {Phase::Reserved, A, 1, 2, false}}, {Z2, {Phase::Reserved, B, 1, 2, false}}}};
    std::array calls{Call{Action::Advance}, Call{Action::Read}, Call{Action::Read}};
    History history;
    std::barrier invoked(2);
    {
        std::jthread advance([&] {
            history.invoke(calls[0]);
            invoked.arrive_and_wait();
            history.respond(calls[0], manager.advance_to(3));
        });
        std::jthread reader([&] {
            for (const auto id : {1, 2}) {
                history.invoke(calls[id]);
                if (id == 1) {
                    invoked.arrive_and_wait();
                }
                history.respond(calls[id], manager.snapshot());
            }
        });
    }
    verify_history("atomic recovery of two zones", calls, initial, manager.snapshot(), first);
    auto torn = calls;
    auto invalid = initial;
    invalid.zones.at(Z1) = {Phase::Free, {}, 1, {}, false};
    invalid.agents.at(A) = {};
    torn[1].result = invalid;
    CHECK(!witness(torn, initial, manager.snapshot(), first));
    std::cout << "T12 negative history rejected: partial recovery snapshot\n";
}

}  // namespace

void linearization() {
    std::cout << "T12 actions Grant=0 Cross=1 Deliver=2 Advance=3 Read=4; "
                 "agents A=1 B=2; zone fields id,phase,holder,gen,deadline,expired; "
                 "agent fields id,stage,position,requested,token,traversal; "
                 "phase Free=0 Reserved=1 Occupied=2; "
                 "stage Ready=0 Waiting=1 Reserved=2 Authorized=3 Inside=4 AwaitAck=5 Finished=6; "
                 "position BeforeLine=0 InZone=1 Exited=2; Advanced=2\n";
    pending_response();
    for (int trial = 0; trial < 8; ++trial) {
        ReservationManager manager({A, B}, {Z1, Z2});
        ChassisWorld world;
        CHECK(manager.request(A, Z1) == RequestResult::Queued);
        CHECK(manager.request(B, Z1) == RequestResult::Queued);

        auto expected = queued_state();
        const auto grants = race_pair(Action::Grant, [&](const Call& call) {
            return Result{manager.try_grant(call.contender, 2)};
        }, manager);
        const auto first = std::get<std::optional<Lease>>(grants[0].result);
        const auto second = std::get<std::optional<Lease>>(grants[1].result);
        CHECK(first.has_value() != second.has_value());
        const auto lease = first ? *first : *second;
        verify_history("contested grant", grants, expected, manager.snapshot(), lease);
        static_cast<void>(apply(expected, first ? grants[0] : grants[1], lease));

        const auto crosses = race_pair(Action::Cross, [&](const Call&) {
            return Result{manager.try_cross(lease, 0)};
        }, manager);
        CHECK(std::get<bool>(crosses[0].result) != std::get<bool>(crosses[1].result));
        verify_history("one authorization", crosses, expected, manager.snapshot(), lease);
        world.observe_authorized_entry(manager, lease);
        world.assert_agreement(manager.snapshot());
        const auto ack = world.leave(manager, lease);
        world.assert_agreement(manager.snapshot());
        CHECK(manager.observe_exit(lease) == ack);
        expected.zones.at(Z1).phase = Phase::Occupied;
        expected.agents.at(lease.agent) = {Stage::AwaitAck, Position::Exited, Z1, {}, lease};

        const auto deliveries = race_pair(Action::Deliver, [&](const Call&) {
            return Result{manager.deliver(ack)};
        }, manager);
        CHECK(std::get<bool>(deliveries[0].result) != std::get<bool>(deliveries[1].result));
        verify_history("one release", deliveries, expected, manager.snapshot(), lease);
        batch_recovery();
    }
}

}  // namespace aegis::test
