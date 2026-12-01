#include "reservation_manager.hpp"

#include <stdexcept>
#include <utility>

namespace aegis {
namespace {

bool holds(const ZoneState& zone, Lease lease, Phase phase) {
    return zone.phase == phase && zone.holder == lease.agent && zone.gen == lease.gen;
}

void release(ZoneState& zone) {
    const auto generation = zone.gen;
    zone = {};
    zone.gen = generation;
}

}  // namespace

ReservationManager::ReservationManager(std::vector<AgentId> agents,
                                       std::vector<ZoneId> zones,
                                       Generation generation_limit)
    : generation_limit_(generation_limit) {
    if (agents.empty() || zones.empty() || generation_limit == 0) {
        throw std::invalid_argument("AEGIS requires agents, zones and a positive generation limit");
    }
    for (const auto agent : agents) {
        if (!state_.agents.try_emplace(agent).second) {
            throw std::invalid_argument("duplicate agent");
        }
    }
    for (const auto zone : zones) {
        if (!state_.zones.try_emplace(zone).second) {
            throw std::invalid_argument("duplicate zone");
        }
    }
}

#ifdef AEGIS_TEST_EXPIRY_FAULT
ReservationManager::ReservationManager(std::vector<AgentId> agents,
                                       std::vector<ZoneId> zones,
                                       Generation generation_limit, TestFault)
    : ReservationManager(std::move(agents), std::move(zones), generation_limit) {
    release_on_occupied_expiry_ = true;
}
#endif

RequestResult ReservationManager::request(AgentId agent, ZoneId zone) {
    const std::lock_guard lock(mutex_);
    const auto found = state_.agents.find(agent);
    if (found == state_.agents.end() || !state_.zones.contains(zone)) {
        return RequestResult::InvalidId;
    }
    auto& client = found->second;
    if (client.stage == Stage::Waiting && client.requested == zone) {
        return RequestResult::AlreadyQueued;
    }
    if (client.stage != Stage::Ready) {
        return RequestResult::Busy;
    }
    client.requested = zone;
    client.stage = Stage::Waiting;
    return RequestResult::Queued;
}

std::optional<Lease> ReservationManager::try_grant(AgentId agent, Tick ttl) {
    const std::lock_guard lock(mutex_);
    const auto found = state_.agents.find(agent);
    if (found == state_.agents.end() || found->second.stage != Stage::Waiting ||
        ttl == 0 || ttl > std::numeric_limits<Tick>::max() - state_.now) {
        return std::nullopt;
    }
    auto& client = found->second;
    const auto zone_id = *client.requested;
    auto& zone = state_.zones.at(zone_id);
    if (zone.phase != Phase::Free || zone.gen == generation_limit_) {
        return std::nullopt;
    }
    const Lease lease{agent, zone_id, zone.gen + 1};
    zone = {Phase::Reserved, agent, lease.gen, state_.now + ttl, false};
    client.token = lease;
    client.stage = Stage::Reserved;
    return lease;
}

TimeResult ReservationManager::advance_to(Tick now) {
    const std::lock_guard lock(mutex_);
    if (now < state_.now) {
        return TimeResult::Backwards;
    }
    if (now == state_.now) {
        return TimeResult::Unchanged;
    }
    state_.now = now;
    for (auto& [id, zone] : state_.zones) {
        if (!zone.deadline || *zone.deadline > now || zone.expired) {
            continue;
        }
        if (zone.phase == Phase::Reserved) {
            state_.agents.at(*zone.holder) = {};
            release(zone);
            continue;
        }
#ifdef AEGIS_TEST_EXPIRY_FAULT
        if (release_on_occupied_expiry_) {
            release(zone);
            continue;
        }
#endif
        zone.expired = true;
    }
    return TimeResult::Advanced;
}

bool ReservationManager::try_cross(Lease lease, Tick tick) {
    const std::lock_guard lock(mutex_);
    const auto agent = state_.agents.find(lease.agent);
    const auto zone = state_.zones.find(lease.zone);
    if (agent == state_.agents.end() || zone == state_.zones.end() || tick != state_.now) {
        return false;
    }
    auto& client = agent->second;
    auto& slot = zone->second;
    if (client.stage != Stage::Reserved || client.position != Position::BeforeLine ||
        client.requested != lease.zone || client.token != lease ||
        !holds(slot, lease, Phase::Reserved) || slot.expired ||
        !slot.deadline || tick >= *slot.deadline) {
        return false;
    }
    slot.phase = Phase::Occupied;
    client.traversal = lease;
    client.stage = Stage::Authorized;
    return true;
}

AgentState* ReservationManager::occupied_traversal(Lease lease) {
    const auto agent = state_.agents.find(lease.agent);
    const auto zone = state_.zones.find(lease.zone);
    if (agent == state_.agents.end() || zone == state_.zones.end() ||
        !holds(zone->second, lease, Phase::Occupied) || agent->second.traversal != lease) {
        return nullptr;
    }
    return &agent->second;
}

bool ReservationManager::observe_entry(Lease lease) {
    const std::lock_guard lock(mutex_);
    auto* client = occupied_traversal(lease);
    if (!client || client->stage != Stage::Authorized) {
        return false;
    }
    client->position = Position::InZone;
    client->stage = Stage::Inside;
    return true;
}

std::optional<ExitAck> ReservationManager::observe_exit(Lease lease) {
    const std::lock_guard lock(mutex_);
    auto* client = occupied_traversal(lease);
    if (!client || (client->stage != Stage::Inside && client->stage != Stage::AwaitAck)) {
        return std::nullopt;
    }
    if (client->stage == Stage::Inside) {
        client->position = Position::Exited;
        client->token.reset();
        client->stage = Stage::AwaitAck;
    }
    return ExitAck{lease.agent, lease.zone, lease.gen};
}

bool ReservationManager::deliver(ExitAck ack) {
    const std::lock_guard lock(mutex_);
    auto* client = occupied_traversal({ack.agent, ack.zone, ack.gen});
    if (!client || client->stage != Stage::AwaitAck || client->position != Position::Exited) {
        return false;
    }
    release(state_.zones.at(ack.zone));
    client->stage = Stage::Finished;
    return true;
}

bool ReservationManager::rearm(Lease lease) {
    const std::lock_guard lock(mutex_);
    const auto agent = state_.agents.find(lease.agent);
    if (agent == state_.agents.end() || !state_.zones.contains(lease.zone) ||
        agent->second.stage != Stage::Finished || agent->second.traversal != lease) {
        return false;
    }
    agent->second = {};
    return true;
}

Snapshot ReservationManager::snapshot() const {
    const std::lock_guard lock(mutex_);
    return state_;
}

std::vector<Lease> RoundRobinDispatcher::serve_round(Tick ttl) {
    const auto snapshot = manager_.snapshot();
    std::vector<Lease> grants;
    grants.reserve(snapshot.agents.size());
    auto agent = snapshot.agents.begin();
    for (std::size_t index = 0; index < next_start_; ++index) {
        ++agent;
    }
    for (std::size_t index = 0; index < snapshot.agents.size(); ++index) {
        if (agent->second.stage == Stage::Waiting) {
            if (auto lease = manager_.try_grant(agent->first, ttl)) {
                grants.push_back(*lease);
            }
        }
        if (++agent == snapshot.agents.end()) {
            agent = snapshot.agents.begin();
        }
    }
    next_start_ = (next_start_ + 1) % snapshot.agents.size();
    return grants;
}

}  // namespace aegis
