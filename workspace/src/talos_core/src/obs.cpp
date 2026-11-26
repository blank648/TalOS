#include "talos_core/obs.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <tuple>

namespace talos_core {

OBB2D Agent::footprint(const MapSpec& map) const {
    return {base.x + map.chassis_offset * std::cos(base.theta),
            base.y + map.chassis_offset * std::sin(base.theta), base.theta, map.length, map.width};
}

namespace {

Vec2 in_body(double x, double y, double c, double s) {
    return {c * x + s * y, -s * x + c * y};
}

Vec2 velocity(const Agent& agent) {
    if (agent.velocity_world) return *agent.velocity_world;
    return {agent.speed * std::cos(agent.base.theta), agent.speed * std::sin(agent.base.theta)};
}

// Right-hand traffic. Project chassis centre onto each outward arm and
// its right normal. An inbound vehicle in the adjacent lane has no exit lane.
constexpr std::array<Vec2, 4> outward{{{1,0}, {0,1}, {-1,0}, {0,-1}}};
struct Lane {
    int arm = -1;
    double along = 0;
    bool exited = false;
};

Lane outbound_lane(const OBB2D& box, const MapSpec& map) {
    for (int arm = 0; arm < 4; ++arm) {
        auto [dx, dy] = outward[arm];
        const double along = dx * box.cx + dy * box.cy;
        const double right = dy * box.cx - dx * box.cy;
        const double forward = dx * std::cos(box.yaw) + dy * std::sin(box.yaw);
        if (along < map.b || right < 0 || right > map.w || forward <= 1e-12) continue;
        const double lateral = dy * std::cos(box.yaw) - dx * std::sin(box.yaw);
        const double rear_extent = (box.length * forward + box.width * std::abs(lateral)) / 2;
        // On this arm the transverse extent is inside the plaza width.
        // Touching its edge is still an intersection (WORLD-1).
        return {arm, along, along - rear_extent > map.b + 1e-12};
    }
    return {};
}

// Inbound lane upstream of Z1 (WORLD-1): right in [-w, 0] of the outbound lane,
// travelling toward the plaza. Returns the arm and chassis `along`, or arm -1.
Lane inbound_lane(const OBB2D& box, const MapSpec& map) {
    for (int arm = 0; arm < 4; ++arm) {
        auto [dx, dy] = outward[arm];
        const double along = dx * box.cx + dy * box.cy;
        const double lateral = -dy * box.cx + dx * box.cy;
        const double toward = -(dx * std::cos(box.yaw) + dy * std::sin(box.yaw));
        if (along < map.b || lateral < 0 || lateral > map.w || toward <= 1e-12) continue;
        return {arm, along, false};
    }
    return {};
}

struct Candidate {
    const Agent* agent;
    Lane lane;
    Lane inbound;
    double distance;
};

}  // namespace

std::vector<Agent> select_neighbors(const Agent& ego, std::span<const Agent> others,
                                    const MapSpec& map_spec) {
    const auto origin = ego.footprint(map_spec);
    const auto ego_lane = outbound_lane(origin, map_spec);
    std::vector<Candidate> candidates;
    const Agent* leader = nullptr;
    double leader_along = 0;
    const auto ego_in = inbound_lane(origin, map_spec);
    // Physical head of each inbound column (ego included) and ego's immediate inbound leader.
    std::array<const Agent*, 4> head{};
    std::array<double, 4> head_along{};
    const Agent* in_leader = nullptr;
    double in_leader_along = 0;
    const auto pick_head = [&](const Agent& a, const Lane& in) {
        if (in.arm >= 0 && (!head[in.arm] ||
            std::tie(in.along, a.agent_id) < std::tie(head_along[in.arm], head[in.arm]->agent_id))) {
            head[in.arm] = &a;
            head_along[in.arm] = in.along;
        }
    };
    pick_head(ego, ego_in);
    for (const auto& other : others) {
        if (other.agent_id == ego.agent_id) continue;
        const auto in = inbound_lane(other.footprint(map_spec), map_spec);
        pick_head(other, in);
        if (ego_in.arm >= 0 && in.arm == ego_in.arm && in.along < ego_in.along &&
            (!in_leader || std::tie(in.along, other.agent_id) > std::tie(in_leader_along, in_leader->agent_id))) {
            in_leader = &other;
            in_leader_along = in.along;
        }
    }
    for (const auto& other : others) {
        if (other.agent_id == ego.agent_id) continue;
        const auto box = other.footprint(map_spec);
        const auto lane = outbound_lane(box, map_spec);
        const auto inbound = inbound_lane(box, map_spec);
        if (ego_lane.arm >= 0 && ego_lane.arm == lane.arm && lane.along > ego_lane.along &&
            (!leader || std::tie(lane.along, other.agent_id) < std::tie(leader_along, leader->agent_id))) {
            leader = &other;
            leader_along = lane.along;
        }
        const double distance = std::hypot(box.cx - origin.cx, box.cy - origin.cy);
        if (distance <= 6.0) candidates.push_back({&other, lane, inbound, distance});
    }
    std::erase_if(candidates, [&](const Candidate& candidate) {
        if (candidate.inbound.arm >= 0 && candidate.agent != head[candidate.inbound.arm] &&
            candidate.agent != in_leader) return true;
        return candidate.lane.exited && candidate.agent != leader;
    });
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.distance, a.agent->agent_id) < std::tie(b.distance, b.agent->agent_id);
    });
    std::vector<Agent> selected;
    for (const auto& candidate : candidates) {
        selected.push_back(*candidate.agent);
        if (selected.size() == 3) break;
    }
    return selected;
}

Obs56Result build_obs56(const Agent& ego, std::span<const Agent> others, const MapSpec& map_spec,
                        Pose2D goal, const std::array<double, 5>& proprioception,
                        const Scan360& phys, const Scan360& virt, double r_max) {
    Obs56Result result;
    auto& obs = result.values;
    std::copy(proprioception.begin(), proprioception.end(), obs.begin());
    const double c = std::cos(ego.base.theta), s = std::sin(ego.base.theta);
    const auto target = in_body(goal.x - ego.base.x, goal.y - ego.base.y, c, s);
    obs[5] = target[0];
    obs[6] = target[1];
    constexpr double pi = std::numbers::pi;
    const double angle = std::remainder(goal.theta - ego.base.theta, 2 * pi);
    obs[7] = angle <= -pi ? pi : angle;
    const auto sectors = decimate36(compose_scan(phys, virt), r_max);
    std::copy(sectors.begin(), sectors.end(), obs.begin() + 8);
    const auto ego_v = velocity(ego);
    std::size_t index = 44;
    for (const auto& other : select_neighbors(ego, others, map_spec)) {
        const auto box = other.footprint(map_spec);
        const auto pos = in_body(box.cx - ego.base.x, box.cy - ego.base.y, c, s);
        const auto v = velocity(other);
        const auto dv = in_body(v[0] - ego_v[0], v[1] - ego_v[1], c, s);
        for (double value : {pos[0], pos[1], dv[0], dv[1]}) obs[index++] = value;
    }
    return result;
}

}  // namespace talos_core
