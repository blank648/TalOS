#pragma once

#include "talos_core/obs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <tuple>
#include <utility>

namespace obs_builder {

// Match the chassis-centred lane projections and tie breaks in select_neighbors_k.
inline std::vector<talos_core::Agent> select_five_way_neighbors(
    const talos_core::Agent& ego, std::span<const talos_core::Agent> others,
    const talos_core::MapSpec& map) {
    static const auto normals = [] {
        std::array<talos_core::Vec2, 5> result{};
        for (std::size_t k = 0; k < result.size(); ++k) {
            const double angle = -2 * std::numbers::pi * k / 5;
            result[k] = {std::cos(angle), std::sin(angle)};
        }
        return result;
    }();
    constexpr double tolerance = 1e-12;
    struct Lane {
        std::size_t arm;
        double along;
        bool exited = false;
    };
    struct Lanes {
        std::optional<Lane> in, out;
    };
    const auto classify = [&](const talos_core::OBB2D& box) {
        Lanes lanes;
        const double c = std::cos(box.yaw), s = std::sin(box.yaw);
        for (std::size_t k = 0; k < normals.size(); ++k) {
            const auto [nx, ny] = normals[k];
            const double along = box.cx * nx + box.cy * ny;
            if (along < map.b) continue;
            const double side = box.cx * -ny + box.cy * nx;
            const double forward = c * nx + s * ny;
            if (!lanes.in && 0 <= side && side <= map.w && -forward > tolerance) {
                lanes.in = Lane{k, along};
            }
            if (!lanes.out && -map.w <= side && side <= 0 && forward > tolerance) {
                const double extent = (box.length * forward + box.width * std::abs(c * -ny + s * nx)) / 2;
                lanes.out = Lane{k, along, along - extent > map.b + tolerance};
            }
        }
        return lanes;
    };

    using Key = std::pair<double, int>;
    const auto origin = ego.footprint(map);
    const auto [ego_in, ego_out] = classify(origin);
    std::array<std::optional<Key>, normals.size()> heads{};
    if (ego_in) heads[ego_in->arm] = Key{ego_in->along, ego.agent_id};
    std::optional<Key> inbound_leader, outbound_leader;
    struct Candidate {
        const talos_core::Agent* agent;
        Lanes lanes;
        double distance;
    };
    std::vector<Candidate> candidates;
    for (const auto& peer : others) {
        if (peer.agent_id == ego.agent_id) continue;
        const auto box = peer.footprint(map);
        const auto [in, out] = classify(box);
        if (in) {
            const Key key{in->along, peer.agent_id};
            auto& head = heads[in->arm];
            if (!head || key < *head) head = key;
            if (ego_in && in->arm == ego_in->arm && in->along < ego_in->along &&
                (!inbound_leader || key > *inbound_leader)) {
                inbound_leader = key;
            }
        }
        if (out && ego_out && out->arm == ego_out->arm && out->along > ego_out->along) {
            const Key key{out->along, peer.agent_id};
            if (!outbound_leader || key < *outbound_leader) outbound_leader = key;
        }
        candidates.push_back({&peer, {in, out}, std::hypot(box.cx - origin.cx, box.cy - origin.cy)});
    }

    // Heads and leaders are computed before the radius cutoff, even if they are out of range.
    std::erase_if(candidates, [&](const Candidate& candidate) {
        if (candidate.distance > 6.0) return true;
        const auto id = candidate.agent->agent_id;
        const auto& [in, out] = candidate.lanes;
        if (in) {
            const Key key{in->along, id};
            if (key != heads[in->arm] && key != inbound_leader) return true;
        }
        return out && out->exited && Key{out->along, id} != outbound_leader;
    });
    // Match Python's stable sort when both distance and agent ID are equal.
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.distance, a.agent->agent_id) < std::tie(b.distance, b.agent->agent_id);
    });
    std::vector<talos_core::Agent> selected;
    for (const auto& candidate : candidates) {
        selected.push_back(*candidate.agent);
        if (selected.size() == 3) break;
    }
    return selected;
}

}  // namespace obs_builder
