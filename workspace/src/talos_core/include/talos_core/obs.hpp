#pragma once

#include "talos_core/geometry.hpp"

#include <optional>
#include <string_view>
#include <vector>

namespace talos_core {

struct MapSpec {
    double b = 1.40, w = 0.50;
    double chassis_offset = 0.090, length = 0.259, width = 0.223;
};

using Vec2 = std::array<double, 2>;

struct Agent {
    int agent_id;
    Pose2D base;
    double speed;
    std::optional<Vec2> velocity_world = std::nullopt;

    OBB2D footprint(const MapSpec& map) const;
};

struct Obs56Result {
    std::array<double, 56> values{};
    static constexpr std::string_view obs_version = "obs56-v1";
};

std::vector<Agent> select_neighbors(const Agent& ego, std::span<const Agent> others,
                                    const MapSpec& map_spec);

// All poses, velocities and scans refer to scan time. The caller supplies
// the five current tick scalars in OBS-1 order (measured twist, applied command).
Obs56Result build_obs56(const Agent& ego, std::span<const Agent> others, const MapSpec& map_spec,
                        Pose2D goal, const std::array<double, 5>& proprioception,
                        const Scan360& phys, const Scan360& virt, double r_max = 6.0);

}  // namespace talos_core
