#pragma once

#include "talos_core/geometric_priority.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace safety_shield {

inline bool intersects_z1(talos_core::Pose2D pose) {
    using World = talos_core::IntersectionGeometry;
    using Vector = std::array<double, 2>;
    const Vector forward{std::cos(pose.theta), std::sin(pose.theta)};
    const Vector side{-forward[1], forward[0]};
    const Vector center{pose.x + World::chassis_offset * forward[0],
                        pose.y + World::chassis_offset * forward[1]};
    // Test the separating axes of the plaza square and the oriented footprint.
    const std::array<Vector, 4> axes{{{1, 0}, {0, 1}, forward, side}};
    const auto dot = [](Vector a, Vector b) { return a[0] * b[0] + a[1] * b[1]; };
    for (const auto axis : axes) {
        const double plaza_extent = World::b * (std::abs(axis[0]) + std::abs(axis[1]));
        const double footprint_extent = (World::footprint_length * std::abs(dot(axis, forward)) +
                                         World::footprint_width * std::abs(dot(axis, side))) / 2;
        if (std::abs(dot(center, axis)) > plaza_extent + footprint_extent + 1e-12) {
            return false;
        }
    }
    return true;
}

inline bool segment_intersects_z1(talos_core::Pose2D previous, talos_core::Pose2D current) {
    constexpr double b = talos_core::IntersectionGeometry::b;
    double enter = 0.0;
    double exit = 1.0;
    // Clip the segment parameter against each axis of the closed square.
    const auto clip = [&](double start, double end) {
        const double step = end - start;
        if (step == 0.0) {
            return std::abs(start) <= b;
        }
        const double first = (-b - start) / step;
        const double second = (b - start) / step;
        const auto [near, far] = std::minmax(first, second);
        enter = std::max(enter, near);
        exit = std::min(exit, far);
        return enter <= exit;
    };
    return clip(previous.x, current.x) && clip(previous.y, current.y);
}

inline std::optional<talos_core::Arm> outbound_arm(talos_core::Pose2D pose) {
    using talos_core::Arm;
    using World = talos_core::IntersectionGeometry;
    const auto on_lane = [](double along, double lateral) {
        return along >= World::b && 0.0 < lateral && lateral <= World::w;
    };
    if (on_lane(pose.y, pose.x)) return Arm::North;
    if (on_lane(pose.x, -pose.y)) return Arm::East;
    if (on_lane(-pose.y, -pose.x)) return Arm::South;
    if (on_lane(-pose.x, pose.y)) return Arm::West;
    return std::nullopt;
}

inline bool traversal_cleared_z1(talos_core::Arm entry, std::optional<talos_core::Pose2D> previous,
                                 talos_core::Pose2D current, bool seen_inside, bool has_exit_ack) {
    const auto exit = outbound_arm(current);
    return exit && *exit != entry && !intersects_z1(current) &&
        (seen_inside || has_exit_ack || (previous && segment_intersects_z1(*previous, current)));
}

}  // namespace safety_shield
