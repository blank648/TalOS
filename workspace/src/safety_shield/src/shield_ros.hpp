#pragma once

#include "talos_core/geometric_priority.hpp"

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace safety_shield {

inline constexpr char zone_name[] = "Z1";

inline rclcpp::QoS event_qos() {
    return rclcpp::QoS(rclcpp::KeepAll()).reliable();
}

inline std::uint32_t agent_id(std::int64_t value) {
    if (value < 0 || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("agent IDs must fit uint32");
    }
    return static_cast<std::uint32_t>(value);
}

inline talos_core::Arm entry_arm(const std::string& value) {
    using talos_core::Arm;
    if (value == "N") return Arm::North;
    if (value == "E") return Arm::East;
    if (value == "S") return Arm::South;
    if (value == "W") return Arm::West;
    throw std::invalid_argument("entry_arm must be N, E, S or W");
}

inline talos_core::Arm first_clockwise(const std::string& quadrant) {
    using talos_core::Arm;
    if (quadrant == "NE") return Arm::East;
    if (quadrant == "SE") return Arm::South;
    if (quadrant == "SW") return Arm::West;
    if (quadrant == "NW") return Arm::North;
    throw std::invalid_argument("landmark_quadrant must be NE, SE, SW or NW");
}

inline bool finite_pose(talos_core::Pose2D pose) {
    return std::isfinite(pose.x) && std::isfinite(pose.y) && std::isfinite(pose.theta);
}

inline std::optional<talos_core::Pose2D> map_pose(const geometry_msgs::msg::PoseWithCovarianceStamped& msg) {
    if (msg.header.frame_id != "map") {
        return std::nullopt;
    }
    const auto& position = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    const double squared_norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!std::isfinite(squared_norm) || squared_norm <= 0) {
        return std::nullopt;
    }
    const double yaw = std::atan2(2 * (q.w * q.z + q.x * q.y),
                                  squared_norm - 2 * (q.y * q.y + q.z * q.z));
    const talos_core::Pose2D pose{position.x, position.y, yaw};
    return finite_pose(pose) ? std::optional{pose} : std::nullopt;
}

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

}  // namespace safety_shield
