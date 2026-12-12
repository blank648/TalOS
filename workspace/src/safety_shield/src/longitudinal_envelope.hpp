#pragma once

#include "talos_core/geometric_priority.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace safety_shield {

// VEH-1 parameters from thesis/configs/{robot,sim}.yaml. The envelope uses
// the model's integration step, independent of the adapter publishing rate.
inline constexpr double vehicle_dt = 0.02;
inline constexpr double tau_v = 0.30;
inline constexpr double wheelbase = 0.180;
inline constexpr double max_steer_cmd = 0.4614;
inline constexpr double steer_gain = 1.0;
inline constexpr double sigma_max = 0.15;
inline constexpr double comfort_decel = 0.8;
inline constexpr double follow_gap = 0.25;
inline constexpr double stop_clearance = 0.03;

inline double inbound_heading(talos_core::Arm arm) {
    using talos_core::Arm;
    constexpr double pi = std::numbers::pi_v<double>;
    switch (arm) {
        case Arm::North: return -pi / 2;
        case Arm::East: return pi;
        case Arm::South: return pi / 2;
        case Arm::West: return 0.0;
    }
    return 0.0;
}

inline double longitudinal_separation(talos_core::Pose2D ego, talos_core::Pose2D leader,
                                      double heading) {
    return (leader.x - ego.x) * std::cos(heading) + (leader.y - ego.y) * std::sin(heading);
}

inline double bumper_gap(talos_core::Pose2D ego, talos_core::Pose2D leader, double heading) {
    using World = talos_core::IntersectionGeometry;
    const double ego_angle = ego.theta - heading;
    const double leader_angle = leader.theta - heading;
    return longitudinal_separation(ego, leader, heading)
        - (World::chassis_offset + World::footprint_length / 2) * std::cos(ego_angle)
        - (World::footprint_length / 2 - World::chassis_offset) * std::cos(leader_angle)
        - World::footprint_width / 2 * (std::abs(std::sin(ego_angle)) + std::abs(std::sin(leader_angle)));
}

inline double coast_distance(double v_act) {
    return v_act * (vehicle_dt / std::expm1(vehicle_dt / tau_v));
}

inline double front_motion_factor() {
    using World = talos_core::IntersectionGeometry;
    const double curvature = std::tan(steer_gain * max_steer_cmd + 0.2 * sigma_max) / wheelbase;
    const double front = World::chassis_offset + World::footprint_length / 2;
    return std::hypot(1 + curvature * World::footprint_width / 2, curvature * front);
}

inline double brake_limit(double space, double coast) {
    static const double factor = front_motion_factor();
    const double headroom = std::max(0.0, space / factor - coast);
    const double profile = std::sqrt(2 * comfort_decel * headroom);
    return std::min(profile, headroom / vehicle_dt) / (1 + 2 * sigma_max);
}

inline double follow_limit(talos_core::Pose2D ego, talos_core::Pose2D leader,
                           double heading, double coast, double leader_v_act) {
    const double gap = bumper_gap(ego, leader, heading);
    if (gap < follow_gap + coast - coast_distance(leader_v_act)) {
        return 0.0;
    }
    return brake_limit(gap - follow_gap, coast);
}

inline double stop_limit(double stop_distance, double coast) {
    return stop_distance < 0.0 ? 0.0 : brake_limit(stop_distance - stop_clearance, coast);
}

}  // namespace safety_shield
