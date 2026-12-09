#pragma once

#include "talos_core/geometry.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace talos_core {

enum class Arm { North, East, South, West };

struct LaneAgent {
    std::uint32_t agent;
    Arm arm;
    Pose2D pose;
};

class IntersectionGeometry {
public:
    static constexpr double b = 1.40;
    static constexpr double A = 3.0;
    static constexpr double w = 0.50;
    static constexpr double d_line = 0.2455;
    static constexpr double d_app = 1.20;

    // The WORLD-1 / FRAMES-1 dimensions are measured from base_link.
    static constexpr double chassis_offset = 0.090;
    static constexpr double footprint_length = 0.259;
    static constexpr double footprint_width = 0.223;

    // With the landmark in NE, the first arm clockwise is east.
    explicit IntersectionGeometry(Arm first_clockwise = Arm::East);

    int rank(Arm arm) const;
    static std::optional<Arm> inbound_arm(Pose2D pose);
    static double front_to_stop_line(Arm arm, Pose2D pose);

private:
    Arm first_clockwise_;
};

class GeometricPriority {
public:
    explicit GeometricPriority(IntersectionGeometry world);

    std::vector<LaneAgent> heads_in_approach(std::span<const LaneAgent> agents) const;
    std::optional<std::uint32_t> select(std::span<const LaneAgent> agents,
                                        const std::map<std::uint32_t, std::string>& pending,
                                        std::string_view zone = "Z1") const;

private:
    IntersectionGeometry world_;
};

}  // namespace talos_core
