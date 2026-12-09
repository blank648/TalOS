#include "talos_core/geometric_priority.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace talos_core {
namespace {

using Vector = std::array<double, 2>;
constexpr std::array arms{Arm::North, Arm::East, Arm::South, Arm::West};
constexpr std::array<Vector, 4> outward{{{0, 1}, {1, 0}, {0, -1}, {-1, 0}}};
constexpr double geometry_tolerance = 1e-12;

double dot(Vector a, Vector b) {
    return a[0] * b[0] + a[1] * b[1];
}

Vector left(Vector vector) {
    return {-vector[1], vector[0]};
}

std::optional<double> along_inbound_lane(Arm arm, Pose2D pose) {
    const auto direction = outward[static_cast<std::size_t>(arm)];
    const Vector position{pose.x, pose.y};
    const double along = dot(position, direction);
    const double lateral = dot(position, left(direction));
    if (IntersectionGeometry::b <= along && along <= IntersectionGeometry::b + IntersectionGeometry::A &&
        0 < lateral && lateral <= IntersectionGeometry::w) {
        return along;
    }
    return std::nullopt;
}

}  // namespace

IntersectionGeometry::IntersectionGeometry(Arm first_clockwise)
    : first_clockwise_(first_clockwise) {}

int IntersectionGeometry::rank(Arm arm) const {
    return (static_cast<int>(arm) - static_cast<int>(first_clockwise_) + 4) % 4 + 1;
}

std::optional<Arm> IntersectionGeometry::inbound_arm(Pose2D pose) {
    for (const auto arm : arms) {
        if (along_inbound_lane(arm, pose)) {
            return arm;
        }
    }
    return std::nullopt;
}

double IntersectionGeometry::front_to_stop_line(Arm arm, Pose2D pose) {
    const Vector forward{std::cos(pose.theta), std::sin(pose.theta)};
    const auto direction = outward[static_cast<std::size_t>(arm)];
    const double front_offset = chassis_offset + footprint_length / 2;
    double projection = dot({pose.x, pose.y}, direction) + front_offset * dot(forward, direction);
    projection -= std::abs(dot(left(forward), direction)) * footprint_width / 2;
    const double distance = projection - (b + d_line);
    return std::abs(distance) <= geometry_tolerance ? 0.0 : distance;
}

GeometricPriority::GeometricPriority(IntersectionGeometry world) : world_(world) {}

std::vector<LaneAgent> GeometricPriority::heads_in_approach(std::span<const LaneAgent> agents) const {
    using Head = std::pair<double, const LaneAgent*>;
    std::map<Arm, Head> heads;
    for (const auto& agent : agents) {
        const auto along = along_inbound_lane(agent.arm, agent.pose);
        if (!along) {
            continue;
        }
        auto [current, inserted] = heads.try_emplace(agent.arm, *along, &agent);
        if (!inserted && *along < current->second.first) {
            current->second = {*along, &agent};
        } else if (!inserted && *along == current->second.first) {
            // Equal progress gives this arm no unique queue head.
            current->second.second = nullptr;
        }
    }

    std::vector<LaneAgent> eligible;
    for (const auto& [arm, head] : heads) {
        if (head.second) {
            const double gap = world_.front_to_stop_line(arm, head.second->pose);
            if (0 <= gap && gap <= world_.d_app + geometry_tolerance) {
                eligible.push_back(*head.second);
            }
        }
    }
    std::ranges::sort(eligible, {}, [this](const LaneAgent& agent) { return world_.rank(agent.arm); });
    return eligible;
}

std::optional<std::uint32_t> GeometricPriority::select(std::span<const LaneAgent> agents,
                                                       const std::map<std::uint32_t, std::string>& pending,
                                                       std::string_view zone) const {
    for (const auto& head : heads_in_approach(agents)) {
        const auto request = pending.find(head.agent);
        if (request != pending.end() && request->second == zone) {
            return head.agent;
        }
    }
    return std::nullopt;
}

}  // namespace talos_core
