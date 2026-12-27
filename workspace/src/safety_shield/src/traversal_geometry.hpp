#pragma once

#include "talos_core/geometric_priority.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace safety_shield {

using talos_core::Pose2D;
using ArmIndex = std::size_t;
using Vector = std::array<double, 2>;
inline constexpr double geometry_tolerance = 1e-12;

enum class Topology { FourWay, ThreeWay, FiveWay };

inline Topology parse_topology(std::string_view value) {
    if (value == "4way") return Topology::FourWay;
    if (value == "3way") return Topology::ThreeWay;
    if (value == "5way") return Topology::FiveWay;
    throw std::invalid_argument("topology must be 4way, 3way or 5way");
}

inline double dot(Vector a, Vector b) {
    return a[0] * b[0] + a[1] * b[1];
}

inline Vector left(Vector v) {
    return {-v[1], v[0]};
}

class TopologyGeometry {
public:
    using Vehicle = talos_core::IntersectionGeometry;
    static constexpr double d_app = Vehicle::d_app;

    explicit TopologyGeometry(Topology topology = Topology::FourWay, std::string_view variant = "")
        : b_(topology == Topology::FiveWay ? 2.00 : Vehicle::b) {
        constexpr double pi = std::numbers::pi;
        switch (topology) {
            case Topology::FourWay:
                arms_ = {"N", "E", "S", "W"};
                normals_ = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
                // Index variants by the arm that ranks first.
                variants_ = {"NW", "NE", "SE", "SW"};
                break;
            case Topology::ThreeWay:
                arms_ = {"E", "S", "W"};
                normals_ = {{1, 0}, {0, -1}, {-1, 0}};
                variants_ = {"NE", "SE", "SW"};
                break;
            case Topology::FiveWay:
                arms_ = variants_ = {"0", "1", "2", "3", "4"};
                for (ArmIndex k = 0; k < arms_.size(); ++k) {
                    const double angle = -2 * pi * k / 5;
                    normals_.push_back({std::cos(angle), std::sin(angle)});
                    const double vertex_angle = (2 * k + 1) * pi / 5;
                    const double radius = b_ / std::cos(pi / 5);
                    polygon_.push_back({radius * std::cos(vertex_angle), radius * std::sin(vertex_angle)});
                }
                break;
        }
        const auto first = std::ranges::find(variants_, variant.empty() ?
            default_variant(topology) : variant);
        if (first == variants_.end()) {
            throw std::invalid_argument("landmark_quadrant is invalid for the selected topology");
        }
        first_arm_ = first - variants_.begin();

        if (polygon_.empty()) {
            polygon_ = {{-b_, -b_}, {b_, -b_}, {b_, b_}, {-b_, b_}};
        }
        for (std::size_t k = 0; k < polygon_.size(); ++k) {
            const auto a = polygon_[k], b = polygon_[(k + 1) % polygon_.size()];
            const double dx = b[0] - a[0], dy = b[1] - a[1];
            const double length = std::hypot(dx, dy);
            edge_bounds_.push_back(axis_bounds({-dy / length, dx / length}));
        }
    }

    static const char* default_entry(Topology topology) {
        return topology == Topology::FiveWay ? "0" : "W";
    }

    static const char* default_variant(Topology topology) {
        return topology == Topology::FiveWay ? "0" : "NE";
    }

    ArmIndex entry_arm(std::string_view name) const {
        const auto arm = std::ranges::find(arms_, name);
        if (arm == arms_.end()) {
            throw std::invalid_argument("entry_arm is invalid for the selected topology");
        }
        return arm - arms_.begin();
    }

    int rank(ArmIndex arm) const {
        return 1 + (arm + arms_.size() - first_arm_) % arms_.size();
    }

    std::optional<double> inbound_progress(ArmIndex arm, Pose2D pose) const {
        const auto normal = normals_[arm];
        const Vector point{pose.x, pose.y};
        const double along = dot(point, normal);
        const double side = dot(point, left(normal));
        if (b_ <= along && along <= b_ + Vehicle::A && 0 < side && side <= Vehicle::w) {
            return along;
        }
        return std::nullopt;
    }

    std::optional<ArmIndex> inbound_arm(Pose2D pose) const {
        for (ArmIndex arm = 0; arm < arms_.size(); ++arm) {
            if (inbound_progress(arm, pose)) return arm;
        }
        return std::nullopt;
    }

    std::optional<ArmIndex> outbound_arm(Pose2D pose) const {
        const Vector point{pose.x, pose.y};
        for (ArmIndex arm = 0; arm < arms_.size(); ++arm) {
            const auto normal = normals_[arm];
            const double side = dot(point, left(normal));
            if (dot(point, normal) >= b_ && -Vehicle::w <= side && side < 0) return arm;
        }
        return std::nullopt;
    }

    double inbound_heading(ArmIndex arm) const {
        const auto [nx, ny] = normals_[arm];
        const double heading = std::atan2(-ny, -nx);
        return heading == -std::numbers::pi ? std::numbers::pi : heading;
    }

    double front_to_stop_line(ArmIndex arm, Pose2D pose) const {
        constexpr double front = Vehicle::chassis_offset + Vehicle::footprint_length / 2;
        const auto normal = normals_[arm];
        const Vector forward{std::cos(pose.theta), std::sin(pose.theta)};
        const double distance = dot({pose.x, pose.y}, normal) + front * dot(forward, normal)
            - Vehicle::footprint_width / 2 * std::abs(dot(left(forward), normal)) - (b_ + Vehicle::d_line);
        return std::abs(distance) <= geometry_tolerance ? 0.0 : distance;
    }

    bool intersects_z1(Pose2D pose) const {
        const Vector forward{std::cos(pose.theta), std::sin(pose.theta)};
        const auto side = left(forward);
        const Vector center{pose.x + Vehicle::chassis_offset * forward[0],
                            pose.y + Vehicle::chassis_offset * forward[1]};
        const auto separated = [&](const AxisBounds& bounds, double extent) {
            const double projection = dot(bounds.axis, center);
            return projection + extent < bounds.lower - geometry_tolerance ||
                   projection - extent > bounds.upper + geometry_tolerance;
        };
        // SAT uses both the plaza's edge normals and the vehicle's two axes.
        for (const auto& bounds : edge_bounds_) {
            const double extent = (Vehicle::footprint_length * std::abs(dot(bounds.axis, forward)) +
                                   Vehicle::footprint_width * std::abs(dot(bounds.axis, side))) / 2;
            if (separated(bounds, extent)) return false;
        }
        return !separated(axis_bounds(forward), Vehicle::footprint_length / 2) &&
               !separated(axis_bounds(side), Vehicle::footprint_width / 2);
    }

    bool segment_intersects_z1(Pose2D previous, Pose2D current) const {
        double enter = 0.0, exit = 1.0;
        // Clip the segment parameter against the convex polygon's edge projections.
        for (const auto& [axis, lower, upper] : edge_bounds_) {
            const double start = dot(axis, {previous.x, previous.y});
            const double step = dot(axis, {current.x, current.y}) - start;
            if (step == 0.0) {
                if (start < lower || start > upper) return false;
                continue;
            }
            const double first = (lower - start) / step;
            const double second = (upper - start) / step;
            const auto [near, far] = std::minmax(first, second);
            enter = std::max(enter, near);
            exit = std::min(exit, far);
            if (enter > exit) return false;
        }
        return true;
    }

    bool traversal_cleared_z1(ArmIndex entry, std::optional<Pose2D> previous, Pose2D current,
                              bool seen_inside, bool has_exit_ack) const {
        const auto exit = outbound_arm(current);
        return exit && *exit != entry && !intersects_z1(current) &&
            (seen_inside || has_exit_ack || (previous && segment_intersects_z1(*previous, current)));
    }

private:
    struct AxisBounds {
        Vector axis;
        double lower, upper;
    };

    AxisBounds axis_bounds(Vector axis) const {
        const auto [minimum, maximum] = std::ranges::minmax_element(
            polygon_, {}, [axis](Vector vertex) { return dot(axis, vertex); });
        return {axis, dot(axis, *minimum), dot(axis, *maximum)};
    }

    double b_;
    ArmIndex first_arm_;
    std::vector<std::string_view> arms_, variants_;
    std::vector<Vector> normals_, polygon_;
    std::vector<AxisBounds> edge_bounds_;
};

struct LaneAgent {
    std::uint32_t agent;
    ArmIndex arm;
    Pose2D pose;
};

class GeometricPriority {
public:
    explicit GeometricPriority(const TopologyGeometry& world) : world_(world) {}

    std::vector<LaneAgent> heads_in_approach(std::span<const LaneAgent> agents) const {
        std::map<ArmIndex, std::pair<double, const LaneAgent*>> heads;
        for (const auto& agent : agents) {
            const auto progress = world_.inbound_progress(agent.arm, agent.pose);
            if (!progress) continue;
            auto [head, inserted] = heads.try_emplace(agent.arm, *progress, &agent);
            if (!inserted && *progress < head->second.first) {
                head->second = {*progress, &agent};
            } else if (!inserted && *progress == head->second.first) {
                // A tie leaves this arm without a unique physical head.
                head->second.second = nullptr;
            }
        }

        std::vector<LaneAgent> eligible;
        for (const auto& [arm, head] : heads) {
            if (!head.second) continue;
            const double gap = world_.front_to_stop_line(arm, head.second->pose);
            if (0 <= gap && gap <= world_.d_app + geometry_tolerance) {
                eligible.push_back(*head.second);
            }
        }
        std::ranges::sort(eligible, {}, [this](const LaneAgent& head) { return world_.rank(head.arm); });
        return eligible;
    }

    std::optional<std::uint32_t> select(std::span<const LaneAgent> agents,
                                        const std::map<std::uint32_t, std::string>& pending,
                                        std::string_view zone = "Z1") const {
        for (const auto& head : heads_in_approach(agents)) {
            const auto request = pending.find(head.agent);
            if (request != pending.end() && request->second == zone) return head.agent;
        }
        return std::nullopt;
    }

private:
    const TopologyGeometry& world_;
};

}  // namespace safety_shield
