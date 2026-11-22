#include "talos_core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace talos_core {
namespace {

struct Point { double x, y; };

double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }

constexpr double degree = std::numbers::pi / 180.0;
constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();

void check_limits(double lo, double hi) {
    if (!(lo >= 0 && lo <= hi && std::isfinite(hi))) {
        throw std::invalid_argument("expected finite 0 <= r_min <= r_max");
    }
}

// Intersect origin + t*direction with a + u*(b-a), updating the nearest hit.
void hit_segment(Point a, Point b, Point direction, double& nearest) {
    const Point edge{b.x - a.x, b.y - a.y};
    const double det = cross(direction, edge);
    double t;
    if (std::abs(det) <= tolerance * (std::abs(edge.x) + std::abs(edge.y))) {
        if (std::abs(cross(a, direction)) > tolerance * (std::abs(a.x) + std::abs(a.y))) {
            return;
        }
        // Collinear ray: take the first strictly forward endpoint.
        const double ta = dot(a, direction), tb = dot(b, direction);
        t = std::min(ta, tb);
        if (t <= 0) t = std::max(ta, tb);
    } else {
        const double u = cross(a, direction) / det;
        if (u < -tolerance || u > 1.0 + tolerance) return;
        t = cross(a, edge) / det;
    }
    if (t > 0 && t < nearest) nearest = t;
}

}  // namespace

Scan360 raycast(Pose2D origin_pose, std::span<const Segment2D> segments,
                std::span<const OBB2D> obbs, double r_min, double r_max) {
    check_limits(r_min, r_max);
    std::vector<std::array<Point, 2>> edges;
    edges.reserve(segments.size() + 4 * obbs.size());
    for (const auto& s : segments) {
        edges.push_back({Point{s.x1 - origin_pose.x, s.y1 - origin_pose.y},
                         Point{s.x2 - origin_pose.x, s.y2 - origin_pose.y}});
    }
    for (const auto& box : obbs) {
        const double c = std::cos(box.yaw), s = std::sin(box.yaw);
        const Point centre{box.cx - origin_pose.x, box.cy - origin_pose.y};
        const Point along{c * box.length / 2, s * box.length / 2};
        const Point across{-s * box.width / 2, c * box.width / 2};
        const std::array<Point, 4> corners{{
            {centre.x + along.x + across.x, centre.y + along.y + across.y},
            {centre.x - along.x + across.x, centre.y - along.y + across.y},
            {centre.x - along.x - across.x, centre.y - along.y - across.y},
            {centre.x + along.x - across.x, centre.y + along.y - across.y},
        }};
        for (std::size_t j = 0; j < corners.size(); ++j) {
            edges.push_back({corners[j], corners[(j + 1) % corners.size()]});
        }
    }

    Scan360 scan;
    for (std::size_t i = 0; i < scan.size(); ++i) {
        const double angle = origin_pose.theta + i * degree;
        const Point direction{std::cos(angle), std::sin(angle)};
        double nearest = r_max;
        for (const auto& edge : edges) hit_segment(edge[0], edge[1], direction, nearest);
        scan[i] = nearest < r_min ? r_max : nearest;
    }
    return scan;
}

Scan360 compose_scan(const Scan360& phys, const Scan360& virt) {
    Scan360 scan;
    for (std::size_t i = 0; i < scan.size(); ++i) scan[i] = std::min(phys[i], virt[i]);
    return scan;
}

Sectors36 decimate36(const Scan360& scan360, double r_max) {
    Sectors36 sectors;
    sectors.fill(r_max);
    for (std::size_t i = 0; i < scan360.size(); ++i) {
        auto& sector = sectors[((i + 5) % 360) / 10];
        sector = std::min(sector, scan360[i]);
    }
    return sectors;
}

Scan360 resample_to_360(std::span<const double> ranges, double angle_min,
                        double angle_increment, double r_min, double r_max) {
    check_limits(r_min, r_max);
    if (!std::isfinite(angle_min) || !std::isfinite(angle_increment)) {
        throw std::invalid_argument("scan angles must be finite");
    }
    Scan360 scan;
    scan.fill(r_max);
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const double r = ranges[i];
        if (!(r >= r_min && r <= r_max)) continue;
        const double angle = std::fma(static_cast<double>(i), angle_increment, angle_min);
        if (!std::isfinite(angle)) throw std::invalid_argument("scan angle overflow");
        const double radians = std::fmod(angle, 2 * std::numbers::pi);
        const int lower = static_cast<int>(std::floor(radians / degree));
        // Compare in radians: converting a half-degree tie to degrees first
        // can round it into the preceding bin.
        const int nearest = radians >= (lower + 0.5) * degree ? lower + 1 : lower;
        const int bin = (nearest + 360) % 360;
        scan[bin] = std::min(scan[bin], r);
    }
    return scan;
}

}  // namespace talos_core
