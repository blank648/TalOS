#pragma once

#include <array>
#include <span>

namespace talos_core {

struct Pose2D { double x, y, theta; };
struct Segment2D { double x1, y1, x2, y2; };
struct OBB2D { double cx, cy, yaw, length, width; };

using Scan360 = std::array<double, 360>;
using Sectors36 = std::array<double, 36>;

// Beam 0 is laser-forward. An occluding first hit inside the blind zone
// produces r_max, as does an empty ray.
Scan360 raycast(Pose2D origin_pose, std::span<const Segment2D> segments,
                std::span<const OBB2D> obbs, double r_min = 0.05, double r_max = 6.0);
Scan360 compose_scan(const Scan360& phys, const Scan360& virt);
Sectors36 decimate36(const Scan360& scan360, double r_max = 6.0);
// Bin k is centred at k degrees and includes its lower half-degree edge.
Scan360 resample_to_360(std::span<const double> ranges, double angle_min,
                        double angle_increment, double r_min = 0.05, double r_max = 6.0);

}  // namespace talos_core
