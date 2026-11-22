// Test fixture: read whitespace-separated scenes from stdin and stream native
// doubles to pytest. Each record contains the four public geometry results.
#include "talos_core/geometry.hpp"

#include <iostream>
#include <vector>

using namespace talos_core;

template<std::size_t N>
void emit(const std::array<double, N>& values) {
    std::cout.write(reinterpret_cast<const char*>(values.data()), N * sizeof(double));
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Pose2D pose;
    std::size_t segment_count, box_count;
    while (std::cin >> pose.x >> pose.y >> pose.theta >> segment_count >> box_count) {
        std::vector<Segment2D> segments(segment_count);
        std::vector<OBB2D> boxes(box_count);
        for (auto& s : segments) std::cin >> s.x1 >> s.y1 >> s.x2 >> s.y2;
        for (auto& b : boxes) std::cin >> b.cx >> b.cy >> b.yaw >> b.length >> b.width;
        if (!std::cin) return 1;
        const auto combined = compose_scan(raycast(pose, segments, {}), raycast(pose, {}, boxes));
        emit(raycast(pose, segments, boxes));
        emit(combined);
        emit(decimate36(combined));
        emit(resample_to_360(combined, pose.theta, -0.013));
    }
    return std::cin.eof() && std::cout ? 0 : 1;
}
