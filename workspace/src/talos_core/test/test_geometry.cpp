#include "talos_core/geometry.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace talos_core;

void near(double got, double expected, const char* name) {
    if (!(std::abs(got - expected) <= 1e-10)) {
        std::cerr << name << ": got " << got << ", expected " << expected << '\n';
        throw std::runtime_error(name);
    }
}

int main() {
    const Pose2D origin{0, 0, 0};
    const Segment2D walls[] = {{1, -1, 1, 1}, {2, 0, 3, 0}};
    const OBB2D boxes[] = {{2, 0, std::numbers::pi / 2, 1, 0.4}};
    const auto phys = raycast(origin, walls, {});
    const auto virt = raycast(origin, {}, boxes);
    near(phys[0], 1, "wall");
    near(phys[45], std::sqrt(2.0), "wall endpoint");
    near(phys[180], 6, "missing hit");
    near(virt[0], 1.8, "rotated box");
    near(raycast({2, 0, 0}, {}, boxes)[0], 0.2, "inside box");
    near(raycast(origin, {walls + 1, 1}, {})[0], 2, "collinear edge");

    const auto combined = compose_scan(phys, virt);
    near(combined[0], 1, "composed scan");
    Scan360 sector_input;
    sector_input.fill(12);
    sector_input[354] = 1;
    sector_input[355] = 2;
    sector_input[5] = 3;
    const auto sectors = decimate36(sector_input);
    near(sectors[35], 1, "last sector");
    near(sectors[0], 2, "front sector");
    near(sectors[1], 3, "second sector");
    near(sectors[2], 6, "sector cap");

    const double samples[] = {1, 0.6, std::numeric_limits<double>::infinity(), 0.01};
    const auto bins = resample_to_360(samples, 0, std::numbers::pi / 1800);
    near(bins[0], 0.6, "bin minimum");
    near(bins[1], 6, "unobserved bin");
}
