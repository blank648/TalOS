#include "talos_core/geometric_priority.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {

using talos_core::Arm;
using talos_core::GeometricPriority;
using talos_core::IntersectionGeometry;
using talos_core::LaneAgent;

constexpr double pi = std::numbers::pi;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

LaneAgent at_gap(std::uint32_t agent, Arm arm, double gap) {
    // WORLD-1 lane-aligned stop poses from world.py.
    const double along = 1.865 + gap;
    switch (arm) {
        case Arm::North: return {agent, arm, {-0.25, along, -pi / 2}};
        case Arm::East: return {agent, arm, {along, 0.25, pi}};
        case Arm::South: return {agent, arm, {0.25, -along, pi / 2}};
        case Arm::West: return {agent, arm, {-along, -0.25, 0}};
    }
    throw std::invalid_argument("invalid arm");
}

void test_clockwise_rank() {
    const std::array arms{Arm::North, Arm::East, Arm::South, Arm::West};
    std::array<std::uint32_t, 4> ids{1, 2, 3, 4};
    do {
        for (std::size_t first = 0; first < arms.size(); ++first) {
            const GeometricPriority priority{IntersectionGeometry{arms[first]}};
            std::vector<LaneAgent> traffic;
            std::map<std::uint32_t, std::string> pending;
            for (std::size_t i = 0; i < arms.size(); ++i) {
                traffic.push_back(at_gap(ids[i], arms[i], 0.1));
                pending.emplace(ids[i], "Z1");
            }
            const auto heads = priority.heads_in_approach(traffic);
            check(heads.size() == arms.size(), "all four heads are eligible");
            for (std::size_t i = 0; i < arms.size(); ++i) {
                check(heads[i].arm == arms[(first + i) % arms.size()], "clockwise order");
            }
            check(priority.select(traffic, pending) == ids[first], "rank must beat ID");
            std::ranges::reverse(traffic);
            check(priority.select(traffic, pending) == ids[first], "input order must not affect priority");
            pending.erase(ids[first]);
            check(priority.select(traffic, pending) == ids[(first + 1) % arms.size()],
                  "select the highest ranked pending head");
        }
    } while (std::ranges::next_permutation(ids).found);
}

void test_physical_heads() {
    const GeometricPriority priority{IntersectionGeometry{}};
    const auto head = at_gap(9, Arm::East, 0.2);
    const auto follower = at_gap(1, Arm::East, 0.8);
    const auto south = at_gap(4, Arm::South, 1.2 + 0.5e-12);
    const auto far = at_gap(2, Arm::West, 1.2 + 2e-12);
    const auto crossed = at_gap(9, Arm::East, -0.01);
    auto other_lane = head;
    other_lane.pose.y *= -1;
    auto tied = head;
    tied.agent = 5;
    tied.pose.y = 0.5;

    check(priority.select(std::array{follower, head, far, south}, {{1, "Z1"}, {4, "Z1"}}) == 4,
          "a follower cannot pass a head without a request");
    check(priority.select(std::array{head, far}, {{9, "Z2"}, {2, "Z1"}}) == std::nullopt,
          "exclude wrong-zone requests and approaches outside the tolerance");
    check(priority.select(std::array{head, south, tied}, {{9, "Z1"}, {4, "Z1"}, {5, "Z1"}}) == 4,
          "equal progress gives no unique head even at distinct lateral positions");
    check(priority.heads_in_approach(std::array{tied, head, follower}).empty(), "ties block followers");
    check(priority.heads_in_approach(std::array{crossed, follower}).empty(),
          "a head past the stop line still blocks a follower");
    check(priority.select(std::array{other_lane, follower}, {{1, "Z1"}}) == 1,
          "exclude the outgoing lane");
    check(priority.select(std::array{at_gap(9, Arm::East, 0)}, {{9, "Z1"}}) == 9,
          "the stop line is included");
}

void test_intersection_geometry() {
    using World = IntersectionGeometry;
    check(World::inbound_arm({1.4, 0.5, pi}) == Arm::East, "inner and lateral endpoints are included");
    check(World::inbound_arm({1.4 + 3.0, 0.25, pi}) == Arm::East, "outer endpoint is included");
    check(!World::inbound_arm({1.4 + 3.0 + 1e-10, 0.25, pi}), "exclude beyond arm length");
    check(!World::inbound_arm({2.0, 0.5 + 1e-10, pi}), "exclude beyond lane width");
    check(!World::inbound_arm({2.0, 0, pi}), "centreline is excluded");
    check(!World::inbound_arm({1.4 - 1e-10, 0.25, pi}), "exclude inside the plaza");

    const auto east = at_gap(1, Arm::East, 0);
    check(World::front_to_stop_line(east.arm, east.pose) == 0, "aligned stop pose");
    auto angled = east.pose;
    angled.theta = 3 * pi / 4;
    const double expected = 0.2195 - (0.2195 + 0.1115) * std::sqrt(0.5);
    check(std::abs(World::front_to_stop_line(east.arm, angled) - expected) < 1e-12,
          "use the leading corner of the angled front bar");
}

}  // namespace

int main() {
    try {
        test_clockwise_rank();
        test_physical_heads();
        test_intersection_geometry();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
