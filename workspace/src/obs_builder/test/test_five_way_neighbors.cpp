#include "five_way_neighbors.hpp"

#include <gtest/gtest.h>

#include <limits>

namespace {

using talos_core::Agent;
using talos_core::MapSpec;
constexpr double pi = std::numbers::pi;
constexpr MapSpec map{.b = 2.0};

Agent at_chassis(int id, double x, double y, double heading = 0.0, double speed = 0.0) {
    return {id, {x - map.chassis_offset * std::cos(heading),
                 y - map.chassis_offset * std::sin(heading), heading}, speed};
}

std::vector<int> selected_ids(const Agent& ego, std::span<const Agent> peers) {
    const auto selected = obs_builder::select_five_way_neighbors(ego, peers, map);
    std::vector<int> ids;
    for (const auto& peer : selected) ids.push_back(peer.agent_id);
    return ids;
}

// Expected IDs from select_neighbors_k for topology_world("topo_5way", 0).
TEST(FiveWayNeighbors, PreservesPlazaNeighborsAndSortsByRangeThenId) {
    const auto ego = at_chassis(0, 0, 0);
    const auto north_facing = at_chassis(9, -0.35, 2.19, pi / 2);
    const auto a = at_chassis(4, 1, 0.5);
    const auto b = at_chassis(1, -1, 0.5);
    const auto c = at_chassis(8, -2, 0.8);
    const std::array peers{a, north_facing, c, b};
    EXPECT_EQ(selected_ids(ego, peers), (std::vector{1, 4, 8}));
    EXPECT_EQ(selected_ids(ego, std::array{a, b, north_facing}), (std::vector{1, 4, 9}));
    EXPECT_EQ(selected_ids(ego, std::array{north_facing, b, a}), (std::vector{1, 4, 9}));
}

TEST(FiveWayNeighbors, SelectsPhysicalHeadAndImmediateInboundLeader) {
    const auto ego = at_chassis(0, 4.0, 0.25, pi);
    const auto head_high = at_chassis(7, 2.4, 0.25, pi);
    const auto head_low = at_chassis(2, 2.4, 0.25, pi);
    const auto leader_high = at_chassis(9, 3.0, 0.50, pi);
    const auto leader_low = at_chassis(8, 3.0, 0.50, pi);
    const auto outside = at_chassis(3, 3.2, std::nextafter(0.50, 1.0), pi);
    EXPECT_EQ(selected_ids(ego, std::array{head_high, leader_high, leader_low, head_low, outside, ego}),
              (std::vector{3, 9, 2}));
    EXPECT_TRUE(selected_ids(head_low, std::array{leader_high}).empty());
    EXPECT_TRUE(selected_ids(at_chassis(0, 9, 0), std::array{at_chassis(4, 3.8, 0.25, pi),
                                                            at_chassis(3, 2.2, 0.25, pi)}).empty());
}

TEST(FiveWayNeighbors, KeepsRadiusBoundaryTouchingFootprintAndOutboundLeader) {
    const auto ego = at_chassis(0, 0, 0, pi / 2);
    const auto boundary = at_chassis(1, 6, 0, pi / 2);
    const auto beyond = at_chassis(2, std::nextafter(6.0, std::numeric_limits<double>::infinity()), 0, pi / 2);
    EXPECT_EQ(selected_ids(ego, std::array{beyond, boundary}), (std::vector{1}));

    const auto touching = at_chassis(7, 2.1295, -0.25);
    const auto clear = at_chassis(3, 2.1295 + 2e-12, -0.25);
    EXPECT_EQ(selected_ids(ego, std::array{touching, clear}), (std::vector{7}));
    const auto out_ego = at_chassis(0, 2.05, -0.25);
    const auto nearer = at_chassis(2, 2.1295 + 2e-12, -0.25);
    EXPECT_EQ(selected_ids(out_ego, std::array{clear, nearer}), (std::vector{2}));
}

TEST(FiveWayNeighbors, ProjectsAngledQueuesAndKeepsSentinelOrder) {
    // The points are chassis centres on arm 2 from TopologyWorld.arm_point.
    const auto ego = at_chassis(0, 0, 0);
    const auto head = at_chassis(5, -1.916047022582997, -1.7011066419395435, 0.6283185307179588);
    const auto in_trailer = at_chassis(6, -2.320555519770471, -1.9949992680857802, 0.6283185307179588);
    const auto in_plaza = at_chassis(2, -0.35, 2.19, pi / 2);
    const auto selected = obs_builder::select_five_way_neighbors(ego, std::array{in_trailer, head, in_plaza}, map);
    ASSERT_EQ(selected.size(), 2u);
    EXPECT_EQ(selected[0].agent_id, 2);
    EXPECT_EQ(selected[1].agent_id, 5);
    auto sentinel = map;
    sentinel.b = 1e6;
    const auto native = talos_core::select_neighbors(ego, selected, sentinel);
    ASSERT_EQ(native.size(), selected.size());
    EXPECT_EQ(native[0].agent_id, selected[0].agent_id);
    EXPECT_EQ(native[1].agent_id, selected[1].agent_id);
}

}  // namespace
