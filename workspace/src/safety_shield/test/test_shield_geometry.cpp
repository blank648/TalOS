#include "longitudinal_envelope.hpp"
#include "traversal_geometry.hpp"

#include <gtest/gtest.h>

namespace {

using talos_core::Pose2D;
using namespace safety_shield;

constexpr double tolerance = 1e-6;
const TopologyGeometry four_way;

// Reference values are from thesis/sim2d/expert.py with the default VEH-1
// configs. Follow and stop values are the locals of expert_command on a
// straight west route, before its cruise command cap.
TEST(LongitudinalEnvelope, BumperGapMatchesExpert) {
    EXPECT_NEAR(bumper_gap({-3.2, -0.25, 0}, {-2.57, -0.25, 0}, 0),
                0.37100000000000033, tolerance);
    EXPECT_NEAR(bumper_gap({-3.2, -0.30, 0.27}, {-2.57, -0.21, -0.13}, 0),
                0.3350908313530526, tolerance);
    EXPECT_NEAR(bumper_gap({-0.32, 3.2, -1.35}, {-0.23, 2.67, -1.81}, four_way.inbound_heading(four_way.entry_arm("N"))),
                0.22661657366285173, tolerance);
    EXPECT_NEAR(bumper_gap({-2.2, -0.25, 0}, {-2.0, -0.25, 0}, 0),
                -0.05899999999999983, tolerance);
}

TEST(LongitudinalEnvelope, BrakeLimitMatchesExpert) {
    EXPECT_NEAR(front_motion_factor(), 1.482859190111681, tolerance);
    EXPECT_NEAR(coast_distance(0.3), 0.08703333086445879, tolerance);
    EXPECT_NEAR(brake_limit(0.8, 0.1), 0.6450527554367906, tolerance);
    EXPECT_NEAR(brake_limit(0.03, 0.02), 0.008891766975283016, tolerance);
    EXPECT_NEAR(brake_limit(0.15, 0.15), 0.0, tolerance);
    EXPECT_NEAR(brake_limit(-0.1, 0.0), 0.0, tolerance);
}

TEST(LongitudinalEnvelope, FollowLimitMatchesExpert) {
    constexpr Pose2D ego{-3.2, -0.25, 0};
    constexpr Pose2D leader{-2.57, -0.25, 0};
    EXPECT_NEAR(follow_limit(ego, leader, 0, coast_distance(0.0), 0.0),
                0.27794532113948117, tolerance);
    EXPECT_NEAR(follow_limit(ego, leader, 0, coast_distance(0.2), 0.15),
                0.14940321853217706, tolerance);
    EXPECT_NEAR(follow_limit(ego, leader, 0, coast_distance(0.2), -0.3), 0.0, tolerance);
    EXPECT_NEAR(follow_limit(ego, leader, 0, coast_distance(0.4), 0.0), 0.0, tolerance);
    EXPECT_NEAR(follow_limit(ego, {-1.6, -0.25, 0}, 0, coast_distance(0.2), 0.3),
                0.8010162626864575, tolerance);
}

TEST(LongitudinalEnvelope, StopLimitMatchesExpertAndHoldsPastLine) {
    const double coast = coast_distance(0.3);
    EXPECT_NEAR(stop_limit(0.30, 0.0), 0.4151916058393939, tolerance);
    EXPECT_NEAR(stop_limit(1.135, coast), 0.7893664208761482, tolerance);
    EXPECT_NEAR(stop_limit(0.30, coast), 0.2999760820568215, tolerance);
    EXPECT_NEAR(stop_limit(0.20, coast), 0.16167776012012025, tolerance);
    EXPECT_NEAR(stop_limit(0.15, coast), 0.0, tolerance);
    EXPECT_NEAR(stop_limit(0.0, coast), 0.0, tolerance);
    EXPECT_DOUBLE_EQ(stop_limit(-0.015, coast), 0.0);  // C3-05 past-line guard.
}

constexpr Pose2D west_approach{-2.95, -0.25, 0};
constexpr Pose2D east_exit{1.50, -0.25, 0};
constexpr Pose2D south_exit{-0.25, -4.25, -std::numbers::pi_v<double> / 2};

TEST(TraversalGeometry, DetectsMissedStraightCrossingFromSegment) {
    EXPECT_TRUE(four_way.segment_intersects_z1(west_approach, east_exit));
    EXPECT_TRUE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, east_exit, false, false));
}

TEST(TraversalGeometry, RequiresAckWhenTurnChordMissesZ1) {
    EXPECT_FALSE(four_way.segment_intersects_z1(west_approach, south_exit));
    EXPECT_FALSE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, south_exit, false, false));
    EXPECT_TRUE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, south_exit, false, true));
    EXPECT_TRUE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, south_exit, true, false));
}

TEST(TraversalGeometry, RejectsAckWhileStillOnEntryArmOrTouchingZ1) {
    constexpr Pose2D still_approaching{-1.9, -0.25, 0};
    EXPECT_FALSE(four_way.segment_intersects_z1(west_approach, still_approaching));
    EXPECT_FALSE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, still_approaching, false, true));
    EXPECT_FALSE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), east_exit, still_approaching, true, true));

    constexpr Pose2D touching_exit{1.4395, -0.25, 0};
    ASSERT_TRUE(four_way.intersects_z1(touching_exit));
    EXPECT_FALSE(four_way.traversal_cleared_z1(four_way.entry_arm("W"), west_approach, touching_exit, true, true));
}

// Base-link stop poses and ranks from TopologyWorld, using variants SW and 3.
struct ApproachReference {
    const char* name;
    Pose2D stop_pose;
    int rank;
};

void check_approaches(const TopologyGeometry& world, std::span<const ApproachReference> cases,
                      double b, double yawed_gap) {
    std::vector<LaneAgent> traffic;
    std::vector<std::uint32_t> ranked(cases.size());
    std::uint32_t id = 1;
    for (const auto& test : cases) {
        SCOPED_TRACE(test.name);
        const auto arm = world.entry_arm(test.name);
        const auto& stop = test.stop_pose;
        EXPECT_EQ(world.inbound_arm(stop), arm);
        EXPECT_FALSE(world.outbound_arm(stop));
        EXPECT_NEAR(world.inbound_heading(arm), stop.theta, tolerance);
        EXPECT_NEAR(world.front_to_stop_line(arm, stop), 0.0, tolerance);
        EXPECT_EQ(world.rank(arm), test.rank);
        const double nx = -std::cos(stop.theta), ny = -std::sin(stop.theta);
        const Pose2D yawed{(b + 0.8) * nx - 0.31 * ny, (b + 0.8) * ny + 0.31 * nx, stop.theta + 0.27};
        EXPECT_NEAR(world.front_to_stop_line(arm, yawed), yawed_gap, tolerance);
        EXPECT_FALSE(world.inbound_arm({(b + 3.1) * nx - 0.25 * ny,
                                       (b + 3.1) * ny + 0.25 * nx, stop.theta}));
        traffic.push_back({id, arm, stop});
        ranked[test.rank - 1] = id++;
    }
    const GeometricPriority priority(world);
    std::vector<std::uint32_t> heads;
    for (const auto& head : priority.heads_in_approach(traffic)) heads.push_back(head.agent);
    EXPECT_EQ(heads, ranked);

    // An equally advanced head blocks its arm, including requests from its followers.
    const auto leading = traffic[ranked.front() - 1];
    traffic.push_back({id, leading.arm, leading.pose});
    EXPECT_EQ(priority.select(traffic, {{leading.agent, "Z1"}, {ranked[1], "Z1"}}), ranked[1]);
    EXPECT_FALSE(priority.select(traffic, {{leading.agent, "Z1"}}));
}

TEST(TopologyGeometry, ThreeWayApproachesAndPriorityMatchPython) {
    const TopologyGeometry world(Topology::ThreeWay, "SW");
    const std::array<ApproachReference, 3> cases{{
        {"E", {1.865, 0.25, 3.141592653589793}, 2},
        {"S", {0.25, -1.865, 1.5707963267948966}, 3},
        {"W", {-1.865, -0.25, 0.0}, 1},
    }};
    check_approaches(world, cases, 1.4, 0.31321173305688244);
    EXPECT_FALSE(world.inbound_arm({-0.25, 2.0, -std::numbers::pi / 2}));
    EXPECT_FALSE(world.outbound_arm({0.25, 2.0, std::numbers::pi / 2}));
    const auto heading = world.inbound_heading(world.entry_arm("W"));
    EXPECT_NEAR(follow_limit({-3.4, -0.25, 0}, {-2.77, -0.25, 0}, heading, coast_distance(0.2), 0.15),
                0.14940321853217609, tolerance);
}

TEST(TopologyGeometry, FiveWayApproachesAndAngledFollowMatchPython) {
    const TopologyGeometry world(Topology::FiveWay, "3");
    const std::array<ApproachReference, 5> cases{{
        {"0", {2.465, 0.25, 3.141592653589793}, 3},
        {"1", {0.9994910202080338, -2.2671000640738166, 1.884955592153876}, 4},
        {"2", {-1.8472805780611268, -1.6511448954946832, 0.6283185307179588}, 5},
        {"3", {-2.1411732042073637, 1.246636398307209, -0.6283185307179585}, 1},
        {"4", {0.5239627620604564, 2.4216085612612903, -1.8849555921538756}, 2},
    }};
    check_approaches(world, cases, 2.0, 0.3132117330568822);
    // topo_expert.shield_command on the inbound leg of the 2 -> 4 route.
    const auto heading = world.inbound_heading(world.entry_arm("2"));
    EXPECT_NEAR(follow_limit({-3.0891216644266706, -2.5533952577636296, heading},
                            {-2.5794409579704536, -2.1830905488193713, heading},
                            heading, coast_distance(0.2), 0.15), 0.1494032185321768, tolerance);
}

TEST(TopologyGeometry, ClosedSquareAndPentagonMatchPythonFootprintIntersection) {
    const TopologyGeometry three_way(Topology::ThreeWay);
    const TopologyGeometry five_way(Topology::FiveWay);
    EXPECT_FALSE(three_way.intersects_z1({0, 2.06, 0}));
    EXPECT_TRUE(five_way.intersects_z1({0, 2.06, 0}));
    EXPECT_FALSE(five_way.intersects_z1({1.9, 1.9, 0}));
    for (auto [world, touch] : {std::pair{&three_way, 1.4395}, std::pair{&five_way, 2.0395}}) {
        EXPECT_TRUE(world->intersects_z1({0, 0, 1.17}));
        EXPECT_TRUE(world->intersects_z1({touch, -0.25, 0}));
        EXPECT_TRUE(world->intersects_z1({touch + 5e-13, -0.25, 0}));
        EXPECT_FALSE(world->intersects_z1({touch + 2e-12, -0.25, 0}));
    }
}

TEST(TopologyGeometry, ClipsSegmentToPentagonAndRequiresADifferentClearExitArm) {
    const TopologyGeometry world(Topology::FiveWay);
    const auto entry = world.entry_arm("2");
    // Start and finish on the frozen 2 -> 1 route.
    constexpr Pose2D approach{-3.4936301616141443, -2.8472878839098663, 0.6283185307179588};
    constexpr Pose2D exit{1.3073208428009488, -4.832536830069504, -1.256637061435917};
    constexpr Pose2D alternate_exit{2.1, -0.25, 0};
    EXPECT_EQ(world.inbound_arm(approach), entry);
    EXPECT_EQ(world.outbound_arm(exit), world.entry_arm("1"));
    EXPECT_TRUE(world.segment_intersects_z1({-3, 2.06, 0}, {3, 2.06, 0}));
    EXPECT_FALSE(world.segment_intersects_z1({-3, 2.36, 0}, {3, 2.36, 0}));
    EXPECT_FALSE(world.segment_intersects_z1(approach, exit));
    EXPECT_FALSE(world.traversal_cleared_z1(entry, approach, exit, false, false));
    EXPECT_TRUE(world.traversal_cleared_z1(entry, approach, exit, false, true));
    EXPECT_TRUE(world.traversal_cleared_z1(entry, approach, exit, true, false));
    EXPECT_TRUE(world.traversal_cleared_z1(entry, approach, alternate_exit, false, false));
    EXPECT_FALSE(world.traversal_cleared_z1(world.entry_arm("0"), approach, alternate_exit, true, true));
    EXPECT_FALSE(world.traversal_cleared_z1(entry, approach, {2.0395, -0.25, 0}, true, true));
}

}  // namespace
