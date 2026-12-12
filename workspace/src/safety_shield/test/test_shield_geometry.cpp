#include "longitudinal_envelope.hpp"
#include "traversal_geometry.hpp"

#include <gtest/gtest.h>

namespace {

using talos_core::Arm;
using talos_core::Pose2D;
using namespace safety_shield;

constexpr double tolerance = 1e-6;

// Reference values are from thesis/sim2d/expert.py with the default VEH-1
// configs. Follow and stop values are the locals of expert_command on a
// straight west route, before its cruise command cap.
TEST(LongitudinalEnvelope, BumperGapMatchesExpert) {
    EXPECT_NEAR(bumper_gap({-3.2, -0.25, 0}, {-2.57, -0.25, 0}, 0),
                0.37100000000000033, tolerance);
    EXPECT_NEAR(bumper_gap({-3.2, -0.30, 0.27}, {-2.57, -0.21, -0.13}, 0),
                0.3350908313530526, tolerance);
    EXPECT_NEAR(bumper_gap({-0.32, 3.2, -1.35}, {-0.23, 2.67, -1.81}, inbound_heading(Arm::North)),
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
    EXPECT_TRUE(segment_intersects_z1(west_approach, east_exit));
    EXPECT_TRUE(traversal_cleared_z1(Arm::West, west_approach, east_exit, false, false));
}

TEST(TraversalGeometry, RequiresAckWhenTurnChordMissesZ1) {
    EXPECT_FALSE(segment_intersects_z1(west_approach, south_exit));
    EXPECT_FALSE(traversal_cleared_z1(Arm::West, west_approach, south_exit, false, false));
    EXPECT_TRUE(traversal_cleared_z1(Arm::West, west_approach, south_exit, false, true));
    EXPECT_TRUE(traversal_cleared_z1(Arm::West, west_approach, south_exit, true, false));
}

TEST(TraversalGeometry, RejectsAckWhileStillOnEntryArmOrTouchingZ1) {
    constexpr Pose2D still_approaching{-1.9, -0.25, 0};
    EXPECT_FALSE(segment_intersects_z1(west_approach, still_approaching));
    EXPECT_FALSE(traversal_cleared_z1(Arm::West, west_approach, still_approaching, false, true));
    EXPECT_FALSE(traversal_cleared_z1(Arm::West, east_exit, still_approaching, true, true));

    constexpr Pose2D touching_exit{1.4395, -0.25, 0};
    ASSERT_TRUE(intersects_z1(touching_exit));
    EXPECT_FALSE(traversal_cleared_z1(Arm::West, west_approach, touching_exit, true, true));
}

}  // namespace
