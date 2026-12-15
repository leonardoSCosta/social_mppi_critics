#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include <pluginlib/class_loader.hpp>

#include "geometry_msgs/msg/point.hpp"
#include "nav2_mppi_controller/critic_function.hpp"
#include "social_mppi_critics/social_people_critic.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

using mppi::critics::FootprintGeometry;
using mppi::critics::PersonTrack;
using mppi::critics::ReactiveAgentInteraction;
using mppi::critics::SocialMomentumConfig;
using mppi::critics::SocialPeopleConfig;
using mppi::critics::SocialPeopleCritic;

namespace
{

std::vector<geometry_msgs::msg::Point> makeSlinkyProFootprint()
{
  // Real slinky_pro asymmetric footprint: x in [-0.37, +0.13], y in [-0.21, +0.21]
  std::vector<geometry_msgs::msg::Point> fp(4);
  fp[0].x = 0.13;   fp[0].y = 0.21;
  fp[1].x = 0.13;   fp[1].y = -0.21;
  fp[2].x = -0.37;  fp[2].y = -0.21;
  fp[3].x = -0.37;  fp[3].y = 0.21;
  return fp;
}

}  // namespace

TEST(SocialPeopleCriticTest, ExtractPeopleInFrameTransformsPosAndRotatesVel)
{
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  auto tf_buffer = std::make_shared<tf2_ros::Buffer>(clock);

  // Transform from "map" to "odom": translate (+2.0, -1.0) and rotate +90 deg
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = rclcpp::Time(1, 0, RCL_ROS_TIME);
  tf_msg.header.frame_id = "odom";
  tf_msg.child_frame_id = "map";
  tf_msg.transform.translation.x = 2.0;
  tf_msg.transform.translation.y = -1.0;
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, M_PI_2);
  tf_msg.transform.rotation = tf2::toMsg(q);
  tf_buffer->setTransform(tf_msg, "unit_test", true);

  people_msgs::msg::People msg;
  msg.header.frame_id = "map";
  people_msgs::msg::Person p;
  p.name = "ped_1";
  p.position.x = 1.0;
  p.position.y = 0.0;
  p.velocity.x = 1.0;
  p.velocity.y = 0.0;
  msg.people.push_back(p);

  auto tracks = SocialPeopleCritic::extractPeopleInFrame(
    msg, "odom", tf_buffer, 0.12f, rclcpp::get_logger("test"));

  ASSERT_EQ(tracks.size(), 1u);
  // (1,0) rotated +90 -> (0,1), + (2,-1) -> (2, 0)
  EXPECT_NEAR(tracks[0].x, 2.0f, 1e-4f);
  EXPECT_NEAR(tracks[0].y, 0.0f, 1e-4f);
  // velocity (1,0) rotated +90 -> (0, 1)
  EXPECT_NEAR(tracks[0].vx, 0.0f, 1e-4f);
  EXPECT_NEAR(tracks[0].vy, 1.0f, 1e-4f);
  EXPECT_FALSE(tracks[0].is_stationary);
  EXPECT_NEAR(tracks[0].yaw, static_cast<float>(M_PI_2), 1e-4f);
}

TEST(SocialPeopleCriticTest, SpatioTemporalPredictionPenalizesFutureInterceptOverPastPosition)
{
  // Person at (0.0, -1.0) walking along +y at 1.0 m/s -> will be at (0.0, +0.0) at t=1.0s
  PersonTrack ped;
  ped.x = 0.0f;
  ped.y = -1.0f;
  ped.vx = 0.0f;
  ped.vy = 1.0f;
  ped.yaw = static_cast<float>(M_PI_2);
  ped.is_stationary = false;

  // 2 trajectories, 20 steps at dt=0.1s (horizon 2.0s)
  // Traj 0: sits at (0.0, 0.0) -> intercepts person at t=1.0s!
  // Traj 1: moves to (0.0, -1.5) (behind the walking person)
  xt::xtensor<float, 2> traj_x = xt::zeros<float>({2UL, 20UL});
  xt::xtensor<float, 2> traj_y = xt::zeros<float>({2UL, 20UL});
  xt::xtensor<float, 2> traj_yaws = xt::zeros<float>({2UL, 20UL});

  for (size_t k = 0; k < 20; ++k) {
    traj_x(0, k) = 0.0f;
    traj_y(0, k) = 0.0f;

    traj_x(1, k) = 0.0f;
    traj_y(1, k) = -2.0f;
  }

  SocialPeopleConfig cfg;
  cfg.consider_footprint = false;
  cfg.robot_radius = 0.25f;
  cfg.trajectory_point_step = 1;

  auto costs = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.1f, {ped}, FootprintGeometry{}, cfg);

  ASSERT_EQ(costs.shape(0), 2u);
  EXPECT_GT(costs(0), costs(1) * 10.0f);
  EXPECT_GT(costs(0), 100.0f);
}

TEST(SocialPeopleCriticTest, AsymmetricDualGaussianPenalizesFrontMoreThanRear)
{
  // Person at origin walking along +x at 1.0 m/s
  PersonTrack ped;
  ped.x = 0.0f;
  ped.y = 0.0f;
  ped.vx = 1.0f;
  ped.vy = 0.0f;
  ped.yaw = 0.0f;
  ped.is_stationary = false;

  // 2 trajectories staying at constant relative offset 1.2m in front (+x) vs 1.2m behind (-x)
  // Both move with person at 1.0 m/s so relative distance stays 1.2m (outside intimate_radius)
  const size_t steps = 10;
  const float dt = 0.1f;
  xt::xtensor<float, 2> traj_x = xt::zeros<float>({2UL, steps});
  xt::xtensor<float, 2> traj_y = xt::zeros<float>({2UL, steps});
  xt::xtensor<float, 2> traj_yaws = xt::zeros<float>({2UL, steps});

  for (size_t k = 0; k < steps; ++k) {
    const float px = ped.x + ped.vx * static_cast<float>(k + 1) * dt;
    traj_x(0, k) = px + 1.2f;  // 1.2m in front of walking person
    traj_x(1, k) = px - 1.2f;  // 1.2m behind walking person
  }

  SocialPeopleConfig cfg;
  cfg.consider_footprint = false;
  cfg.robot_radius = 0.20f;
  cfg.intimate_radius = 0.45f;
  cfg.trajectory_point_step = 1;
  cfg.front_elongation_ratio = 2.0f;

  auto costs = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, dt, {ped}, FootprintGeometry{}, cfg);

  EXPECT_GT(costs(0), costs(1) * 2.0f);
}

TEST(SocialPeopleCriticTest, AsymmetricFootprintDistinguishesExtendedRearFromFront)
{
  auto fp_geom = SocialPeopleCritic::buildFootprintGeometry(makeSlinkyProFootprint());
  ASSERT_TRUE(fp_geom.is_valid);
  ASSERT_TRUE(fp_geom.is_axis_aligned_rect);

  // Stationary person at origin
  PersonTrack ped;
  ped.x = 0.0f;
  ped.y = 0.0f;
  ped.is_stationary = true;

  // Robot facing +x (yaw = 0):
  // Traj 0: robot origin at x = +0.50 -> rear edge is at +0.50 - 0.37 = +0.13m from person (< intimate_radius 0.45m!)
  // Traj 1: robot origin at x = -0.65 -> front edge is at -0.65 + 0.13 = -0.52m from person (> intimate_radius 0.45m!)
  // Wait: put both robot origins at EQUAL center distance 0.65m from person!
  // Traj 0: robot origin at x = +0.65 (person is behind robot -> surface dist = 0.65 - 0.37 = 0.28m < 0.45m)
  // Traj 1: robot origin at x = -0.65 (person is in front of robot -> surface dist = 0.65 - 0.13 = 0.52m > 0.45m)
  xt::xtensor<float, 2> traj_x = {{0.65f}, {-0.65f}};
  xt::xtensor<float, 2> traj_y = {{0.0f}, {0.0f}};
  xt::xtensor<float, 2> traj_yaws = {{0.0f}, {0.0f}};

  SocialPeopleConfig cfg;
  cfg.consider_footprint = true;
  cfg.intimate_radius = 0.45f;
  cfg.intimate_cost = 200.0f;
  cfg.trajectory_point_step = 1;

  auto costs_fp = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.1f, {ped}, fp_geom, cfg);

  // With asymmetric footprint enabled, Traj 0 violates intimate zone while Traj 1 does not
  EXPECT_GT(costs_fp(0), 1000.0f);
  EXPECT_LT(costs_fp(1), 50.0f);

  // With circular approximation (consider_footprint = false), both are at equal center distance -> equal cost
  cfg.consider_footprint = false;
  cfg.robot_radius = 0.25f;
  auto costs_circ = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.1f, {ped}, fp_geom, cfg);
  EXPECT_NEAR(costs_circ(0), costs_circ(1), 1e-3f);
}

TEST(SocialPeopleCriticTest, GeneralPolygonFallbackMatchesRectangularDistance)
{
  auto rect_fp = SocialPeopleCritic::buildFootprintGeometry(makeSlinkyProFootprint());
  ASSERT_TRUE(rect_fp.is_axis_aligned_rect);

  // Force general polygon path by setting is_axis_aligned_rect = false
  FootprintGeometry poly_fp = rect_fp;
  poly_fp.is_axis_aligned_rect = false;

  PersonTrack ped;
  ped.x = 0.5f;
  ped.y = 0.3f;
  ped.is_stationary = true;

  xt::xtensor<float, 2> traj_x = {{0.0f}, {0.6f}, {1.2f}};
  xt::xtensor<float, 2> traj_y = {{0.0f}, {0.25f}, {-0.1f}};
  xt::xtensor<float, 2> traj_yaws = {{0.0f}, {0.5f}, {-0.7f}};

  SocialPeopleConfig cfg;
  cfg.consider_footprint = true;
  cfg.trajectory_point_step = 1;

  auto costs_rect = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.1f, {ped}, rect_fp, cfg);
  auto costs_poly = SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.1f, {ped}, poly_fp, cfg);

  for (size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(costs_rect(i), costs_poly(i), 1e-2f);
  }
}

TEST(SocialPeopleCriticTest, PluginlibLoadsSocialPeopleCritic)
{
  pluginlib::ClassLoader<mppi::critics::CriticFunction> loader(
    "nav2_mppi_controller", "mppi::critics::CriticFunction");
  ASSERT_TRUE(loader.isClassAvailable("mppi::critics::SocialPeopleCritic"));
  auto instance = loader.createSharedInstance("mppi::critics::SocialPeopleCritic");
  EXPECT_NE(instance, nullptr);
}

TEST(SocialPeopleCriticTest, PerformanceBenchmark1500x56With5Pedestrians)
{
  auto fp_geom = SocialPeopleCritic::buildFootprintGeometry(makeSlinkyProFootprint());

  const size_t batch = 1500;
  const size_t steps = 56;
  xt::xtensor<float, 2> traj_x = xt::zeros<float>({batch, steps});
  xt::xtensor<float, 2> traj_y = xt::zeros<float>({batch, steps});
  xt::xtensor<float, 2> traj_yaws = xt::zeros<float>({batch, steps});

  std::vector<PersonTrack> people(5);
  for (size_t i = 0; i < 5; ++i) {
    people[i].x = 1.5f + 0.5f * static_cast<float>(i);
    people[i].y = -1.0f + 0.4f * static_cast<float>(i);
    people[i].vx = 0.6f;
    people[i].vy = 0.2f;
    people[i].yaw = std::atan2(0.2f, 0.6f);
    people[i].is_stationary = false;
  }

  SocialPeopleConfig cfg;
  cfg.consider_footprint = true;
  cfg.trajectory_point_step = 2;

  // Warmup
  (void)SocialPeopleCritic::computeSocialCosts(
    traj_x, traj_y, traj_yaws, 0.05f, people, fp_geom, cfg);

  constexpr int kRuns = 20;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < kRuns; ++r) {
    auto c = SocialPeopleCritic::computeSocialCosts(
      traj_x, traj_y, traj_yaws, 0.05f, people, fp_geom, cfg);
    EXPECT_EQ(c.shape(0), batch);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kRuns);

  std::cout << "[BENCHMARK] SocialPeopleCritic (1500x56, step=2, 5 peds, footprint=true): "
            << avg_ms << " ms/cycle" << std::endl;

  // Must comfortably fit below half of a 20 Hz (50 ms) controller budget even under CPU load
  EXPECT_LT(avg_ms, 25.0);
}

TEST(SocialPeopleCriticTest, SocialMomentumReactiveFilterAndSign)
{
  SocialMomentumConfig sm_cfg;
  sm_cfg.enable = true;
  sm_cfg.interaction_radius = 3.5f;
  sm_cfg.fov_angle = static_cast<float>(M_PI_2);
  sm_cfg.deadband = 0.05f;
  sm_cfg.dominant_side = "right";

  // Robot at origin facing +x, moving at (0.5, 0.0)
  const float rx = 0.0f, ry = 0.0f, ryaw = 0.0f, rvx = 0.5f, rvy = 0.0f;

  // 1. Pedestrian ahead & slightly to the left (y > 0) approaching -> CCW / right passing (+1.0)
  PersonTrack ped_left;
  ped_left.x = 2.0f;  ped_left.y = 0.4f;
  ped_left.vx = -0.5f; ped_left.vy = 0.0f;
  ped_left.is_stationary = false;

  // 2. Pedestrian ahead & slightly to the right (y < 0) approaching -> CW / left passing (-1.0)
  PersonTrack ped_right;
  ped_right.x = 2.0f;  ped_right.y = -0.4f;
  ped_right.vx = -0.5f; ped_right.vy = 0.0f;
  ped_right.is_stationary = false;

  // 3. Pedestrian stationary directly ahead -> |Lz0| < deadband -> uses dominant_side ("right" -> +1.0)
  PersonTrack ped_front;
  ped_front.x = 2.0f; ped_front.y = 0.0f;
  ped_front.vx = 0.0f; ped_front.vy = 0.0f;
  ped_front.is_stationary = true;

  // 4. Pedestrian behind robot (|rel_angle| > pi/2) -> must be filtered out
  PersonTrack ped_behind;
  ped_behind.x = -1.5f; ped_behind.y = 0.2f;

  // 5. Pedestrian beyond interaction_radius (5.0m > 3.5m) -> must be filtered out
  PersonTrack ped_far;
  ped_far.x = 5.0f; ped_far.y = 0.0f;

  auto interactions = SocialPeopleCritic::computeReactiveInteractions(
    rx, ry, ryaw, rvx, rvy, {ped_left, ped_right, ped_front, ped_behind, ped_far}, sm_cfg);

  ASSERT_EQ(interactions.size(), 3u);

  EXPECT_GT(interactions[0].desired_sign, 0.0f);
  EXPECT_FALSE(interactions[0].used_default_tiebreak);

  EXPECT_LT(interactions[1].desired_sign, 0.0f);
  EXPECT_FALSE(interactions[1].used_default_tiebreak);

  EXPECT_GT(interactions[2].desired_sign, 0.0f);
  EXPECT_TRUE(interactions[2].used_default_tiebreak);

  // Switch dominant_side to "left" -> tie-break should now yield -1.0
  sm_cfg.dominant_side = "left";
  auto tie_left = SocialPeopleCritic::computeReactiveInteractions(
    rx, ry, ryaw, rvx, rvy, {ped_front}, sm_cfg);
  ASSERT_EQ(tie_left.size(), 1u);
  EXPECT_LT(tie_left[0].desired_sign, 0.0f);
  EXPECT_TRUE(tie_left[0].used_default_tiebreak);
}

TEST(SocialPeopleCriticTest, SocialMomentumCostPenalizesInversionAndIsNonNegative)
{
  SocialMomentumConfig sm_cfg;
  sm_cfg.enable = true;
  sm_cfg.cost_weight = 6.0f;
  sm_cfg.horizon_s = 1.2f;
  sm_cfg.legibility_gain = 1.0f;
  sm_cfg.momentum_scale = 0.5f;
  sm_cfg.inversion_penalty = 2.5f;

  // Pedestrian at (2.0, 0.3) approaching at (-0.5, 0.0) -> desired_sign = +1.0 (CCW, pass right)
  PersonTrack ped;
  ped.x = 2.0f; ped.y = 0.3f;
  ped.vx = -0.5f; ped.vy = 0.0f;
  ped.is_stationary = false;

  auto interactions = SocialPeopleCritic::computeReactiveInteractions(
    0.0f, 0.0f, 0.0f, 0.5f, 0.0f, {ped}, sm_cfg);
  ASSERT_EQ(interactions.size(), 1u);
  ASSERT_GT(interactions[0].desired_sign, 0.0f);

  // 2 trajectories, 24 steps at dt=0.05s (1.2s)
  // Traj 0: curves right (y goes negative) -> reinforces CCW passing (aligned_L > 0)
  // Traj 1: curves left (y goes to +1.0, crossing in front of person) -> inverts sign (aligned_L < 0)
  const size_t steps = 24;
  const float dt = 0.05f;
  xt::xtensor<float, 2> traj_x = xt::zeros<float>({2UL, steps});
  xt::xtensor<float, 2> traj_y = xt::zeros<float>({2UL, steps});
  xt::xtensor<float, 2> traj_yaws = xt::zeros<float>({2UL, steps});
  xt::xtensor<float, 2> state_vx = xt::full_like(traj_x, 0.5f);
  xt::xtensor<float, 2> state_vy = xt::zeros<float>({2UL, steps});

  for (size_t k = 0; k < steps; ++k) {
    const float t = static_cast<float>(k + 1) * dt;
    traj_x(0, k) = 0.45f * t;
    traj_y(0, k) = -0.25f * t;
    traj_yaws(0, k) = std::atan2(-0.25f, 0.45f);

    traj_x(1, k) = 0.35f * t;
    traj_y(1, k) = 0.80f * t;
    traj_yaws(1, k) = std::atan2(0.80f, 0.35f);
  }

  auto sm_costs = SocialPeopleCritic::computeSocialMomentumCosts(
    traj_x, traj_y, traj_yaws, state_vx, state_vy, false, dt, 2, interactions, sm_cfg);

  ASSERT_EQ(sm_costs.shape(0), 2u);
  EXPECT_GE(sm_costs(0), 0.0f);
  EXPECT_GE(sm_costs(1), 0.0f);
  // Inverting trajectory must be penalized significantly more than legible trajectory
  EXPECT_GT(sm_costs(1), sm_costs(0) * 3.0f);

  // Finite-difference fallback (empty state_vx) must produce consistent ordering
  xt::xtensor<float, 2> empty_vel;
  auto sm_costs_fd = SocialPeopleCritic::computeSocialMomentumCosts(
    traj_x, traj_y, traj_yaws, empty_vel, empty_vel, false, dt, 2, interactions, sm_cfg);
  EXPECT_GE(sm_costs_fd(0), 0.0f);
  EXPECT_GT(sm_costs_fd(1), sm_costs_fd(0) * 3.0f);

  // Disabled flag -> zero cost
  sm_cfg.enable = false;
  auto sm_costs_off = SocialPeopleCritic::computeSocialMomentumCosts(
    traj_x, traj_y, traj_yaws, state_vx, state_vy, false, dt, 2, interactions, sm_cfg);
  EXPECT_FLOAT_EQ(sm_costs_off(0), 0.0f);
  EXPECT_FLOAT_EQ(sm_costs_off(1), 0.0f);
}

TEST(SocialPeopleCriticTest, PerformanceBenchmarkWithSocialMomentum1500x56)
{
  auto fp_geom = SocialPeopleCritic::buildFootprintGeometry(makeSlinkyProFootprint());

  const size_t batch = 1500;
  const size_t steps = 56;
  xt::xtensor<float, 2> traj_x = xt::zeros<float>({batch, steps});
  xt::xtensor<float, 2> traj_y = xt::zeros<float>({batch, steps});
  xt::xtensor<float, 2> traj_yaws = xt::zeros<float>({batch, steps});
  xt::xtensor<float, 2> state_vx = xt::full_like(traj_x, 0.4f);
  xt::xtensor<float, 2> state_vy = xt::zeros<float>({batch, steps});

  std::vector<PersonTrack> people(5);
  for (size_t i = 0; i < 5; ++i) {
    people[i].x = 1.5f + 0.35f * static_cast<float>(i);
    people[i].y = -0.8f + 0.4f * static_cast<float>(i);
    people[i].vx = -0.5f;
    people[i].vy = 0.1f;
    people[i].yaw = std::atan2(0.1f, -0.5f);
    people[i].is_stationary = false;
  }

  SocialPeopleConfig cfg;
  cfg.consider_footprint = true;
  cfg.trajectory_point_step = 2;

  SocialMomentumConfig sm_cfg;
  sm_cfg.enable = true;

  auto interactions = SocialPeopleCritic::computeReactiveInteractions(
    0.0f, 0.0f, 0.0f, 0.4f, 0.0f, people, sm_cfg);
  ASSERT_EQ(interactions.size(), 5u);

  // Warmup
  (void)SocialPeopleCritic::computeSocialMomentumCosts(
    traj_x, traj_y, traj_yaws, state_vx, state_vy, false, 0.05f, 2, interactions, sm_cfg);

  constexpr int kRuns = 20;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < kRuns; ++r) {
    auto c1 = SocialPeopleCritic::computeSocialCosts(
      traj_x, traj_y, traj_yaws, 0.05f, people, fp_geom, cfg);
    auto c2 = SocialPeopleCritic::computeSocialMomentumCosts(
      traj_x, traj_y, traj_yaws, state_vx, state_vy, false, 0.05f, 2, interactions, sm_cfg);
    EXPECT_EQ(c1.shape(0), batch);
    EXPECT_EQ(c2.shape(0), batch);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kRuns);

  std::cout << "[BENCHMARK] SocialPeople + SocialMomentum (1500x56, step=2, 5 peds): "
            << avg_ms << " ms/cycle" << std::endl;

  EXPECT_LT(avg_ms, 25.0);
}

