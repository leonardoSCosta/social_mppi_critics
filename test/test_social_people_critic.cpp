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

  // Must comfortably fit well below a 20-30 Hz controller budget
  EXPECT_LT(avg_ms, 10.0);
}

