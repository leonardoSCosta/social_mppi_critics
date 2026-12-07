#ifndef SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_
#define SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <xtensor/xtensor.hpp>

#include "geometry_msgs/msg/point.hpp"
#include "nav2_mppi_controller/critic_function.hpp"
#include "people_msgs/msg/people.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_publisher.hpp"
#include "tf2_ros/buffer.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace mppi::critics
{

struct PersonTrack
{
  float x{0.0f};
  float y{0.0f};
  float vx{0.0f};
  float vy{0.0f};
  float yaw{0.0f};
  bool is_stationary{true};
};

struct FootprintGeometry
{
  bool is_valid{false};
  bool is_axis_aligned_rect{false};
  float x_min{0.0f};
  float x_max{0.0f};
  float y_min{0.0f};
  float y_max{0.0f};
  std::vector<std::pair<float, float>> vertices;
};

struct SocialPeopleConfig
{
  float cost_weight{15.0f};
  int cost_power{1};
  float max_person_dist{6.0f};
  float max_prediction_horizon_s{2.5f};
  int trajectory_point_step{2};
  bool consider_footprint{true};
  float robot_radius{0.25f};
  float intimate_radius{0.45f};
  float intimate_cost{200.0f};
  float personal_sigma_side{0.45f};
  float front_elongation_ratio{2.0f};
  float velocity_elongation_gain{0.50f};
  float stationary_vel_threshold{0.12f};
};

/**
 * @class mppi::critics::SocialPeopleCritic
 * @brief Spatio-temporal social navigation critic plugin for nav2_mppi_controller.
 *
 * Evaluates MPPI candidate trajectories against predicted future pedestrian positions
 * from /people using vectorized xtensor operations, asymmetric Dual-Gaussian personal
 * zones, severe intimate zone penalties, and configurable robot footprint geometry.
 */
class SocialPeopleCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

  /**
   * @brief Build a FootprintGeometry representation from a costmap footprint polygon.
   */
  static FootprintGeometry buildFootprintGeometry(
    const std::vector<geometry_msgs::msg::Point> & footprint);

  /**
   * @brief Transform a people_msgs::msg::People message into target_frame.
   * Positions are translated and rotated; velocities are rotated only.
   */
  static std::vector<PersonTrack> extractPeopleInFrame(
    const people_msgs::msg::People & msg,
    const std::string & target_frame,
    const std::shared_ptr<tf2_ros::Buffer> & tf_buffer,
    float stationary_vel_threshold,
    const rclcpp::Logger & logger);

  /**
   * @brief Pure vectorized evaluation of social costs for a batch of MPPI trajectories.
   * @param traj_x Shape (batch_size, time_steps)
   * @param traj_y Shape (batch_size, time_steps)
   * @param traj_yaws Shape (batch_size, time_steps)
   * @param model_dt Time step between trajectory points (s)
   * @param people Active pedestrian tracks in the trajectory frame
   * @param footprint Local robot footprint geometry (used when config.consider_footprint is true)
   * @param config Critic parameters
   * @return 1D xtensor of shape (batch_size) with per-trajectory social costs
   */
  static xt::xtensor<float, 1> computeSocialCosts(
    const xt::xtensor<float, 2> & traj_x,
    const xt::xtensor<float, 2> & traj_y,
    const xt::xtensor<float, 2> & traj_yaws,
    float model_dt,
    const std::vector<PersonTrack> & people,
    const FootprintGeometry & footprint,
    const SocialPeopleConfig & config);

protected:
  void peopleCallback(const people_msgs::msg::People::SharedPtr msg);

  std::vector<PersonTrack> getFreshPeopleInGlobalFrame(
    float robot_x,
    float robot_y);

  void publishDebugMarkers(
    const std::vector<PersonTrack> & people,
    float horizon_s);

  // Parameters
  SocialPeopleConfig config_;
  std::string people_topic_{"/people"};
  double people_timeout_s_{1.5};
  bool debug_mode_{false};

  // Frame & TF
  std::string global_frame_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  rclcpp::Clock::SharedPtr clock_;

  // Thread-safe /people buffer
  std::mutex people_mutex_;
  people_msgs::msg::People::SharedPtr last_people_msg_;
  rclcpp::Time last_people_time_{0, 0, RCL_ROS_TIME};
  bool has_people_msg_{false};

  // ROS interfaces
  rclcpp::Subscription<people_msgs::msg::People>::SharedPtr people_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
};

}  // namespace mppi::critics

#endif  // SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_

