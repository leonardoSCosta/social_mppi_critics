#ifndef SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_
#define SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <xtensor/xtensor.hpp>

#include "geometry_msgs/msg/point.hpp"
#include "nav2_mppi_controller/critic_function.hpp"
#include "people_msgs/msg/people.hpp"
#include "rclcpp/rclcpp.hpp"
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

struct SocialMomentumConfig
{
  bool enable{true};
  float cost_weight{6.0f};
  float interaction_radius{3.5f};
  float fov_angle{1.5708f};
  float horizon_s{1.2f};
  float deadband{0.05f};
  std::string dominant_side{"right"};
  float legibility_gain{1.0f};
  float momentum_scale{0.5f};
  float inversion_penalty{2.5f};
};

struct ReactiveAgentInteraction
{
  PersonTrack person;
  float dist0{0.0f};
  float lz0{0.0f};
  float desired_sign{1.0f};  // +1.0 CCW (right passing), -1.0 CW (left passing)
  float weight{1.0f};
  bool used_default_tiebreak{false};
};

/**
 * @class mppi::critics::SocialPeopleCritic
 * @brief Spatio-temporal social navigation critic plugin for nav2_mppi_controller.
 *
 * Evaluates MPPI candidate trajectories against predicted future pedestrian positions
 * from /people using vectorized xtensor operations, asymmetric Dual-Gaussian personal
 * zones, severe intimate zone penalties, configurable robot footprint geometry, and
 * an optional Social Momentum legibility term.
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
   * @brief Pure vectorized evaluation of proxemic + intimate social costs for a batch of trajectories.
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

  /**
   * @brief Filter pedestrians within interaction_radius & frontal FOV and compute pairwise
   * angular momentum Lz0, desired passing sign, and inverse-distance weight.
   */
  static std::vector<ReactiveAgentInteraction> computeReactiveInteractions(
    float robot_x,
    float robot_y,
    float robot_yaw,
    float robot_vx,
    float robot_vy,
    const std::vector<PersonTrack> & people,
    const SocialMomentumConfig & sm_cfg);

  /**
   * @brief Pure vectorized evaluation of non-negative Social Momentum costs over the
   * legibility horizon sm_cfg.horizon_s.
   */
  static xt::xtensor<float, 1> computeSocialMomentumCosts(
    const xt::xtensor<float, 2> & traj_x,
    const xt::xtensor<float, 2> & traj_y,
    const xt::xtensor<float, 2> & traj_yaws,
    const xt::xtensor<float, 2> & state_vx,
    const xt::xtensor<float, 2> & state_vy,
    bool is_holonomic,
    float model_dt,
    int trajectory_point_step,
    const std::vector<ReactiveAgentInteraction> & interactions,
    const SocialMomentumConfig & sm_cfg);

protected:
  void peopleCallback(const people_msgs::msg::People::SharedPtr msg);

  std::vector<PersonTrack> getFreshPeopleInGlobalFrame(
    float robot_x,
    float robot_y);

  void publishDebugMarkers(
    const std::vector<PersonTrack> & people,
    float horizon_s);

  void publishSocialMomentumMarkers(
    float robot_x,
    float robot_y,
    const std::vector<ReactiveAgentInteraction> & interactions);

  void clearSocialMomentumMarkersIfActive();

  // Parameters
  SocialPeopleConfig config_;
  SocialMomentumConfig sm_config_;
  std::string people_topic_{"/people"};
  double people_timeout_s_{1.5};
  bool debug_mode_{false};
  bool sm_debug_markers_{false};
  std::string sm_debug_topic_{"~/social_momentum_markers"};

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
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr sm_debug_pub_;

  // Rate limiting & cleanup state for Social Momentum markers
  rclcpp::Time last_sm_debug_pub_time_{0, 0, RCL_ROS_TIME};
  bool has_published_sm_debug_{false};
  bool sm_markers_active_{false};
};

}  // namespace mppi::critics

#endif  // SOCIAL_MPPI_CRITICS__SOCIAL_PEOPLE_CRITIC_HPP_
