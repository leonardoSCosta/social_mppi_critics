#include "social_mppi_critics/social_people_critic.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <xtensor/xbuilder.hpp>
#include <xtensor/xmath.hpp>
#include <xtensor/xnoalias.hpp>
#include <xtensor/xview.hpp>

#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace mppi::critics
{

using xt::evaluation_strategy::immediate;

void SocialPeopleCritic::initialize()
{
  auto node = parent_.lock();
  if (!node) {
    throw std::runtime_error("Failed to lock LifecycleNode in SocialPeopleCritic::initialize");
  }

  clock_ = node->get_clock();
  global_frame_ = costmap_ros_->getGlobalFrameID();
  tf_buffer_ = costmap_ros_->getTfBuffer();

  auto getParam = parameters_handler_->getParamGetter(name_);

  // Static parameters (affect ROS interfaces created at initialization)
  getParam(people_topic_, "people_topic", std::string("/people"), ParameterType::Static);
  getParam(debug_mode_, "debug_mode", false, ParameterType::Static);

  // Dynamic parameters (tunable at runtime)
  getParam(config_.cost_power, "cost_power", 1);
  getParam(config_.cost_weight, "cost_weight", 15.0f);
  getParam(people_timeout_s_, "people_timeout_s", 1.5);
  getParam(config_.max_person_dist, "max_person_dist", 6.0f);
  getParam(config_.max_prediction_horizon_s, "max_prediction_horizon_s", 2.5f);
  getParam(config_.trajectory_point_step, "trajectory_point_step", 2);
  getParam(config_.consider_footprint, "consider_footprint", true);
  getParam(config_.robot_radius, "robot_radius", 0.25f);
  getParam(config_.intimate_radius, "intimate_radius", 0.45f);
  getParam(config_.intimate_cost, "intimate_cost", 200.0f);
  getParam(config_.personal_sigma_side, "personal_sigma_side", 0.45f);
  getParam(config_.front_elongation_ratio, "front_elongation_ratio", 2.0f);
  getParam(config_.velocity_elongation_gain, "velocity_elongation_gain", 0.50f);
  getParam(config_.stationary_vel_threshold, "stationary_vel_threshold", 0.12f);

  // Subscribe to /people using BestEffort QoS (compatible with Reliable & SensorData publishers)
  people_sub_ = node->create_subscription<people_msgs::msg::People>(
    people_topic_, rclcpp::SensorDataQoS(),
    std::bind(&SocialPeopleCritic::peopleCallback, this, std::placeholders::_1));

  if (debug_mode_) {
    marker_pub_ = node->create_publisher<visualization_msgs::msg::MarkerArray>(
      "social_people_markers", rclcpp::SystemDefaultsQoS());
  }

  RCLCPP_INFO(
    logger_,
    "SocialPeopleCritic initialized (topic: %s, weight: %.2f, power: %d, consider_footprint: %s, "
    "intimate_r: %.2fm, intimate_cost: %.1f, debug: %s)",
    people_topic_.c_str(),
    config_.cost_weight,
    config_.cost_power,
    config_.consider_footprint ? "true" : "false",
    config_.intimate_radius,
    config_.intimate_cost,
    debug_mode_ ? "true" : "false");
}

void SocialPeopleCritic::peopleCallback(const people_msgs::msg::People::SharedPtr msg)
{
  if (!msg) {
    return;
  }
  std::lock_guard<std::mutex> lock(people_mutex_);
  last_people_msg_ = msg;
  if (clock_) {
    last_people_time_ = clock_->now();
  }
  has_people_msg_ = true;
}

FootprintGeometry SocialPeopleCritic::buildFootprintGeometry(
  const std::vector<geometry_msgs::msg::Point> & footprint)
{
  FootprintGeometry geom;
  if (footprint.size() < 3) {
    return geom;
  }

  geom.is_valid = true;
  geom.vertices.reserve(footprint.size());

  float x_min = std::numeric_limits<float>::max();
  float x_max = std::numeric_limits<float>::lowest();
  float y_min = std::numeric_limits<float>::max();
  float y_max = std::numeric_limits<float>::lowest();

  for (const auto & pt : footprint) {
    const float fx = static_cast<float>(pt.x);
    const float fy = static_cast<float>(pt.y);
    geom.vertices.emplace_back(fx, fy);
    x_min = std::min(x_min, fx);
    x_max = std::max(x_max, fx);
    y_min = std::min(y_min, fy);
    y_max = std::max(y_max, fy);
  }

  geom.x_min = x_min;
  geom.x_max = x_max;
  geom.y_min = y_min;
  geom.y_max = y_max;

  // Detect axis-aligned rectangle (fast path for standard rectangular footprints like slinky_pro)
  if (geom.vertices.size() == 4) {
    constexpr float eps = 1e-4f;
    bool all_corners_on_bbox = true;
    for (const auto & [vx, vy] : geom.vertices) {
      const bool on_x = (std::abs(vx - x_min) < eps) || (std::abs(vx - x_max) < eps);
      const bool on_y = (std::abs(vy - y_min) < eps) || (std::abs(vy - y_max) < eps);
      if (!on_x || !on_y) {
        all_corners_on_bbox = false;
        break;
      }
    }
    if (all_corners_on_bbox && (x_max - x_min > eps) && (y_max - y_min > eps)) {
      geom.is_axis_aligned_rect = true;
    }
  }

  return geom;
}

std::vector<PersonTrack> SocialPeopleCritic::extractPeopleInFrame(
  const people_msgs::msg::People & msg,
  const std::string & target_frame,
  const std::shared_ptr<tf2_ros::Buffer> & tf_buffer,
  float stationary_vel_threshold,
  const rclcpp::Logger & logger)
{
  std::vector<PersonTrack> tracks;
  tracks.reserve(msg.people.size());

  const bool needs_transform =
    !msg.header.frame_id.empty() && !target_frame.empty() &&
    msg.header.frame_id != target_frame;

  geometry_msgs::msg::TransformStamped tf_stamped;
  double tf_yaw = 0.0;

  if (needs_transform) {
    if (!tf_buffer) {
      return tracks;
    }
    try {
      tf_stamped = tf_buffer->lookupTransform(
        target_frame, msg.header.frame_id,
        tf2::TimePointZero, tf2::durationFromSec(0.2));
      tf_yaw = tf2::getYaw(tf_stamped.transform.rotation);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(
        logger, "SocialPeopleCritic: failed to transform /people from '%s' to '%s': %s",
        msg.header.frame_id.c_str(), target_frame.c_str(), ex.what());
      return tracks;
    }
  }

  const double cos_tf = std::cos(tf_yaw);
  const double sin_tf = std::sin(tf_yaw);

  for (const auto & person : msg.people) {
    if (!std::isfinite(person.position.x) || !std::isfinite(person.position.y)) {
      continue;
    }

    geometry_msgs::msg::Point pos_out = person.position;
    double vx_out = std::isfinite(person.velocity.x) ? person.velocity.x : 0.0;
    double vy_out = std::isfinite(person.velocity.y) ? person.velocity.y : 0.0;

    if (needs_transform) {
      tf2::doTransform(person.position, pos_out, tf_stamped);
      const double vx_rot = vx_out * cos_tf - vy_out * sin_tf;
      const double vy_rot = vx_out * sin_tf + vy_out * cos_tf;
      vx_out = vx_rot;
      vy_out = vy_rot;
    }

    const float speed = static_cast<float>(std::hypot(vx_out, vy_out));
    PersonTrack track;
    track.x = static_cast<float>(pos_out.x);
    track.y = static_cast<float>(pos_out.y);
    track.vx = static_cast<float>(vx_out);
    track.vy = static_cast<float>(vy_out);
    track.is_stationary = (speed < stationary_vel_threshold);
    track.yaw = track.is_stationary ? 0.0f : static_cast<float>(std::atan2(vy_out, vx_out));
    tracks.push_back(track);
  }

  return tracks;
}

std::vector<PersonTrack> SocialPeopleCritic::getFreshPeopleInGlobalFrame(
  float robot_x,
  float robot_y)
{
  people_msgs::msg::People::SharedPtr msg_copy;
  {
    std::lock_guard<std::mutex> lock(people_mutex_);
    if (!has_people_msg_ || !last_people_msg_) {
      return {};
    }
    if (clock_ && people_timeout_s_ > 0.0) {
      const double age = (clock_->now() - last_people_time_).seconds();
      if (age > people_timeout_s_) {
        return {};
      }
    }
    msg_copy = last_people_msg_;
  }

  if (msg_copy->people.empty()) {
    return {};
  }

  auto all_people = extractPeopleInFrame(
    *msg_copy, global_frame_, tf_buffer_, config_.stationary_vel_threshold, logger_);

  if (config_.max_person_dist <= 0.0f) {
    return all_people;
  }

  const float max_dist_sq = config_.max_person_dist * config_.max_person_dist;
  std::vector<PersonTrack> nearby;
  nearby.reserve(all_people.size());
  for (const auto & p : all_people) {
    const float dx = p.x - robot_x;
    const float dy = p.y - robot_y;
    if (dx * dx + dy * dy <= max_dist_sq) {
      nearby.push_back(p);
    }
  }
  return nearby;
}

xt::xtensor<float, 1> SocialPeopleCritic::computeSocialCosts(
  const xt::xtensor<float, 2> & traj_x_full,
  const xt::xtensor<float, 2> & traj_y_full,
  const xt::xtensor<float, 2> & traj_yaws_full,
  float model_dt,
  const std::vector<PersonTrack> & people,
  const FootprintGeometry & footprint,
  const SocialPeopleConfig & config)
{
  const size_t batch_size = traj_x_full.shape(0);
  const size_t total_steps = traj_x_full.shape(1);
  xt::xtensor<float, 1> total_cost = xt::zeros<float>({batch_size});

  if (people.empty() || batch_size == 0 || total_steps == 0) {
    return total_cost;
  }

  const size_t step = static_cast<size_t>(std::max(1, config.trajectory_point_step));
  auto traj_x = xt::view(traj_x_full, xt::all(), xt::range(0, total_steps, step));
  auto traj_y = xt::view(traj_y_full, xt::all(), xt::range(0, total_steps, step));
  auto traj_yaws = xt::view(traj_yaws_full, xt::all(), xt::range(0, total_steps, step));

  const size_t num_steps = traj_x.shape(1);

  // Future time vector: in MPPI optimizer, index k=0 corresponds to t = 1 * model_dt
  xt::xtensor<float, 2> t_pred = xt::zeros<float>({1UL, num_steps});
  for (size_t j = 0; j < num_steps; ++j) {
    const float tj = static_cast<float>(j * step + 1) * model_dt;
    t_pred(0, j) =
      (config.max_prediction_horizon_s > 0.0f) ?
      std::min(tj, config.max_prediction_horizon_s) : tj;
  }

  const bool use_footprint = config.consider_footprint && footprint.is_valid;
  xt::xtensor<float, 2> cos_r;
  xt::xtensor<float, 2> sin_r;
  if (use_footprint) {
    cos_r = xt::cos(traj_yaws);
    sin_r = xt::sin(traj_yaws);
  }

  const float sigma_side = std::max(0.05f, config.personal_sigma_side);
  const float inv_2_s2_side = 0.5f / (sigma_side * sigma_side);
  const float intimate_r = std::max(0.0f, config.intimate_radius);
  const float intimate_r_sq = intimate_r * intimate_r;
  const float intimate_r_denom = std::max(0.05f, intimate_r);
  const float robot_r = std::max(0.0f, config.robot_radius);

  // Pre-allocate reusable 2D buffers outside the person loop to avoid per-person heap allocations
  const std::array<size_t, 2> shape2d = {batch_size, num_steps};
  xt::xtensor<float, 2> rx = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> ry = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> lx = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> ly = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> d_surf_sq = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> rel_x_world = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> rel_y_world = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> long_coord = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> lat_coord = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> step_cost = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> px_t = xt::empty<float>({1UL, num_steps});
  xt::xtensor<float, 2> py_t = xt::empty<float>({1UL, num_steps});

  for (const auto & person : people) {
    // Materialized predicted pedestrian positions: shape (1, num_steps)
    xt::noalias(px_t) = person.x + person.vx * t_pred;
    xt::noalias(py_t) = person.y + person.vy * t_pred;

    if (use_footprint) {
      // Pedestrian relative to robot origin in world frame, rotated into robot local frame
      auto wx = px_t - traj_x;
      auto wy = py_t - traj_y;

      xt::noalias(rx) = wx * cos_r + wy * sin_r;
      xt::noalias(ry) = -wx * sin_r + wy * cos_r;

      if (footprint.is_axis_aligned_rect) {
        // Exact O(1) vectorized closest point on rectangular footprint [x_min, x_max] x [y_min, y_max]
        xt::noalias(lx) = rx - xt::clip(rx, footprint.x_min, footprint.x_max);
        xt::noalias(ly) = ry - xt::clip(ry, footprint.y_min, footprint.y_max);
      } else {
        // General vectorized polygon distance (minimum distance to edges + ray-casting interior test)
        const size_t num_v = footprint.vertices.size();
        xt::xtensor<float, 2> min_d2 =
          xt::full_like(rx, std::numeric_limits<float>::infinity());
        lx.fill(0.0f);
        ly.fill(0.0f);
        xt::xtensor<float, 2> crossings = xt::zeros<float>(shape2d);

        for (size_t e = 0; e < num_v; ++e) {
          const float ax = footprint.vertices[e].first;
          const float ay = footprint.vertices[e].second;
          const float bx = footprint.vertices[(e + 1) % num_v].first;
          const float by = footprint.vertices[(e + 1) % num_v].second;
          const float abx = bx - ax;
          const float aby = by - ay;
          const float ab_len_sq = abx * abx + aby * aby;

          xt::xtensor<float, 2> lx_e;
          xt::xtensor<float, 2> ly_e;
          if (ab_len_sq > 1e-8f) {
            auto t_edge = xt::clip(((rx - ax) * abx + (ry - ay) * aby) / ab_len_sq, 0.0f, 1.0f);
            lx_e = rx - (ax + t_edge * abx);
            ly_e = ry - (ay + t_edge * aby);
          } else {
            lx_e = rx - ax;
            ly_e = ry - ay;
          }

          xt::xtensor<float, 2> d2_e = lx_e * lx_e + ly_e * ly_e;
          auto closer = d2_e < min_d2;
          lx = xt::where(closer, lx_e, lx);
          ly = xt::where(closer, ly_e, ly);
          min_d2 = xt::where(closer, d2_e, min_d2);

          // Ray-casting test along +x for point-in-polygon (kept in float SIMD)
          if (std::abs(aby) > 1e-6f) {
            auto cond_y = ((ay > ry) && (by <= ry)) || ((by > ry) && (ay <= ry));
            auto x_intersect = ax + (ry - ay) * (abx / aby);
            crossings += xt::where(cond_y && (rx < x_intersect), 1.0f, 0.0f);
          }
        }

        auto inside = xt::fmod(crossings, 2.0f) > 0.5f;
        lx = xt::where(inside, 0.0f, lx);
        ly = xt::where(inside, 0.0f, ly);
      }

      xt::noalias(d_surf_sq) = lx * lx + ly * ly;
      // Vector (q_robot_surface - p_person) in robot frame is (-lx, -ly); rotate back to world frame
      xt::noalias(rel_x_world) = -lx * cos_r + ly * sin_r;
      xt::noalias(rel_y_world) = -lx * sin_r - ly * cos_r;
    } else {
      // Circular robot approximation
      auto dx = traj_x - px_t;
      auto dy = traj_y - py_t;
      xt::noalias(lx) = xt::sqrt(dx * dx + dy * dy);  // reuse lx as d_center
      xt::noalias(ly) = xt::maximum(0.0f, lx - robot_r);  // reuse ly as d_surf
      xt::noalias(d_surf_sq) = ly * ly;
      auto scale = xt::where(lx > 1e-4f, ly / lx, 0.0f);
      xt::noalias(rel_x_world) = dx * scale;
      xt::noalias(rel_y_world) = dy * scale;
    }

    // Asymmetric Dual-Gaussian personal zone in pedestrian heading frame
    if (!person.is_stationary) {
      const float cp = std::cos(person.yaw);
      const float sp = std::sin(person.yaw);
      const float speed = std::hypot(person.vx, person.vy);
      const float sigma_front =
        sigma_side * std::max(1.0f, config.front_elongation_ratio) *
        (1.0f + std::max(0.0f, config.velocity_elongation_gain) * speed);
      const float inv_2_s2_front = 0.5f / (sigma_front * sigma_front);

      xt::noalias(long_coord) = rel_x_world * cp + rel_y_world * sp;
      xt::noalias(lat_coord) = -rel_x_world * sp + rel_y_world * cp;

      auto long_sq = long_coord * long_coord;
      auto exponent = -(
        xt::where(long_coord >= 0.0f, long_sq * inv_2_s2_front, long_sq * inv_2_s2_side) +
        (lat_coord * lat_coord) * inv_2_s2_side);
      // Skip expensive exp() where exponent < -4.0 (exp(-4) ~= 0.018 < 0.02 cutoff)
      xt::noalias(step_cost) = xt::where(exponent > -4.0f, xt::exp(xt::maximum(exponent, -4.0f)), 0.0f);
    } else {
      auto exponent = -d_surf_sq * inv_2_s2_side;
      xt::noalias(step_cost) = xt::where(exponent > -4.0f, xt::exp(xt::maximum(exponent, -4.0f)), 0.0f);
    }

    // Severe penalty inside intimate zone (only evaluate sqrt on elements inside intimate_r_sq)
    auto intimate_violation = xt::where(
      d_surf_sq < intimate_r_sq,
      config.intimate_cost *
      (1.0f + (intimate_r - xt::sqrt(xt::minimum(d_surf_sq, intimate_r_sq))) / intimate_r_denom),
      0.0f);

    total_cost += xt::sum(step_cost + intimate_violation, {1}, immediate);
  }

  xt::xtensor<float, 1> weighted =
    (total_cost / static_cast<float>(num_steps)) * config.cost_weight;

  if (config.cost_power > 1) {
    return xt::pow(weighted, config.cost_power);
  }
  return weighted;
}

void SocialPeopleCritic::publishDebugMarkers(
  const std::vector<PersonTrack> & people,
  float horizon_s)
{
  if (!marker_pub_ || !clock_) {
    return;
  }

  visualization_msgs::msg::MarkerArray array;
  const auto stamp = clock_->now();

  visualization_msgs::msg::Marker clear_marker;
  clear_marker.header.frame_id = global_frame_;
  clear_marker.header.stamp = stamp;
  clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
  array.markers.push_back(clear_marker);

  const float pred_horizon =
    (config_.max_prediction_horizon_s > 0.0f) ?
    std::min(horizon_s, config_.max_prediction_horizon_s) : horizon_s;

  for (size_t i = 0; i < people.size(); ++i) {
    const auto & p = people[i];
    const int id = static_cast<int>(i);

    // 1. Intimate zone cylinder at current position
    visualization_msgs::msg::Marker intimate_m;
    intimate_m.header.frame_id = global_frame_;
    intimate_m.header.stamp = stamp;
    intimate_m.ns = "intimate_zones";
    intimate_m.id = id;
    intimate_m.type = visualization_msgs::msg::Marker::CYLINDER;
    intimate_m.action = visualization_msgs::msg::Marker::ADD;
    intimate_m.lifetime = rclcpp::Duration::from_seconds(0.3);
    intimate_m.pose.position.x = p.x;
    intimate_m.pose.position.y = p.y;
    intimate_m.pose.position.z = 0.05;
    intimate_m.pose.orientation.w = 1.0;
    intimate_m.scale.x = config_.intimate_radius * 2.0;
    intimate_m.scale.y = config_.intimate_radius * 2.0;
    intimate_m.scale.z = 0.08;
    intimate_m.color.r = 1.0f;
    intimate_m.color.g = 0.1f;
    intimate_m.color.b = 0.1f;
    intimate_m.color.a = 0.45f;
    array.markers.push_back(intimate_m);

    // 2. Predicted trajectory line strip
    if (!p.is_stationary) {
      visualization_msgs::msg::Marker path_m;
      path_m.header.frame_id = global_frame_;
      path_m.header.stamp = stamp;
      path_m.ns = "predicted_paths";
      path_m.id = id;
      path_m.type = visualization_msgs::msg::Marker::LINE_STRIP;
      path_m.action = visualization_msgs::msg::Marker::ADD;
      path_m.lifetime = rclcpp::Duration::from_seconds(0.3);
      path_m.pose.orientation.w = 1.0;
      path_m.scale.x = 0.05;
      path_m.color.r = 1.0f;
      path_m.color.g = 0.65f;
      path_m.color.b = 0.0f;
      path_m.color.a = 0.9f;

      constexpr int kSamples = 10;
      for (int s = 0; s <= kSamples; ++s) {
        const float dt = (pred_horizon * static_cast<float>(s)) / static_cast<float>(kSamples);
        geometry_msgs::msg::Point pt;
        pt.x = p.x + p.vx * dt;
        pt.y = p.y + p.vy * dt;
        pt.z = 0.12;
        path_m.points.push_back(pt);
      }
      array.markers.push_back(path_m);

      // Predicted intimate zone at end of horizon
      visualization_msgs::msg::Marker end_m = intimate_m;
      end_m.ns = "predicted_intimate_end";
      end_m.pose.position.x = p.x + p.vx * pred_horizon;
      end_m.pose.position.y = p.y + p.vy * pred_horizon;
      end_m.color.r = 1.0f;
      end_m.color.g = 0.65f;
      end_m.color.b = 0.0f;
      end_m.color.a = 0.25f;
      array.markers.push_back(end_m);
    }
  }

  marker_pub_->publish(array);
}

void SocialPeopleCritic::score(CriticData & data)
{
  if (!enabled_) {
    return;
  }

  const float robot_x = static_cast<float>(data.state.pose.pose.position.x);
  const float robot_y = static_cast<float>(data.state.pose.pose.position.y);

  auto people = getFreshPeopleInGlobalFrame(robot_x, robot_y);
  if (people.empty()) {
    if (debug_mode_) {
      publishDebugMarkers(people, 0.0f);
    }
    return;
  }

  SocialPeopleConfig eval_cfg = config_;
  FootprintGeometry footprint;
  if (eval_cfg.consider_footprint && costmap_ros_) {
    footprint = buildFootprintGeometry(costmap_ros_->getRobotFootprint());
  }
  if (!eval_cfg.consider_footprint && eval_cfg.robot_radius <= 0.0f && costmap_ros_) {
    eval_cfg.robot_radius =
      static_cast<float>(costmap_ros_->getLayeredCostmap()->getInscribedRadius());
  }

  data.costs += computeSocialCosts(
    data.trajectories.x,
    data.trajectories.y,
    data.trajectories.yaws,
    data.model_dt,
    people,
    footprint,
    eval_cfg);

  if (debug_mode_) {
    const float horizon_s = static_cast<float>(data.trajectories.x.shape(1)) * data.model_dt;
    publishDebugMarkers(people, horizon_s);
  }
}

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(
  mppi::critics::SocialPeopleCritic,
  mppi::critics::CriticFunction)

