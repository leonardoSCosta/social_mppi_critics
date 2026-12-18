#include "social_mppi_critics/social_people_critic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#include <xtensor/xbuilder.hpp>
#include <xtensor/xmath.hpp>
#include <xtensor/xnoalias.hpp>
#include <xtensor/xview.hpp>

#include "pluginlib/class_list_macros.hpp"
#include "rcl_interfaces/msg/floating_point_range.hpp"
#include "rcl_interfaces/msg/integer_range.hpp"
#include "rcl_interfaces/msg/parameter_descriptor.hpp"
#include "tf2/utils.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace mppi::critics
{

using xt::evaluation_strategy::immediate;

namespace
{

double normalizeAngle(double angle)
{
  return std::remainder(angle, 2.0 * M_PI);
}

rcl_interfaces::msg::ParameterDescriptor makeDoubleDesc(
  const std::string & desc_text, double min_v, double max_v, bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc_text;
  d.read_only = read_only;
  rcl_interfaces::msg::FloatingPointRange r;
  r.from_value = min_v;
  r.to_value = max_v;
  r.step = 0.0;
  d.floating_point_range.push_back(r);
  return d;
}

rcl_interfaces::msg::ParameterDescriptor makeIntDesc(
  const std::string & desc_text, int min_v, int max_v, bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc_text;
  d.read_only = read_only;
  rcl_interfaces::msg::IntegerRange r;
  r.from_value = min_v;
  r.to_value = max_v;
  r.step = 1;
  d.integer_range.push_back(r);
  return d;
}

rcl_interfaces::msg::ParameterDescriptor makeSimpleDesc(
  const std::string & desc_text, bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc_text;
  d.read_only = read_only;
  return d;
}

}  // namespace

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

  // Pre-declare parameter with rich ParameterDescriptor (visible in `ros2 param describe`),
  // then bind through ParametersHandler so YAML overrides & dynamic updates work seamlessly.
  auto declareAndGet = [&](
    auto & setting,
    const std::string & param_name,
    auto default_value,
    const rcl_interfaces::msg::ParameterDescriptor & desc,
    ParameterType param_type = ParameterType::Dynamic)
  {
    const std::string full_name = name_.empty() ? param_name : (name_ + "." + param_name);
    if (!node->has_parameter(full_name)) {
      node->declare_parameter(full_name, rclcpp::ParameterValue(default_value), desc);
    }
    getParam(setting, param_name, default_value, param_type);
  };

  // Static parameters (affect ROS interfaces created at initialization)
  declareAndGet(
    people_topic_, "people_topic", std::string("/people"),
    makeSimpleDesc("Topico people_msgs/People de entrada publicado pelo pacote social_perception.", true),
    ParameterType::Static);
  declareAndGet(
    debug_mode_, "debug_mode", false,
    makeSimpleDesc("Publica MarkerArray em social_people_markers com predicoes e zonas intimas dos pedestres.", true),
    ParameterType::Static);
  declareAndGet(
    sm_debug_topic_, "sm_debug_topic", std::string("~/social_momentum_markers"),
    makeSimpleDesc("Topico de saida do visualization_msgs/MarkerArray com arcos curvados do Social Momentum.", true),
    ParameterType::Static);

  // Dynamic proxemic & intimate zone parameters
  declareAndGet(
    config_.cost_power, "cost_power", 1,
    makeIntDesc("Expoente aplicado ao custo social normalizado.", 1, 4));
  declareAndGet(
    config_.cost_weight, "cost_weight", 15.0,
    makeDoubleDesc("Peso global aplicado ao termo de custo proxemico e zona intima.", 0.0, 500.0));
  declareAndGet(
    people_timeout_s_, "people_timeout_s", 1.5,
    makeDoubleDesc("Tempo maximo (s) sem receber mensagens em /people antes de descartar deteccoes antigas.", 0.1, 10.0));
  declareAndGet(
    config_.max_person_dist, "max_person_dist", 6.0,
    makeDoubleDesc("Distancia maxima (m) do robo para considerar pedestres no calculo de custo.", 0.5, 30.0));
  declareAndGet(
    config_.max_prediction_horizon_s, "max_prediction_horizon_s", 2.5,
    makeDoubleDesc("Horizonte maximo (s) de extrapolacao linear da velocidade dos pedestres.", 0.1, 10.0));
  declareAndGet(
    config_.trajectory_point_step, "trajectory_point_step", 2,
    makeIntDesc("Passo de subamostragem temporal das trajetorias do MPPI para poupar CPU.", 1, 10));
  declareAndGet(
    config_.consider_footprint, "consider_footprint", true,
    makeSimpleDesc("Usa o footprint poligonal local do robo (true) ou aproximacao circular robot_radius (false)."));
  declareAndGet(
    config_.robot_radius, "robot_radius", 0.25,
    makeDoubleDesc("Raio circular do robo (m) usado quando consider_footprint=false (<=0 usa raio inscrito do costmap).", 0.0, 2.0));
  declareAndGet(
    config_.intimate_radius, "intimate_radius", 0.45,
    makeDoubleDesc("Raio (m) da zona intima da superficie do robo ate o centroide do pedestre.", 0.0, 2.0));
  declareAndGet(
    config_.intimate_cost, "intimate_cost", 200.0,
    makeDoubleDesc("Penalidade severa aplicada quando a trajetoria invade intimate_radius.", 0.0, 10000.0));
  declareAndGet(
    config_.personal_sigma_side, "personal_sigma_side", 0.45,
    makeDoubleDesc("Desvio padrao lateral/traseiro (m) da zona pessoal Dual-Gaussian.", 0.05, 3.0));
  declareAndGet(
    config_.front_elongation_ratio, "front_elongation_ratio", 2.0,
    makeDoubleDesc("Razao de alongamento frontal em relacao ao desvio lateral quando o pedestre caminha.", 1.0, 6.0));
  declareAndGet(
    config_.velocity_elongation_gain, "velocity_elongation_gain", 0.50,
    makeDoubleDesc("Ganho cinematico k_v (s/m) que alonga a zona frontal proporcionalmente a |v| do pedestre.", 0.0, 3.0));
  declareAndGet(
    config_.stationary_vel_threshold, "stationary_vel_threshold", 0.12,
    makeDoubleDesc("Velocidade (m/s) abaixo da qual o pedestre e considerado parado (zona pessoal isotropica).", 0.01, 1.0));

  // Dynamic Social Momentum parameters
  declareAndGet(
    sm_config_.enable, "enable_social_momentum", true,
    makeSimpleDesc("Liga/desliga o calculo do termo Social Momentum (permite testes A/B em tempo real)."));
  declareAndGet(
    sm_config_.cost_weight, "sm_cost_weight", 6.0,
    makeDoubleDesc("Peso global aplicado ao termo de custo do Social Momentum somado em data.costs.", 0.0, 200.0));
  declareAndGet(
    sm_config_.interaction_radius, "sm_interaction_radius", 3.5,
    makeDoubleDesc("Distancia maxima (m) entre robo e pedestre para considerar o pedestre reativo no Social Momentum.", 0.5, 15.0));
  declareAndGet(
    sm_config_.fov_angle, "sm_fov_angle", 1.5708,
    makeDoubleDesc("Semi-angulo (rad) do campo de visao frontal do robo para agentes reativos (pi/2 = -90 a +90 deg).", 0.1, 3.1416));
  declareAndGet(
    sm_config_.horizon_s, "sm_horizon_s", 1.2,
    makeDoubleDesc("Janela temporal (s) avaliada a partir de t=0 para legibilidade do Social Momentum.", 0.1, 5.0));
  declareAndGet(
    sm_config_.deadband, "sm_deadband", 0.05,
    makeDoubleDesc("Limiar para |Lz0| abaixo do qual a aproximacao e considerada frontal/ambigua e usa sm_dominant_side.", 0.0, 1.0));
  declareAndGet(
    sm_config_.dominant_side, "sm_dominant_side", std::string("right"),
    makeSimpleDesc("Lado de passagem de desempate quando |Lz0| < sm_deadband ('right' = anti-horario +1, 'left' = horario -1)."));
  declareAndGet(
    sm_config_.legibility_gain, "sm_legibility_gain", 1.0,
    makeDoubleDesc("Ganho da recompensa saturada de legibilidade quando o lado de passagem e mantido.", 0.0, 20.0));
  declareAndGet(
    sm_config_.momentum_scale, "sm_momentum_scale", 0.5,
    makeDoubleDesc("Fator de escala L_scale dentro de tanh(aligned_L / L_scale) no termo Social Momentum.", 0.05, 5.0));
  declareAndGet(
    sm_config_.inversion_penalty, "sm_inversion_penalty", 2.5,
    makeDoubleDesc("Penalidade aplicada quando a trajetoria inverte o sinal do momento angular (aligned_L <= 0).", 0.0, 50.0));
  declareAndGet(
    sm_debug_markers_, "sm_debug_markers", false,
    makeSimpleDesc("Habilita/desabilita a publicacao dinamica de arcos curvados de debug do Social Momentum no RViz."));

  // Subscribe to /people using BestEffort QoS (compatible with Reliable & SensorData publishers)
  people_sub_ = node->create_subscription<people_msgs::msg::People>(
    people_topic_, rclcpp::SensorDataQoS(),
    std::bind(&SocialPeopleCritic::peopleCallback, this, std::placeholders::_1));

  if (debug_mode_) {
    marker_pub_ = node->create_publisher<visualization_msgs::msg::MarkerArray>(
      "social_people_markers", rclcpp::SystemDefaultsQoS());
  }

  // Always create sm_debug_pub_ so sm_debug_markers can be toggled dynamically at runtime
  // with zero CPU cost when disabled or when there are no subscribers.
  sm_debug_pub_ = node->create_publisher<visualization_msgs::msg::MarkerArray>(
    sm_debug_topic_, rclcpp::SystemDefaultsQoS());

  RCLCPP_INFO(
    logger_,
    "SocialPeopleCritic initialized (topic: %s, weight: %.2f, consider_footprint: %s, "
    "social_momentum: %s, sm_weight: %.2f, sm_debug: %s)",
    people_topic_.c_str(),
    config_.cost_weight,
    config_.consider_footprint ? "true" : "false",
    sm_config_.enable ? "true" : "false",
    sm_config_.cost_weight,
    sm_debug_markers_ ? "true" : "false");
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
    bool is_detected = true;
    const size_t ntags = std::min(person.tagnames.size(), person.tags.size());
    for (size_t k = 0; k < ntags; ++k) {
      if (person.tagnames[k] == "detected") {
        is_detected = !(person.tags[k] == "false" || person.tags[k] == "0");
        break;
      }
    }
    if (!is_detected) {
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
      auto dx = traj_x - px_t;
      auto dy = traj_y - py_t;
      xt::noalias(lx) = xt::sqrt(dx * dx + dy * dy);
      xt::noalias(ly) = xt::maximum(0.0f, lx - robot_r);
      xt::noalias(d_surf_sq) = ly * ly;
      auto scale = xt::where(lx > 1e-4f, ly / lx, 0.0f);
      xt::noalias(rel_x_world) = dx * scale;
      xt::noalias(rel_y_world) = dy * scale;
    }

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
      xt::noalias(step_cost) = xt::where(exponent > -4.0f, xt::exp(xt::maximum(exponent, -4.0f)), 0.0f);
    } else {
      auto exponent = -d_surf_sq * inv_2_s2_side;
      xt::noalias(step_cost) = xt::where(exponent > -4.0f, xt::exp(xt::maximum(exponent, -4.0f)), 0.0f);
    }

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

std::vector<ReactiveAgentInteraction> SocialPeopleCritic::computeReactiveInteractions(
  float robot_x,
  float robot_y,
  float robot_yaw,
  float robot_vx,
  float robot_vy,
  const std::vector<PersonTrack> & people,
  const SocialMomentumConfig & sm_cfg)
{
  std::vector<ReactiveAgentInteraction> interactions;
  if (!sm_cfg.enable || people.empty()) {
    return interactions;
  }

  interactions.reserve(people.size());
  const float default_sign = (sm_cfg.dominant_side == "left") ? -1.0f : 1.0f;

  for (const auto & person : people) {
    const float dx0 = robot_x - person.x;
    const float dy0 = robot_y - person.y;
    const float dist0 = std::hypot(dx0, dy0);

    if (dist0 < 1e-3f || dist0 > sm_cfg.interaction_radius) {
      continue;
    }

    const double angle_to_person = std::atan2(
      static_cast<double>(person.y - robot_y),
      static_cast<double>(person.x - robot_x));
    const double rel_angle = normalizeAngle(angle_to_person - static_cast<double>(robot_yaw));
    if (std::abs(rel_angle) > static_cast<double>(sm_cfg.fov_angle)) {
      continue;
    }

    // Z-component of pairwise angular momentum about midpoint p_C = (q_r + q_h) / 2
    const float lz0 = 0.5f * (dx0 * (robot_vy - person.vy) - dy0 * (robot_vx - person.vx));
    const bool is_tie = (std::abs(lz0) < sm_cfg.deadband);
    const float desired_sign = is_tie ? default_sign : (lz0 > 0.0f ? 1.0f : -1.0f);
    const float w_i = 1.0f / std::max(dist0, 0.5f);

    ReactiveAgentInteraction inter;
    inter.person = person;
    inter.dist0 = dist0;
    inter.lz0 = lz0;
    inter.desired_sign = desired_sign;
    inter.weight = w_i;
    inter.used_default_tiebreak = is_tie;
    interactions.push_back(inter);
  }

  return interactions;
}

xt::xtensor<float, 1> SocialPeopleCritic::computeSocialMomentumCosts(
  const xt::xtensor<float, 2> & traj_x_full,
  const xt::xtensor<float, 2> & traj_y_full,
  const xt::xtensor<float, 2> & traj_yaws_full,
  const xt::xtensor<float, 2> & state_vx_full,
  const xt::xtensor<float, 2> & state_vy_full,
  bool is_holonomic,
  float model_dt,
  int trajectory_point_step,
  const std::vector<ReactiveAgentInteraction> & interactions,
  const SocialMomentumConfig & sm_cfg)
{
  const size_t batch_size = traj_x_full.shape(0);
  const size_t total_steps = traj_x_full.shape(1);
  xt::xtensor<float, 1> total_sm_cost = xt::zeros<float>({batch_size});

  if (!sm_cfg.enable || interactions.empty() || batch_size == 0 || total_steps == 0 ||
    model_dt <= 1e-6f || sm_cfg.cost_weight <= 0.0f)
  {
    return total_sm_cost;
  }

  const size_t step = static_cast<size_t>(std::max(1, trajectory_point_step));
  const size_t max_idx = std::min<size_t>(
    total_steps,
    std::max<size_t>(1, static_cast<size_t>(std::ceil(sm_cfg.horizon_s / model_dt))));

  auto traj_x = xt::view(traj_x_full, xt::all(), xt::range(0, max_idx, step));
  auto traj_y = xt::view(traj_y_full, xt::all(), xt::range(0, max_idx, step));
  auto traj_yaws = xt::view(traj_yaws_full, xt::all(), xt::range(0, max_idx, step));

  const size_t num_steps = traj_x.shape(1);
  if (num_steps == 0) {
    return total_sm_cost;
  }

  const std::array<size_t, 2> shape2d = {batch_size, num_steps};

  // Sampled trajectory velocities in global frame
  xt::xtensor<float, 2> r_vx = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> r_vy = xt::empty<float>(shape2d);

  const bool has_state_vx =
    (state_vx_full.shape(0) == batch_size && state_vx_full.shape(1) == total_steps);
  const bool has_state_vy =
    is_holonomic && (state_vy_full.shape(0) == batch_size && state_vy_full.shape(1) == total_steps);

  if (has_state_vx) {
    auto vx_slice = xt::view(state_vx_full, xt::all(), xt::range(0, max_idx, step));
    xt::xtensor<float, 2> cos_y = xt::cos(traj_yaws);
    xt::xtensor<float, 2> sin_y = xt::sin(traj_yaws);
    if (has_state_vy) {
      auto vy_slice = xt::view(state_vy_full, xt::all(), xt::range(0, max_idx, step));
      xt::noalias(r_vx) = vx_slice * cos_y - vy_slice * sin_y;
      xt::noalias(r_vy) = vx_slice * sin_y + vy_slice * cos_y;
    } else {
      xt::noalias(r_vx) = vx_slice * cos_y;
      xt::noalias(r_vy) = vx_slice * sin_y;
    }
  } else if (num_steps >= 2) {
    // Safe finite-difference fallback along time axis
    const float inv_dt_step = 1.0f / (model_dt * static_cast<float>(step));
    auto dx_fd = xt::view(traj_x, xt::all(), xt::range(1, num_steps)) -
      xt::view(traj_x, xt::all(), xt::range(0, num_steps - 1));
    auto dy_fd = xt::view(traj_y, xt::all(), xt::range(1, num_steps)) -
      xt::view(traj_y, xt::all(), xt::range(0, num_steps - 1));
    xt::view(r_vx, xt::all(), xt::range(0, num_steps - 1)) = dx_fd * inv_dt_step;
    xt::view(r_vy, xt::all(), xt::range(0, num_steps - 1)) = dy_fd * inv_dt_step;
    xt::view(r_vx, xt::all(), num_steps - 1) = xt::view(r_vx, xt::all(), num_steps - 2);
    xt::view(r_vy, xt::all(), num_steps - 1) = xt::view(r_vy, xt::all(), num_steps - 2);
  } else {
    r_vx.fill(0.0f);
    r_vy.fill(0.0f);
  }

  // Future time vector for the legibility window (index k=0 is t = 1 * model_dt)
  xt::xtensor<float, 2> t_sm = xt::zeros<float>({1UL, num_steps});
  for (size_t j = 0; j < num_steps; ++j) {
    t_sm(0, j) = static_cast<float>(j * step + 1) * model_dt;
  }

  // Pre-allocate reusable buffers outside the reactive-agent loop
  xt::xtensor<float, 2> px_t = xt::empty<float>({1UL, num_steps});
  xt::xtensor<float, 2> py_t = xt::empty<float>({1UL, num_steps});
  xt::xtensor<float, 2> aligned_L = xt::empty<float>(shape2d);
  xt::xtensor<float, 2> sm_step_cost = xt::empty<float>(shape2d);

  const float gain = std::max(0.0f, sm_cfg.legibility_gain);
  const float inv_scale = 1.0f / std::max(1e-3f, sm_cfg.momentum_scale);
  const float inv_pen = gain + std::max(0.0f, sm_cfg.inversion_penalty);

  float sum_w = 0.0f;
  for (const auto & inter : interactions) {
    const auto & p = inter.person;
    xt::noalias(px_t) = p.x + p.vx * t_sm;
    xt::noalias(py_t) = p.y + p.vy * t_sm;

    xt::noalias(aligned_L) = (0.5f * inter.desired_sign) *
      ((traj_x - px_t) * (r_vy - p.vy) - (traj_y - py_t) * (r_vx - p.vx));

    // Strictly non-negative cost:
    // aligned_L > 0 -> gain * (1 - tanh(aligned_L / L_scale)) in [0, gain)
    // aligned_L <= 0 -> gain + inversion_penalty
    xt::noalias(sm_step_cost) = xt::where(
      aligned_L > 0.0f,
      gain * (1.0f - xt::tanh(aligned_L * inv_scale)),
      inv_pen);

    total_sm_cost += inter.weight * xt::mean(sm_step_cost, {1}, immediate);
    sum_w += inter.weight;
  }

  if (sum_w > 1e-6f) {
    total_sm_cost /= sum_w;
  }

  return total_sm_cost * sm_cfg.cost_weight;
}

void SocialPeopleCritic::clearSocialMomentumMarkersIfActive()
{
  if (!sm_markers_active_ || !sm_debug_pub_ || !clock_) {
    return;
  }
  if (sm_debug_pub_->get_subscription_count() == 0) {
    sm_markers_active_ = false;
    return;
  }

  visualization_msgs::msg::MarkerArray array;
  visualization_msgs::msg::Marker clear_marker;
  clear_marker.header.frame_id = global_frame_;
  clear_marker.header.stamp = clock_->now();
  clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
  array.markers.push_back(clear_marker);
  sm_debug_pub_->publish(array);
  sm_markers_active_ = false;
}

void SocialPeopleCritic::publishSocialMomentumMarkers(
  float robot_x,
  float robot_y,
  const std::vector<ReactiveAgentInteraction> & interactions)
{
  if (!sm_debug_pub_ || !clock_) {
    return;
  }

  if (!sm_config_.enable || !sm_debug_markers_ || interactions.empty()) {
    clearSocialMomentumMarkersIfActive();
    return;
  }

  // Zero-cost guard when no RViz / subscriber is listening
  if (sm_debug_pub_->get_subscription_count() == 0) {
    return;
  }

  const auto now = clock_->now();
  // Rate-limit to at most 10 Hz
  if (has_published_sm_debug_ && (now - last_sm_debug_pub_time_).seconds() < 0.1) {
    return;
  }
  last_sm_debug_pub_time_ = now;
  has_published_sm_debug_ = true;

  visualization_msgs::msg::MarkerArray array;
  array.markers.reserve(1 + interactions.size() * 3);

  visualization_msgs::msg::Marker clear_marker;
  clear_marker.header.frame_id = global_frame_;
  clear_marker.header.stamp = now;
  clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
  array.markers.push_back(clear_marker);

  constexpr int kArcPoints = 16;
  const auto lifetime = rclcpp::Duration::from_seconds(0.3);

  for (size_t i = 0; i < interactions.size(); ++i) {
    const auto & inter = interactions[i];
    const int id = static_cast<int>(i);

    const float pc_x = 0.5f * (robot_x + inter.person.x);
    const float pc_y = 0.5f * (robot_y + inter.person.y);
    const float r_arc = std::clamp(inter.dist0 * 0.22f, 0.20f, 0.45f);
    const float theta_start = std::atan2(robot_y - pc_y, robot_x - pc_x);
    const float sweep = inter.desired_sign * (0.75f * static_cast<float>(M_PI));

    const bool is_right_pass = (inter.desired_sign > 0.0f);
    const float col_r = is_right_pass ? 0.10f : 1.00f;
    const float col_g = is_right_pass ? 0.85f : 0.55f;
    const float col_b = is_right_pass ? 0.35f : 0.10f;
    const float col_a = inter.used_default_tiebreak ? 0.55f : 0.90f;

    // 1. Curved arc body (LINE_STRIP)
    visualization_msgs::msg::Marker arc_m;
    arc_m.header.frame_id = global_frame_;
    arc_m.header.stamp = now;
    arc_m.ns = "sm_arc";
    arc_m.id = id;
    arc_m.type = visualization_msgs::msg::Marker::LINE_STRIP;
    arc_m.action = visualization_msgs::msg::Marker::ADD;
    arc_m.lifetime = lifetime;
    arc_m.pose.orientation.w = 1.0;
    arc_m.scale.x = 0.04;
    arc_m.color.r = col_r;
    arc_m.color.g = col_g;
    arc_m.color.b = col_b;
    arc_m.color.a = col_a;
    arc_m.points.reserve(kArcPoints);

    for (int k = 0; k < kArcPoints; ++k) {
      const float frac = static_cast<float>(k) / static_cast<float>(kArcPoints - 1);
      const float theta = theta_start + frac * sweep;
      geometry_msgs::msg::Point pt;
      pt.x = static_cast<double>(pc_x + r_arc * std::cos(theta));
      pt.y = static_cast<double>(pc_y + r_arc * std::sin(theta));
      pt.z = 0.25;
      arc_m.points.push_back(pt);
    }
    array.markers.push_back(arc_m);

    // 2. Tangent arrowhead at end of arc (ARROW)
    visualization_msgs::msg::Marker head_m;
    head_m.header.frame_id = global_frame_;
    head_m.header.stamp = now;
    head_m.ns = "sm_arrowhead";
    head_m.id = id;
    head_m.type = visualization_msgs::msg::Marker::ARROW;
    head_m.action = visualization_msgs::msg::Marker::ADD;
    head_m.lifetime = lifetime;
    head_m.pose.orientation.w = 1.0;
    head_m.scale.x = 0.04;
    head_m.scale.y = 0.11;
    head_m.scale.z = 0.12;
    head_m.color.r = col_r;
    head_m.color.g = col_g;
    head_m.color.b = col_b;
    head_m.color.a = col_a;
    head_m.points.push_back(arc_m.points[kArcPoints - 2]);
    head_m.points.push_back(arc_m.points[kArcPoints - 1]);
    array.markers.push_back(head_m);

    // 3. Label distinguishing observed momentum vs deadband tie-break
    visualization_msgs::msg::Marker text_m;
    text_m.header.frame_id = global_frame_;
    text_m.header.stamp = now;
    text_m.ns = "sm_label";
    text_m.id = id;
    text_m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    text_m.action = visualization_msgs::msg::Marker::ADD;
    text_m.lifetime = lifetime;
    text_m.pose.position.x = static_cast<double>(pc_x);
    text_m.pose.position.y = static_cast<double>(pc_y);
    text_m.pose.position.z = 0.45;
    text_m.pose.orientation.w = 1.0;
    text_m.scale.z = 0.16;
    text_m.color.r = col_r;
    text_m.color.g = col_g;
    text_m.color.b = col_b;
    text_m.color.a = 0.95f;
    if (is_right_pass) {
      text_m.text = inter.used_default_tiebreak ? "R (default)" : "R";
    } else {
      text_m.text = inter.used_default_tiebreak ? "L (default)" : "L";
    }
    array.markers.push_back(text_m);
  }

  sm_debug_pub_->publish(array);
  sm_markers_active_ = true;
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
    clearSocialMomentumMarkersIfActive();
    return;
  }

  const float robot_x = static_cast<float>(data.state.pose.pose.position.x);
  const float robot_y = static_cast<float>(data.state.pose.pose.position.y);

  auto people = getFreshPeopleInGlobalFrame(robot_x, robot_y);
  if (people.empty()) {
    if (debug_mode_) {
      publishDebugMarkers(people, 0.0f);
    }
    clearSocialMomentumMarkersIfActive();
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

  // 1. Proxemic + Intimate dynamic collision costs
  data.costs += computeSocialCosts(
    data.trajectories.x,
    data.trajectories.y,
    data.trajectories.yaws,
    data.model_dt,
    people,
    footprint,
    eval_cfg);

  // 2. Optional Social Momentum legibility cost (zero CPU cost when disabled)
  if (sm_config_.enable) {
    const float robot_yaw = static_cast<float>(tf2::getYaw(data.state.pose.pose.orientation));
    const float v_lin_x = static_cast<float>(data.state.speed.linear.x);
    const float v_lin_y = static_cast<float>(data.state.speed.linear.y);
    const float cos_y = std::cos(robot_yaw);
    const float sin_y = std::sin(robot_yaw);
    const float robot_vx = v_lin_x * cos_y - v_lin_y * sin_y;
    const float robot_vy = v_lin_x * sin_y + v_lin_y * cos_y;

    auto interactions = computeReactiveInteractions(
      robot_x, robot_y, robot_yaw, robot_vx, robot_vy, people, sm_config_);

    if (!interactions.empty()) {
      const bool is_holonomic = data.motion_model ? data.motion_model->isHolonomic() : false;
      data.costs += computeSocialMomentumCosts(
        data.trajectories.x,
        data.trajectories.y,
        data.trajectories.yaws,
        data.state.vx,
        data.state.vy,
        is_holonomic,
        data.model_dt,
        eval_cfg.trajectory_point_step,
        interactions,
        sm_config_);
    }

    publishSocialMomentumMarkers(robot_x, robot_y, interactions);
  } else {
    clearSocialMomentumMarkersIfActive();
  }

  if (debug_mode_) {
    const float horizon_s = static_cast<float>(data.trajectories.x.shape(1)) * data.model_dt;
    publishDebugMarkers(people, horizon_s);
  }
}

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(
  mppi::critics::SocialPeopleCritic,
  mppi::critics::CriticFunction)
