# social_mppi_critics

Custom `pluginlib` critic plugins for ROS 2 Nav2 `nav2_mppi_controller` designed for socially aware navigation using dynamic pedestrian tracks from `/people` (`people_msgs/msg/People`).

## `mppi::critics::SocialPeopleCritic`

Vectorized (`xtensor` + `xsimd`) spatio-temporal critic that scores MPPI candidate trajectories against predicted future pedestrian positions $p_i(t) = p_{i,0} + v_i \cdot \min(t, T_{\max})$:

- **Configurable Robot Geometry (`consider_footprint`)**:
  - When `true`, uses the exact local robot footprint polygon from `costmap_ros_->getRobotFootprint()` (with an O(1) vectorized fast-path for axis-aligned rectangular footprints such as `slinky_pro`, and a vectorized polygon edge/interior distance fallback for arbitrary polygons).
  - When `false`, uses a circular approximation with `robot_radius` (or the costmap inscribed radius if `robot_radius <= 0.0`).
- **Asymmetric Proxemic Personal Zone**:
  - Evaluates a Dual-Gaussian field in each pedestrian's heading frame, elongating the frontal variance proportionally to pedestrian speed ($1 + k_v |v|$) so the robot avoids cutting across a walking person's path.
- **Severe Intimate Zone Penalty (`intimate_cost`)**:
  - Applies a strong, monotonically increasing penalty when robot-surface-to-person distance falls below `intimate_radius`.
- **Optional RViz Debug Markers (`debug_mode`)**:
  - Publishes predicted pedestrian trajectories and intimate/personal zone markers on `~/social_people_markers`.

## Parameters

| Parameter | Type | Default | Dynamic | Description |
|-----------|------|---------|---------|-------------|
| `enabled` | bool | `true` | Yes | Enables/disables the critic. |
| `cost_weight` | double | `15.0` | Yes | Global weight applied to the normalized social cost. |
| `cost_power` | int | `1` | Yes | Exponent applied to the weighted cost. |
| `people_topic` | string | `"/people"` | No | Input `people_msgs/msg/People` topic (subscribed with `SensorDataQoS`). |
| `people_timeout_s` | double | `1.5` | Yes | Max age (s) of `/people` detections before ignoring stale data. |
| `max_person_dist` | double | `6.0` | Yes | Ignore pedestrians farther than this distance (m) from the robot. |
| `max_prediction_horizon_s` | double | `2.5` | Yes | Cap (s) on linear velocity extrapolation $p(t) = p_0 + v \cdot \min(t, T_{\max})$. |
| `trajectory_point_step` | int | `2` | Yes | Temporal stride across MPPI rollout steps to save CPU. |
| `consider_footprint` | bool | `true` | Yes | Use exact local robot footprint (`true`) or circular `robot_radius` (`false`). |
| `robot_radius` | double | `0.25` | Yes | Fallback robot radius (m) when `consider_footprint` is `false` (`<= 0` uses costmap inscribed radius). |
| `intimate_radius` | double | `0.45` | Yes | Intimate zone radius (m) from robot surface to pedestrian center. |
| `intimate_cost` | double | `200.0` | Yes | Severe penalty applied inside `intimate_radius`. |
| `personal_sigma_side` | double | `0.45` | Yes | Lateral/rear standard deviation $\sigma_s$ (m) of the personal Dual-Gaussian zone. |
| `front_elongation_ratio` | double | `2.0` | Yes | Frontal-to-lateral standard deviation ratio when pedestrian is moving. |
| `velocity_elongation_gain` | double | `0.50` | Yes | Extra frontal elongation gain $k_v$ (s/m) scaled by pedestrian speed $|v|$. |
| `stationary_vel_threshold` | double | `0.12` | Yes | Speed threshold (m/s) below which a pedestrian is treated as stationary (isotropic personal zone). |
| `debug_mode` | bool | `false` | No | Publishes `visualization_msgs/msg/MarkerArray` on `~/social_people_markers`. |
| `enable_social_momentum` | bool | `true` | Yes | Enables/disables the Social Momentum legibility cost term (zero CPU cost when `false`). |
| `sm_cost_weight` | double | `6.0` | Yes | Global weight applied to the Social Momentum cost term. |
| `sm_interaction_radius` | double | `3.5` | Yes | Max distance (m) to consider a pedestrian reactive in Social Momentum. |
| `sm_fov_angle` | double | `1.5708` | Yes | Frontal FOV half-angle (rad) relative to robot heading (`pi/2` = -90° to +90°). |
| `sm_horizon_s` | double | `1.2` | Yes | Legibility time window (s) evaluated from `t=0`. |
| `sm_deadband` | double | `0.05` | Yes | Threshold on `|Lz0|` below which tie-break uses `sm_dominant_side`. |
| `sm_dominant_side` | string | `"right"` | Yes | Tie-break passing side (`"right"` = CCW `+1.0`, `"left"` = CW `-1.0`). |
| `sm_legibility_gain` | double | `1.0` | Yes | Saturated legibility gain when maintaining the passing side. |
| `sm_momentum_scale` | double | `0.5` | Yes | Scale `L_scale` inside `tanh(aligned_L / L_scale)`. |
| `sm_inversion_penalty` | double | `2.5` | Yes | Extra penalty applied when a trajectory inverts the angular momentum sign (`aligned_L <= 0`). |
| `sm_debug_markers` | bool | `false` | Yes | Dynamically toggles publishing curved passing-side arcs on `sm_debug_topic` (rate-limited to 10 Hz). |
| `sm_debug_topic` | string | `"~/social_momentum_markers"` | No | Output topic for Social Momentum visual debug `MarkerArray`. |

