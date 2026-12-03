# Project Overview: High-Performance Quadruped Locomotion

This document serves as the ground truth for agents and developers working on the Unitree Go2 Locomotion project.

## Core Philosophy: Unified Driver Architecture
The system utilizes a **decentralized, high-speed control architecture** designed to eliminate ROS 2 communication latency (typically 5-10ms) from the critical control loop.

- **Internal Inference**: Each Driver (Sim or Real) locally instantiates a `PolicyRunner` and `CommandProcessor`.
- **Latency Target**: < 1ms internal jitter.
- **Symmetric Code Path**: The logic used in MuJoCo, Gazebo, and the real robot is bit-perfect. If it works in the simulator, it works on the real robot.

## Project Structure
- `launcher.py`: High-level entry point. Handles environment variables and process orchestration.
- `src/`: the ROS 2 packages (colcon workspace, `colcon build --symlink-install --base-paths src`):
  - `quadruped_common`: Python helpers shared by every node, no nodes: `paths.py`, `config_loader.py`, `realtime.py` (keeps everything off the policy's core), `robot_defaults.py` (default stance), `kinematics.py` (leg kinematics and base rotation helpers, as `quadruped_control/src/kinematics.cpp`). The control decision is `quadruped_control`'s (C++).
  - `quadruped_drivers`: Python nodes: MuJoCo (`mujoco_driver`, `eval_mujoco`) and Gazebo (`gazebo_driver`, `gazebo_sensors`: lidar and camera to ROS), and `camera_bridge` (every camera in `config.yaml`'s `cameras:`, real or Gazebo, to `/camera/<name>/...`).
  - `quadruped_control`: the control core in C++ (estimator, policies, safety, poses), shared by every driver; `driver_node.py` is the simulators' ROS side, `export.py` turns checkpoints into the `.qpol` files it loads.
  - `quadruped_real`: C++ nodes for the real Go2 on the Unitree SDK2: `real_driver` (the control loop alone on its core), `real_sensors` (L1 lidar and IMU to ROS), `go2_camera` (the Go2 camera, for `camera_bridge`), `test_joints`, `calibrate_joints` (joint zeros at the stops, moved by hand; launcher [T] -> 3), and `mock_go2` (a MuJoCo Go2 to run `real_driver` on a PC).
  - `quadruped_operator`: console, supervisor, teleops, twins, reward estimator, MCAP tool.
  - `quadruped_description`: MuJoCo menagerie, Gazebo worlds (`scene`: flat, `nav`: walls, obstacles, 4 cones), Go2/Go1/A1 models (the Go2 carries an L1-style lidar and a front camera), kinematics yaml, bundled policies.
  - `quadruped_bringup`: `launch/*.launch.py` and `config/` (`config.yaml`, `joy_f710.config.yaml`).
- `IsaacSim/isaac_driver.py`: stays outside the packages (Isaac Sim's Python 3.12); imports `quadruped_common` from `src/`. Broken for now: it needs `quadruped_control` built for Python 3.12, which nothing builds yet.

## Key Architectural Patterns

### 1. State Standardization
All sensor inputs MUST pass through the `TelemetryManager.standardize()` method. This ensures that the policy always sees:
- **Joint Order**: Type-Grouped (FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, ...).
- **Coordinate Frames**: Body-frame for IMU, world-frame or body-frame for linear velocity depending on training.

### 2. Command Processing (Safety)
All actions output by the policy MUST pass through the `CommandProcessor`.
- **Saturation**: Clamped to 90% (by default) of physical joint limits.
- **Scaling**: Actions are scaled by `action_scale` (typically 0.25) before being added to prime joint positions.

### 3. "Hybrid ROS" Monitoring
While the control loop is internal (non-ROS), the system publishes telemetry to ROS 2 topics for monitoring:
- `/sensors/joint_states`
- `/sensors/imu`
- `/odom`
The pipeline subscribes to `/cmd_vel` (with a timeout) for steering.

### 4. Robot interface (for teleop, Nav2, the LLM)
The driver launches (`real`, `mujoco`, `gazebo`, `isaac_sim`) also start `twist_mux` and `skill_server` (`mux:=false` / `skills:=false` to skip).
- **Velocity**: publish a `Twist` on your source's input, never on `/cmd_vel` directly: `/cmd_vel/joy` > `/cmd_vel/keyboard` > `/cmd_vel/phone` (Android app) > `/cmd_vel/skill` > `/cmd_vel/nav` > `/cmd_vel/llm` (priorities and timeouts in `config/twist_mux.yaml`). The winner is forwarded to `/cmd_vel`. The pipeline treats a `/cmd_vel` older than `cmd_vel.timeout` (0.5 s) as zero.
- **State**: `/robot_state` (`std_msgs/String`, JSON, 10 Hz): mode, posture (`fallen`, `lying`, `sit`, `standing`, `walking`, ...), pose, e-stop and safety flags, tilt, velocity, command, the WTW gait, and the policies (`policy`, `policies`, `policy_loading`, `protections`, `numb`, `safety_policy_active`, `trip_reason`).
- **Policies**: `/pipeline/policy` (`String`) picks which policy runs in policy mode: "main" (the launcher's checkpoint) or a name from `config/policies.json` (Final7, WTW, ClockRough, Reco2, Lie2). Each entry sets the checks that trip the safety switch while it runs (`protections`: heartbeat, tilt, pitch, rom) and whether it gets the velocity command. Only the active policy and the safety one are loaded; the others load in the background when picked and are freed when left.
- **Safety switch**: when a check trips, policies.json's `safety_policy` (`Lie2`, the Recovery module's Go2-LieDown) takes over with no checks until the robot lies still, then the robot goes numb. `/safety/numb` (`Bool`): true = torque off with the e-stop damping, from any mode; false (or `/safety/reset`) releases it into pose mode, holding where the robot is. Unlike the e-stop, numb is released from the app or console.
- **Computer load**: `/system_stats` (`std_msgs/String`, JSON, 1 Hz) from `system_monitor`, started by `real.launch.py` (`monitor:=false` to skip): CPU total and per core, RAM, Jetson GPU load, thermal zones, load average.
- **Skills**: the `/skill` service (`quadruped_interfaces/srv/Skill`) blocks until done: `stop`, `stand`, `sit`, `lie`, `walk` (stand, then policy mode), `pee_left`, `pee_right` (`pee` = left), `sniff`, `wiggle` (tricks: switch to the trick's policy, hold its switch on `/pipeline/trick`, switch back), `localize` (AMCL global localization while turning in place), `gait_walk|trot|pace|bound|pronk`. Example: `ros2 service call /skill quadruped_interfaces/srv/Skill "{name: walk}"`.
- `/gait_command/override` lends the WTW gait to a skill; the last `/gait_command` returns 0.5 s after it stops.
- **Sensors (Gazebo `world:=nav`)**: `/lidar/points` (frame `radar`, 10 Hz), `/camera/image_raw`, `/camera/camera_info` (frame `front_camera_optical`, 15 Hz), static TF from `base`, all stamped with sim time. The lidar sits under the chin as on the real Go2, so it sees the front and the ground but almost nothing behind.
- **Odometry**: telemetry publishes `/odom` and the `odom -> base` / `odom -> base_footprint` TF: leg odometry (estimator velocity + IMU) when the state estimator is on and always on the real robot, the simulator's pose otherwise (`odometry` in `config.yaml`). The Gazebo driver publishes `/clock`.
- **Navigation**: launcher [N], or `ros2 launch quadruped_bringup nav.launch.py` (after Gazebo with `world:=nav`): `lidar_filter` drops the robot's own body (a box in `base`, `lidar_filter` in `config.yaml`; a person beside the robot stays in) -> `pointcloud_to_laserscan` (`/scan`, 0.1-0.6 m above ground) -> `slam_toolbox` (map) and Nav2 with MPPI (DiffDrive: forward and turn), whose output goes through `nav_cmd_floor` (a minimum speed, `nav_cmd` in `config.yaml`) to `/cmd_vel/nav`. Configs: `config/nav2.yaml`, `config/slam.yaml`. `sim:=false` on the real robot.
- **Maps**: `map:=<name>` loads `maps/<name>.yaml` and localizes with AMCL instead of running SLAM. Save a SLAM map with `ros2 run nav2_map_server map_saver_cli -f maps/<name> --ros-args -p use_sim_time:=true`; `maps/nav` is generated from the Gazebo world (`quadruped_description/scripts/sdf_to_map.py`). `initial_pose:=x,y,yaw` (default `0,0,0`), or `unknown`: then `auto_localize` runs the `localize` skill once you put the robot in policy mode (`auto_localize:=false` to skip).
- **No-go zones**: `maps/<name>_keepout.pgm/.yaml` next to the map turns on Nav2's keepout filter. Make one with `quadruped_description/scripts/make_keepout_mask.py maps/<name> --zone x0,y0,x1,y1`, or paint the .pgm black. `maps/nav_keepout` is an example (x 0.5-2.0, y 1.5-3.5).
- **Random spawn**: Gazebo `spawn:=random` (launcher: nav world, spawn 2) puts the robot on a random free spot. Odometry always starts at 0,0,0, so the localizer has to find it.

## Important Constants (Unitree Go2)
- **Control Frequency**: 50Hz (Policy), 200-500Hz (Actuator Loops).
- **Communication**: CycloneDDS (SDK2).
- **Hardware Link**: 192.168.123.161 (Robot default).

## For Future AI Agents
When adding a new feature:
1. **Don't add ROS Subscribers for joint commands**. Control must stay internal to the Driver.
2. **Always update `config.yaml`** instead of hardcoding limits.
3. **Use the `StandardState`** object for any new observation logic to maintain backend-agnosticism.
