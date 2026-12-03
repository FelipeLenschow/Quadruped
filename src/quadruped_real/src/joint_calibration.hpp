#pragma once

// Joint zero corrections for the Go2, measured by calibrate_joints at the mechanical stops.
// The motors keep their own zero (the Unitree app's calibration); this file corrects it in software:
//   q_true = q_motor - offset     (LowState in)
//   q_motor = q_true + offset     (LowCmd out)
#include <array>
#include <string>

#include "paths.hpp"

namespace quadruped_real {

// Go2 joint range (rad) at the mechanical stops, SDK order: FR, FL, RR, RL; hip, thigh, calf each.
extern const double kGo2Limits[12][2];
extern const char* const kGo2JointNames[12];

// An offset above this is not a zero error: the file is bad, or a motor slipped and needs repair.
constexpr double kMaxJointOffset = 0.5;  // rad

struct JointCalibration {
  std::array<double, 12> offset{};  // SDK order, rad
  bool loaded = false;              // false: no file, all offsets 0
  std::string path, date;
};

// <repo>/src/quadruped_bringup/config/joint_calibration.yaml: in the repo (not the install), so that
// calibrate_joints writes it where every later run reads it. It belongs to one robot and is not in git.
std::string joint_calibration_path(const Paths& paths);

// No file: loaded = false and all offsets 0. A file that cannot be read, has a joint missing or an offset
// above kMaxJointOffset: throws, so that the driver does not start on a wrong calibration.
JointCalibration load_joint_calibration(const Paths& paths);

// Writes the offsets and, for reference, the stops they came from (SDK order, rad). Empty string on success.
std::string save_joint_calibration(const std::string& path, const std::array<double, 12>& offset,
                                   const std::array<std::array<double, 2>, 12>& stops,
                                   const std::array<std::string, 12>& source);

}  // namespace quadruped_real
