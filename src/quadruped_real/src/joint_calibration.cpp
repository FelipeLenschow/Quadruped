#include "joint_calibration.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace quadruped_real {

// Unitree's Go2 joint limits (the URDF's): the range between the mechanical stops.
const double kGo2Limits[12][2] = {
    {-1.0472, 1.0472}, {-1.5708, 3.4907}, {-2.7227, -0.83776},  // FR
    {-1.0472, 1.0472}, {-1.5708, 3.4907}, {-2.7227, -0.83776},  // FL
    {-1.0472, 1.0472}, {-0.5236, 4.5379}, {-2.7227, -0.83776},  // RR
    {-1.0472, 1.0472}, {-0.5236, 4.5379}, {-2.7227, -0.83776},  // RL
};
const char* const kGo2JointNames[12] = {"FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
                                        "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf"};

std::string joint_calibration_path(const Paths& paths) {
  return paths.repo + "/src/quadruped_bringup/config/joint_calibration.yaml";
}

JointCalibration load_joint_calibration(const Paths& paths) {
  JointCalibration cal;
  cal.path = joint_calibration_path(paths);
  if (::access(cal.path.c_str(), F_OK) != 0) return cal;
  YAML::Node root;
  try {
    root = YAML::LoadFile(cal.path);
  } catch (const std::exception& e) {
    throw std::runtime_error("cannot read " + cal.path + ": " + e.what());
  }
  const YAML::Node offsets = root["offsets"];
  if (!offsets || !offsets.IsMap()) throw std::runtime_error(cal.path + " has no 'offsets:' map");
  for (int i = 0; i < 12; ++i) {
    const YAML::Node v = offsets[kGo2JointNames[i]];
    if (!v) throw std::runtime_error(cal.path + " has no offset for " + kGo2JointNames[i]);
    const double off = v.as<double>();
    if (!std::isfinite(off) || std::abs(off) > kMaxJointOffset) {
      std::ostringstream msg;
      msg << cal.path << ": " << kGo2JointNames[i] << " offset " << off << " rad is above the limit of "
          << kMaxJointOffset << " rad. Calibrate again (launcher [T] -> 3), or remove the file.";
      throw std::runtime_error(msg.str());
    }
    cal.offset[i] = off;
  }
  if (root["date"]) cal.date = root["date"].as<std::string>();
  cal.loaded = true;
  return cal;
}

std::string save_joint_calibration(const std::string& path, const std::array<double, 12>& offset,
                                   const std::array<std::array<double, 2>, 12>& stops,
                                   const std::array<std::string, 12>& source) {
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%d %H:%M:%S", std::localtime(&now));

  std::ostringstream out;
  out << std::fixed << std::setprecision(4);
  out << "# Go2 joint zero corrections, written by calibrate_joints (launcher [T] -> 3).\n"
      << "# real_driver and test_joints apply them: q_true = q_motor - offset (rad).\n"
      << "# This file belongs to one robot. It is not in git.\n"
      << "date: \"" << date << "\"\n"
      << "offsets:\n";
  for (int i = 0; i < 12; ++i)
    out << "  " << kGo2JointNames[i] << ": " << std::setw(8) << offset[i] << "   # " << std::setprecision(2)
        << std::setw(6) << offset[i] * 180.0 / M_PI << " deg, " << source[i] << "\n"
        << std::setprecision(4);
  out << "# Stops measured by the motors (before the offset), and the nominal ones.\n"
      << "stops:\n";
  for (int i = 0; i < 12; ++i)
    out << "  " << kGo2JointNames[i] << ": [" << std::setw(8) << stops[i][0] << ", " << std::setw(8) << stops[i][1]
        << "]   # nominal [" << kGo2Limits[i][0] << ", " << kGo2Limits[i][1] << "]\n";

  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    if (!f) return "cannot write " + tmp;
    f << out.str();
    if (!f.good()) return "cannot write " + tmp;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) return "cannot replace " + path;
  return "";
}

}  // namespace quadruped_real
