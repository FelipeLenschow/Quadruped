// Joint zero calibration at the mechanical stops, by hand. The robot lies down and its motors go limp; the
// operator moves each joint, one at a time and in any order, to its two stops. This tool only listens: it keeps
// the lowest and highest angle of every joint, and on ENTER it compares them with the Go2's nominal range.
//
// When the measured span agrees with the nominal span, the offset is the mean of the two stops' offsets. When it
// does not, one stop was not reached or is worn, and the operator selects the stop to use (the default is the stop
// with the smaller offset). The offsets go to joint_calibration.yaml, which real_driver and test_joints apply.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <rclcpp/utilities.hpp>

#include "config_loader.hpp"
#include "joint_calibration.hpp"
#include "robot_io.hpp"

using namespace quadruped_real;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kMedian = 9;             // LowState samples (500 Hz) in the median that takes out encoder spikes
constexpr double kMovedFraction = 0.3;  // a joint moved over less of its nominal span is "not measured"
constexpr double kHint = 0.10;          // rad: a raw extreme this far from the nominal stop is "not there yet"

double deg(double rad) { return rad * 180.0 / M_PI; }
double nominal_span(int i) { return kGo2Limits[i][1] - kGo2Limits[i][0]; }

struct Tracker {
  std::array<float, kMedian> window{};
  int count = 0, next = 0;
  double now = 0.0, lo = 1e9, hi = -1e9;
  double tau_peak = 0.0, dq = 0.0;  // |tau_est| peak of about the last 0.5 s (Nm); joint speed (rad/s)
  int mode = -1;                    // motor_state.mode as the robot reports it

  void add(float q, float tau, float speed, int motor_mode) {
    tau_peak = std::max(tau_peak * 0.996, static_cast<double>(std::abs(tau)));
    dq = speed;
    mode = motor_mode;
    window[next] = q;
    next = (next + 1) % kMedian;
    count = std::min(count + 1, kMedian);
    if (count < kMedian) return;
    std::array<float, kMedian> s = window;
    std::nth_element(s.begin(), s.begin() + kMedian / 2, s.end());
    now = s[kMedian / 2];
    lo = std::min(lo, now);
    hi = std::max(hi, now);
  }
  bool measured(int i) const { return count >= kMedian && hi - lo >= kMovedFraction * nominal_span(i); }
};

std::string status(const Tracker& t, int i, double tol) {
  if (t.count < kMedian) return "no data";
  if (!t.measured(i)) return "-- not moved";
  const double err = (t.hi - t.lo) - nominal_span(i);
  char buf[96];
  if (std::abs(err) <= tol) return "OK, both stops";
  if (err > 0) {
    std::snprintf(buf, sizeof buf, "LONG %+.1f deg: a stop worn?", deg(err));
    return buf;
  }
  std::string s = "short " + std::to_string(static_cast<int>(std::lround(deg(err)))) + " deg:";
  if (t.lo > kGo2Limits[i][0] + kHint) s += " go to LOWER stop";
  if (t.hi < kGo2Limits[i][1] - kHint) s += " go to UPPER stop";
  return s;
}

void draw(const std::array<Tracker, 12>& tr, double tol) {
  std::string out = "\033[2J\033[H";
  out += "JOINT CALIBRATION - move each joint by hand to BOTH stops, one joint at a time, any order.\n";
  out += "Push gently: stop when you feel the stop. Press ENTER when all joints show OK.\n";
  out += "tau: the motor's own torque, peak of the last 0.5 s. Near 0 while you move a joint: the motor is free,\n"
         "and what you feel is the gearbox. It grows against the motion: the motor damps (our commands do not arrive).\n\n";
  char line[200];
  std::snprintf(line, sizeof line, "%-9s %8s %8s %8s %8s %6s %6s %4s  %s\n", "joint", "now", "min", "max", "span", "dq",
                "tau", "mode", "status");
  out += line;
  std::snprintf(line, sizeof line, "%-9s %8s %8s %8s %8s %6s %6s\n", "", "deg", "deg", "deg", "/nominal", "rad/s", "Nm");
  out += line;
  int ok = 0;
  for (int i = 0; i < 12; ++i) {
    const Tracker& t = tr[i];
    const bool have = t.count >= kMedian;
    char span[24];
    std::snprintf(span, sizeof span, "%3.0f/%-3.0f", have ? deg(t.hi - t.lo) : 0.0, deg(nominal_span(i)));
    const std::string st = status(t, i, tol);
    if (st.rfind("OK", 0) == 0) ++ok;
    std::snprintf(line, sizeof line, "%-9s %8.1f %8.1f %8.1f %8s %6.2f %6.2f %4d  %s\n", kGo2JointNames[i],
                  have ? deg(t.now) : 0.0, have ? deg(t.lo) : 0.0, have ? deg(t.hi) : 0.0, span, t.dq, t.tau_peak,
                  t.mode, st.c_str());
    out += line;
    if (i % 3 == 2) out += "\n";
  }
  std::snprintf(line, sizeof line, "%d/12 OK (span tolerance %.1f deg).  ENTER: finish.\n", ok, deg(tol));
  out += line;
  std::cout << out << std::flush;
}

std::string ask(const std::string& prompt) {
  std::cout << prompt << std::flush;
  std::string line;
  if (!std::getline(std::cin, line)) return "";
  line.erase(0, line.find_first_not_of(" \t"));
  return line;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args = rclcpp::remove_ros_arguments(argc, argv);
  const double tol = arg(args, "--tolerance").empty() ? 0.035 : std::stod(arg(args, "--tolerance"));
  const double kd = arg(args, "--kd").empty() ? 0.0 : std::stod(arg(args, "--kd"));

  const Paths paths = Paths::find();
  const std::string path = joint_calibration_path(paths);
  JointCalibration previous;
  try {
    previous = load_joint_calibration(paths);
  } catch (const std::exception& e) {
    std::cout << "[Calibration] The present file is not usable (" << e.what() << "); it will be replaced.\n";
  }

  std::cout << "\n" << std::string(60, '=') << "\n GO2 JOINT CALIBRATION (by hand, at the mechanical stops)\n"
            << std::string(60, '=') << "\n"
            << "1. The robot LIES DOWN and then ALL MOTORS GO LIMP (no torque).\n"
            << "2. Lift it or put it on its back, so that every leg moves freely.\n"
            << "3. Move each joint to its two stops. Hold the other joints of that leg clear\n"
            << "   of the body, so that the joint touches its stop and not the body.\n"
            << "Present calibration: " << (previous.loaded ? path + " (" + previous.date + ")" : "none") << "\n"
            << std::string(60, '=') << std::endl;
  if (ask("Press ENTER to start (Ctrl+C to cancel)... ").empty() && std::cin.eof()) return 0;

  unsetenv("CYCLONEDDS_URI");
  RobotIO io;
  try {
    io.init(arg(args, "--interface"));
  } catch (const std::exception& e) {
    std::cerr << "[SDK2] Failed to initialize: " << e.what() << std::endl;
    return 1;
  }
  io.release_motion_mode([](const std::string& msg) { std::cout << msg << std::endl; });
  LowState state;
  uint64_t seq = 0;
  std::cout << "Waiting for LowState..." << std::endl;
  for (int n = 0; !io.take(state, seq); ++n) {
    if (n == 50) std::cout << "No LowState after 5 s: check --interface and that the robot is on." << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  std::array<Tracker, 12> trackers;
  std::mutex mutex;
  std::atomic<bool> running{true};
  // Zero torque with finite values only: tau = kp*(q - q_m) + kd*(dq - dq_m) + tau_ff = 0 with kp = kd = tau_ff = 0
  // (--kd adds a little damping against the hand). The Go2 does not obey PosStopF / VelStopF (stopped_low_cmd):
  // with them the motors kept the last command, the real_driver's emergency damping.
  std::thread loop([&] {
    LowCmd cmd = stopped_low_cmd();
    for (int i = 0; i < 12; ++i) {
      auto& mc = cmd.motor_cmd()[i];
      mc.q() = 0.0f;
      mc.dq() = 0.0f;
      mc.kp() = 0.0f;
      mc.kd() = static_cast<float>(std::max(kd, 0.0));
      mc.tau() = 0.0f;
    }
    LowState s;
    uint64_t s_seq = seq;
    auto next = Clock::now();
    while (running) {
      if (io.take(s, s_seq)) {
        std::lock_guard<std::mutex> lock(mutex);
        for (int i = 0; i < 12; ++i) {
          const auto& m = s.motor_state()[i];
          trackers[i].add(m.q(), m.tau_est(), m.dq(), m.mode());
        }
      }
      io.write(cmd);
      next += std::chrono::milliseconds(2);
      std::this_thread::sleep_until(next);
    }
  });

  std::atomic<bool> finished{false};
  std::thread input([&] {
    std::string line;
    std::getline(std::cin, line);
    finished = true;
  });
  while (!finished) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      draw(trackers, tol);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  input.join();
  std::array<Tracker, 12> tr;
  {
    std::lock_guard<std::mutex> lock(mutex);
    tr = trackers;
  }

  // Offsets. Motors stay limp while the operator answers.
  std::array<double, 12> offset{};
  std::array<std::string, 12> source;
  std::array<std::array<double, 2>, 12> stops{};
  std::cout << "\n" << std::string(60, '=') << "\n RESULT\n" << std::string(60, '=') << "\n";
  for (int i = 0; i < 12; ++i) {
    const Tracker& t = tr[i];
    const double old = previous.loaded ? previous.offset[i] : 0.0;
    stops[i] = {t.lo, t.hi};
    if (!t.measured(i)) {
      offset[i] = old;
      source[i] = previous.loaded ? "not measured, previous kept" : "not measured, 0";
      std::printf("%-9s not measured: keeps %+.2f deg\n", kGo2JointNames[i], deg(old));
      continue;
    }
    const double off_lo = t.lo - kGo2Limits[i][0], off_hi = t.hi - kGo2Limits[i][1];
    const double err = (t.hi - t.lo) - nominal_span(i);
    if (std::abs(err) <= tol) {
      offset[i] = 0.5 * (off_lo + off_hi);
      source[i] = "mean of both stops";
      std::printf("%-9s %+6.2f deg (lower %+.2f, upper %+.2f; was %+.2f)\n", kGo2JointNames[i], deg(offset[i]),
                  deg(off_lo), deg(off_hi), deg(old));
      continue;
    }
    // The stop with the smaller offset is the default: a stop not reached and a worn stop both give the larger one.
    const char def = std::abs(off_lo) <= std::abs(off_hi) ? 'l' : 'u';
    std::printf("\n%-9s span %s by %.1f deg: %s.\n", kGo2JointNames[i], err > 0 ? "LONG" : "short", deg(std::abs(err)),
                err > 0 ? "a stop is worn or bent, or the joint went past it" : "a stop was not reached");
    std::printf("          [l] lower stop %+.2f deg   [u] upper stop %+.2f deg   [m] mean %+.2f deg\n"
                "          [k] keep previous %+.2f deg   [z] zero\n",
                deg(off_lo), deg(off_hi), deg(0.5 * (off_lo + off_hi)), deg(old));
    std::string c = ask(std::string("          choice [") + def + "]: ");
    const char ch = c.empty() ? def : static_cast<char>(std::tolower(c[0]));
    switch (ch) {
      case 'u': offset[i] = off_hi; source[i] = "upper stop only"; break;
      case 'm': offset[i] = 0.5 * (off_lo + off_hi); source[i] = "mean, span off"; break;
      case 'k': offset[i] = old; source[i] = "previous kept"; break;
      case 'z': offset[i] = 0.0; source[i] = "set to 0"; break;
      default: offset[i] = off_lo; source[i] = "lower stop only"; break;
    }
  }

  // The same joint on the four legs: when all four spans are off from the nominal by the same amount, the nominal
  // range is not this robot's, and every offset of that joint carries about half that error.
  const char* kinds[3] = {"hip", "thigh", "calf"};
  for (int k = 0; k < 3; ++k) {
    double lo = 1e9, hi = -1e9, sum = 0.0;
    int n = 0;
    for (int leg = 0; leg < 4; ++leg) {
      const int i = 3 * leg + k;
      if (!tr[i].measured(i)) continue;
      const double err = (tr[i].hi - tr[i].lo) - nominal_span(i);
      lo = std::min(lo, err);
      hi = std::max(hi, err);
      sum += err;
      ++n;
    }
    if (n == 4 && std::abs(sum / 4) > tol && hi - lo < tol)
      std::printf("\nNOTE: all four %s spans are %+.1f deg from the nominal span. The nominal %s range may not be\n"
                  "      this robot's; the %s offsets then carry about %.1f deg of error each.\n",
                  kinds[k], deg(sum / 4), kinds[k], kinds[k], deg(std::abs(sum / 8)));
  }

  std::printf("\n%-9s %9s %9s  %s\n", "joint", "new deg", "old deg", "source");
  bool too_big = false;
  for (int i = 0; i < 12; ++i) {
    const bool big = std::abs(offset[i]) > kMaxJointOffset;
    too_big = too_big || big;
    std::printf("%-9s %+9.2f %+9.2f  %s%s\n", kGo2JointNames[i], deg(offset[i]),
                deg(previous.loaded ? previous.offset[i] : 0.0), source[i].c_str(),
                big ? "  <-- ABOVE LIMIT: motor slipped? repair it" : "");
  }

  int ret = 0;
  if (too_big) {
    std::printf("\nNot saved: an offset is above %.1f deg. Repeat the calibration, or repair that joint.\n",
                deg(kMaxJointOffset));
    ret = 1;
  } else if (ask("\nSave to " + path + "? [y/N]: ").rfind('y', 0) == 0) {
    const std::string err = save_joint_calibration(path, offset, stops, source);
    if (err.empty()) {
      std::printf("Saved. real_driver and test_joints use it from their next start.\n");
    } else {
      std::printf("NOT saved: %s\n", err.c_str());
      ret = 1;
    }
  } else {
    std::printf("Not saved.\n");
  }

  running = false;
  loop.join();
  io.close();
  std::fflush(nullptr);
  std::_Exit(ret);
}
