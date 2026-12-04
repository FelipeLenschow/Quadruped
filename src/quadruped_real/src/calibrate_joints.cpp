// Joint zero calibration at the mechanical stops, by hand. The robot lies down and its motors go limp; the
// operator moves each joint, one at a time and in any order, to its two stops. This tool only listens: it keeps
// the lowest and highest angle of every joint, and on ENTER it calculates the offsets.
//
// The reference is the robot's own legs, not the URDF's limits: this Go2's stops are not at the URDF's limits (hips
// at about +-49 deg, not +-60), but the four legs agree with each other where the Unitree calibration is right. For
// each joint kind (hip, thigh, calf) the reference stops are the median of the legs whose span agrees, so Unitree's
// zero is kept and only a joint that differs from the other legs gets an offset. A left hip turns the other way,
// so its stops are mirrored before the comparison. --reference=nominal uses the URDF's limits instead.
//
// When a joint's span agrees with the reference span, its offset is the mean of its two stops' offsets. When it
// does not, a stop was not reached or is worn, and the operator selects the stop to use. The offsets go to
// joint_calibration.yaml, which real_driver and test_joints apply. --from_file=<joint_calibration.yaml> calculates
// again from the stops in that file, without the robot.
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
#include <vector>

#include <rclcpp/utilities.hpp>
#include <yaml-cpp/yaml.h>

#include "config_loader.hpp"
#include "joint_calibration.hpp"
#include "robot_io.hpp"

using namespace quadruped_real;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kMedian = 9;             // LowState samples (500 Hz) in the median that takes out encoder spikes
constexpr double kMovedFraction = 0.3;  // a joint moved over less of its nominal span is "not measured"
constexpr double kHint = 0.10;          // rad: an extreme this far inside the reference stop is "not there yet"
constexpr double kBroken = 0.17;        // rad: a span this far from the reference: a stop is broken or the joint loose
const char* const kKinds[3] = {"hip", "thigh", "calf"};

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

// FL and RL hips: same axis as the right hips, but the leg on the other side, so their stops are mirrored.
bool mirrored(int i) { return i % 3 == 0 && (i / 3 == 1 || i / 3 == 3); }

// The stops' errors from the nominal ones (rad), in the frame the four legs share (mirrored for a left hip).
std::array<double, 2> stop_errors(const Tracker& t, int i) {
  if (!mirrored(i)) return {t.lo - kGo2Limits[i][0], t.hi - kGo2Limits[i][1]};
  return {-t.hi + kGo2Limits[i][1], -t.lo + kGo2Limits[i][0]};
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// The reference of one joint kind, as errors from the nominal stops (shared frame). legs == 0: the nominal ones.
struct Ref {
  double lo = 0.0, hi = 0.0, span = 0.0;  // span: reference span minus nominal span
  int legs = 0;
  std::string names;
};

Ref reference(const std::array<Tracker, 12>& tr, int kind, double tol, bool use_legs) {
  Ref r;
  if (!use_legs) return r;
  std::vector<double> spans;
  for (int leg = 0; leg < 4; ++leg) {
    const int i = 3 * leg + kind;
    if (tr[i].measured(i)) spans.push_back(tr[i].hi - tr[i].lo - nominal_span(i));
  }
  if (spans.size() < 2) return r;
  const double span = median(spans);
  std::vector<double> los, his;
  std::string names;
  for (int leg = 0; leg < 4; ++leg) {
    const int i = 3 * leg + kind;
    if (!tr[i].measured(i) || std::abs(tr[i].hi - tr[i].lo - nominal_span(i) - span) > tol) continue;
    const auto e = stop_errors(tr[i], i);
    los.push_back(e[0]);
    his.push_back(e[1]);
    names += std::string(names.empty() ? "" : " ") + std::string(kGo2JointNames[i]).substr(0, 2);
  }
  if (los.size() < 2) return r;
  r.lo = median(los);
  r.hi = median(his);
  r.span = r.hi - r.lo;
  r.legs = static_cast<int>(los.size());
  r.names = names;
  return r;
}

struct Verdict {
  bool measured = false, span_ok = false;
  double d_span = 0.0;               // span minus the reference span (rad)
  double off_lo = 0.0, off_hi = 0.0;  // the offset from the lower stop alone and from the upper stop alone (rad)
};

Verdict judge(const Tracker& t, int i, const Ref& r, double tol) {
  Verdict v;
  if (!t.measured(i)) return v;
  v.measured = true;
  const auto e = stop_errors(t, i);
  const double m_lo = e[0] - r.lo, m_hi = e[1] - r.hi;
  // Back to the joint's own frame: a mirrored joint's lower stop is the shared frame's upper one, sign inverted.
  v.off_lo = mirrored(i) ? -m_hi : m_lo;
  v.off_hi = mirrored(i) ? -m_lo : m_hi;
  v.d_span = (t.hi - t.lo) - nominal_span(i) - r.span;
  v.span_ok = std::abs(v.d_span) <= tol;
  return v;
}

std::string status(const Tracker& t, int i, const Ref& r, double tol) {
  if (t.count < kMedian) return "no data";
  if (!t.measured(i)) return "-- not moved";
  const Verdict v = judge(t, i, r, tol);
  char buf[96];
  if (v.span_ok) return "OK, both stops";
  if (v.d_span > 0) {
    std::snprintf(buf, sizeof buf, "LONG %+.1f deg: %s", deg(v.d_span),
                  v.d_span > kBroken ? "STOP BROKEN or joint loose?" : "a stop worn?");
    return buf;
  }
  std::snprintf(buf, sizeof buf, "short %.1f deg:", deg(v.d_span));
  std::string s = buf;
  if (v.off_lo > kHint) s += " go to LOWER stop";
  if (v.off_hi < -kHint) s += " go to UPPER stop";
  return s;
}

std::string ref_line(const Ref& r, int kind) {
  char buf[160];
  if (r.legs == 0)
    std::snprintf(buf, sizeof buf, "%-5s reference: URDF limits (fewer than 2 legs agree yet)\n", kKinds[kind]);
  else
    std::snprintf(buf, sizeof buf, "%-5s reference: %d legs (%s), stops %+.1f / %+.1f deg from the URDF's\n",
                  kKinds[kind], r.legs, r.names.c_str(), deg(r.lo), deg(r.hi));
  return buf;
}

void draw(const std::array<Tracker, 12>& tr, double tol, bool use_legs) {
  Ref refs[3];
  for (int k = 0; k < 3; ++k) refs[k] = reference(tr, k, tol, use_legs);
  std::string out = "\033[2J\033[H";
  out += "JOINT CALIBRATION - move each joint by hand to BOTH stops, one joint at a time, any order.\n";
  out += "Push gently: stop when you feel the stop. Press ENTER when all joints show OK.\n";
  out += "tau: the motor's own torque, peak of the last 0.5 s. Near 0 while you move a joint: the motor is free.\n";
  out += "span: measured / reference (the other legs' span; the URDF's until 2 legs agree).\n\n";
  char line[200];
  std::snprintf(line, sizeof line, "%-9s %8s %8s %8s %8s %6s %6s %4s  %s\n", "joint", "now", "min", "max", "span", "dq",
                "tau", "mode", "status");
  out += line;
  std::snprintf(line, sizeof line, "%-9s %8s %8s %8s %8s %6s %6s\n", "", "deg", "deg", "deg", "/ref", "rad/s", "Nm");
  out += line;
  int ok = 0;
  for (int i = 0; i < 12; ++i) {
    const Tracker& t = tr[i];
    const Ref& r = refs[i % 3];
    const bool have = t.count >= kMedian;
    char span[24];
    std::snprintf(span, sizeof span, "%3.0f/%-3.0f", have ? deg(t.hi - t.lo) : 0.0, deg(nominal_span(i) + r.span));
    const std::string st = status(t, i, r, tol);
    if (st.rfind("OK", 0) == 0) ++ok;
    std::snprintf(line, sizeof line, "%-9s %8.1f %8.1f %8.1f %8s %6.2f %6.2f %4d  %s\n", kGo2JointNames[i],
                  have ? deg(t.now) : 0.0, have ? deg(t.lo) : 0.0, have ? deg(t.hi) : 0.0, span, t.dq, t.tau_peak,
                  t.mode, st.c_str());
    out += line;
    if (i % 3 == 2) out += "\n";
  }
  for (int k = 0; k < 3; ++k) out += ref_line(refs[k], k);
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
  const bool use_legs = arg(args, "--reference") != "nominal";
  const std::string from_file = arg(args, "--from_file");

  const Paths paths = Paths::find();
  const std::string path = joint_calibration_path(paths);
  JointCalibration previous;
  try {
    previous = load_joint_calibration(paths);
  } catch (const std::exception& e) {
    std::cout << "[Calibration] The present file is not usable (" << e.what() << "); it will be replaced.\n";
  }

  // The loop thread uses these until the end of main, so they live here and not in the robot's branch.
  std::array<Tracker, 12> tr, trackers;
  std::mutex mutex;
  RobotIO io;
  std::atomic<bool> running{true};
  std::thread loop;
  if (!from_file.empty()) {
    // The stops of an earlier run (joint_calibration.yaml's stops:), to calculate again without the robot.
    try {
      const YAML::Node stops = YAML::LoadFile(from_file)["stops"];
      for (int i = 0; i < 12; ++i) {
        const YAML::Node v = stops[kGo2JointNames[i]];
        if (!v || v.size() != 2) continue;
        tr[i].count = kMedian;
        tr[i].lo = v[0].as<double>();
        tr[i].hi = v[1].as<double>();
        tr[i].now = tr[i].lo;
      }
    } catch (const std::exception& e) {
      std::cerr << "[Calibration] Cannot read stops from " << from_file << ": " << e.what() << std::endl;
      return 1;
    }
    draw(tr, tol, use_legs);
  } else {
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

    // Zero torque with finite values only: tau = kp*(q - q_m) + kd*(dq - dq_m) + tau_ff = 0 with kp = kd = tau_ff = 0
    // (--kd adds a little damping against the hand). The Go2 does not obey PosStopF / VelStopF (stopped_low_cmd):
    // with them the motors kept the last command, the real_driver's emergency damping.
    loop = std::thread([&] {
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
        draw(trackers, tol, use_legs);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    input.join();
    {
      std::lock_guard<std::mutex> lock(mutex);
      tr = trackers;
    }
  }

  // Offsets. Motors stay limp while the operator answers.
  std::array<double, 12> offset{};
  std::array<std::string, 12> source;
  std::array<std::array<double, 2>, 12> stops{};
  std::cout << "\n" << std::string(60, '=') << "\n RESULT\n" << std::string(60, '=') << "\n";
  Ref refs[3];
  for (int k = 0; k < 3; ++k) {
    refs[k] = reference(tr, k, tol, use_legs);
    std::cout << ref_line(refs[k], k);
  }
  std::cout << "\n";
  for (int i = 0; i < 12; ++i) {
    const Tracker& t = tr[i];
    const double old = previous.loaded ? previous.offset[i] : 0.0;
    stops[i] = {t.lo, t.hi};
    const Verdict v = judge(t, i, refs[i % 3], tol);
    if (!v.measured) {
      offset[i] = old;
      source[i] = previous.loaded ? "not measured, previous kept" : "not measured, 0";
      std::printf("%-9s not measured: keeps %+.2f deg\n", kGo2JointNames[i], deg(old));
      continue;
    }
    const double mean = 0.5 * (v.off_lo + v.off_hi);
    if (v.span_ok) {
      offset[i] = mean;
      source[i] = "mean of both stops";
      std::printf("%-9s %+6.2f deg (lower stop %+.2f, upper stop %+.2f; was %+.2f)\n", kGo2JointNames[i], deg(mean),
                  deg(v.off_lo), deg(v.off_hi), deg(old));
      continue;
    }
    // Default: with the two stops' offsets far apart in opposite directions, both stops are past (LONG) or both short
    // of the reference ones by about the same, and the mean is the best guess. Else one stop is the bad one (not
    // reached, or worn), and it is the one with the larger offset.
    const bool both_far = std::abs(v.off_lo) > tol && std::abs(v.off_hi) > tol;
    const bool opposite = (v.off_lo < 0.0) != (v.off_hi < 0.0);
    const char def = both_far && opposite ? 'm' : (std::abs(v.off_lo) <= std::abs(v.off_hi) ? 'l' : 'u');
    std::printf("\n%-9s span %s by %.1f deg than the reference: %s.\n", kGo2JointNames[i],
                v.d_span > 0 ? "LONGER" : "shorter", deg(std::abs(v.d_span)),
                v.d_span > kBroken   ? "CHECK THIS JOINT BY HAND: a stop is broken or the joint is loose"
                : v.d_span > 0       ? "a stop is worn or bent, or the joint went past it"
                                     : "a stop was not reached");
    std::printf("          [l] lower stop %+.2f deg   [u] upper stop %+.2f deg   [m] mean %+.2f deg\n"
                "          [k] keep previous %+.2f deg   [z] zero\n",
                deg(v.off_lo), deg(v.off_hi), deg(mean), deg(old));
    std::string c = ask(std::string("          choice [") + def + "]: ");
    const char ch = c.empty() ? def : static_cast<char>(std::tolower(c[0]));
    switch (ch) {
      case 'l': offset[i] = v.off_lo; source[i] = "lower stop only"; break;
      case 'u': offset[i] = v.off_hi; source[i] = "upper stop only"; break;
      case 'm': offset[i] = mean; source[i] = "mean, span off"; break;
      case 'k': offset[i] = old; source[i] = "previous kept"; break;
      default: offset[i] = 0.0; source[i] = "set to 0"; break;
    }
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
  if (loop.joinable()) {
    loop.join();
    io.close();
  }
  std::fflush(nullptr);
  std::_Exit(ret);
}
