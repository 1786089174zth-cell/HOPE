// Exercise the deployment mailbox, receiver and observation encoder on a
// deterministic clock.
#include "a3_pingpong/pp_policy.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <iostream>

using namespace a3_pingpong;
static std::int64_t sim_ns = 0;
extern "C" int __real_clock_gettime(clockid_t, timespec *);
extern "C" int __wrap_clock_gettime(clockid_t which, timespec *ts) {
  if (which != CLOCK_REALTIME && which != CLOCK_MONOTONIC)
    return __real_clock_gettime(which, ts);
  ts->tv_sec = (which == CLOCK_REALTIME ? 20000 : 1000) + sim_ns / 1000000000;
  ts->tv_nsec = sim_ns % 1000000000;
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  PpPolicyConfig cfg;
  cfg.planner_mode = cfg.policy_native = cfg.single_swing =
      cfg.shared_session_home = true;
  cfg.loc_mode = LocMode::kExternalBase;
  cfg.deploy_cfg_path = argv[2];
  cfg.level = 0;
  PpPolicy policy(argv[1], cfg);
  assert(policy.onnx().verified_strokes());
  auto base = std::make_shared<PpBasePoseInput>();
  auto racket = std::make_shared<PpRacketTargetInput>(
      policy.expected_planner_wire_schema());
  policy.SetBasePoseInput(base);
  policy.SetRacketInput(racket);
  a3_deploy::SessionHomeReceipt home;
  policy.SetSessionHomePublisher([&](const auto &wire) {
    assert(a3_deploy::SessionHomeReceipt::parse(wire, home));
  });
  robot_io::RobotState state;
  Eigen::VectorXd pose_q = policy.onnx().default_q();
  int count, idx;
  double angle;
  if (!(std::cin >> count))
    return 3;
  for (int j = 0; j < count; ++j) {
    std::cin >> idx >> angle;
    pose_q[idx] = angle;
  }
  state.q = to_sdk_order(pose_q, policy.isaac_to_sdk());
  state.dq = Eigen::VectorXd::Zero(31);
  state.imu_quat_wxyz = Vec4(1, 0, 0, 0);
  state.imu_gyro = Vec3::Zero();
  robot_io::RobotCommand command;
  const int pose = policy.onnx().causal_pose(pose_q);
  constexpr double home_y = -.4225;
  int tick = 0, flight, revision;
  double y, z, vx, vy, vz, remaining, age;
  auto step = [&]() {
    const double now = PpNowWallSec(), sec = std::floor(now);
    base->SetFromFlat({2, 1, double(tick + 1), sec, double(sim_ns % 1000000000),
                       0., home_y, .95, 1, 0, 0, 0, 1,
                       double(kV17RequiredBaseFlags), 7, 8});
    assert(policy.ComputeCommand(tick, state, command));
    ++tick;
    sim_ns += 20000000;
  };
  for (int warmup = 0; warmup < 65; ++warmup)
    step();
  std::cout << std::setprecision(12);
  int k = 0, sequence = 0;
  int packets;
  while (std::cin >> packets) {
    for (int j = 0; j < packets; ++j) {
      std::cin >> flight >> revision >> y >> z >> vx >> vy >> vz >> remaining >>
          age;
      const double now = PpNowWallSec();
      const double generated = now - age;
      racket->SetFromFlat(
          {4,
           double(revision > 0),
           y <= policy.onnx().causal_split() ? 1. : -1.,
           .58,
           y + home_y,
           z,
           vx,
           vy,
           vz,
           revision > 0 ? remaining + age : 0.,
           revision > 0 ? now + remaining : 0.,
           0,
           std::floor(generated),
           double(std::llround((generated - std::floor(generated)) * 1e9)),
           double(++sequence),
           revision > 0 ? double(flight) : 0.,
           revision > 0 ? double(revision) : 0.,
           12,
           .01,
           double(home.epoch)});
    }
    step();
    const auto &obs = policy.last_obs_unsafe();
    std::cout << k++ << ' ' << pose << ' ' << obs[76] << ' ' << obs[81] << ' '
              << obs[103] << ' ' << obs[104] << ' ' << obs[105] + .95 << ' '
              << obs[109] << ' ' << obs[106] << ' ' << obs[107] << ' '
              << obs[108] << ' ' << policy.planner_status() << '\n';
  }
}
