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
  state.q = to_sdk_order(policy.onnx().default_q(), policy.isaac_to_sdk());
  state.dq = Eigen::VectorXd::Zero(31);
  state.imu_quat_wxyz = Vec4(1, 0, 0, 0);
  state.imu_gyro = Vec3::Zero();
  robot_io::RobotCommand command;
  const int pose = policy.onnx().causal_pose(policy.onnx().default_q());
  constexpr double home_y = -.4225;
  int tick = 0, flight, revision;
  double y, z, vx, vy, vz, remaining;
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
  while (std::cin >> flight >> revision >> y >> z >> vx >> vy >> vz >>
         remaining) {
    if (revision > 0) {
      const double now = PpNowWallSec();
      racket->SetFromFlat({4,
                           1,
                           y <= policy.onnx().causal_split() ? 1. : -1.,
                           .58,
                           y + home_y,
                           z,
                           vx,
                           vy,
                           vz,
                           remaining,
                           now + remaining,
                           0,
                           std::floor(now),
                           double(sim_ns % 1000000000),
                           double(++sequence),
                           double(flight),
                           double(revision),
                           12,
                           .01,
                           double(home.epoch)});
    }
    step();
    const auto &obs = policy.last_obs_unsafe();
    std::cout << k++ << ' ' << pose << ' ' << obs[76] << ' ' << obs[81] << ' '
              << obs[103] << ' ' << obs[104] << ' ' << obs[105] + .95 << ' '
              << obs[109] << ' ' << policy.planner_status() << '\n';
  }
}
