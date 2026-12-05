// Exercise the fixed-HOME wire, native Runner and actor observation with an exported dual policy.
#include "a3_pingpong/pp_policy.hpp"
#include <iostream>
#include <stdexcept>

using namespace a3_pingpong;

static void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

int main(int argc, char** argv) {
  require(argc == 2 || argc == 3 || argc == 5, "expected a dual-stream policy directory");
  const std::string dir = argv[1];
  const bool mixed_stream = argc == 3 && std::string(argv[2]) == "mixed-stream";
  PpPolicyConfig cfg;
  cfg.planner_mode = cfg.policy_native = cfg.single_swing = true;
  cfg.shared_session_home = cfg.gate3_qdes_audit_only = true;
  cfg.gate3_force_every_flight = argc != 5 && !mixed_stream;
  cfg.level = 0;
  cfg.loc_mode = LocMode::kExternalBase;
  cfg.deploy_cfg_path = dir + "/params/deploy.yaml";
  PpPolicy runner(dir + "/exported/policy.onnx", cfg);
  auto base = std::make_shared<PpBasePoseInput>();
  auto racket = std::make_shared<PpRacketTargetInput>(4);
  runner.SetBasePoseInput(base);
  runner.SetRacketInput(racket);
  runner.SetSessionHomePublisher([](const std::vector<double>&) {});

  robot_io::RobotState state;
  state.q = runner.official_stand_q();
  state.dq = Eigen::VectorXd::Zero(31);
  state.imu_quat_wxyz = Eigen::Vector4d(1, 0, 0, 0);
  state.imu_gyro = Eigen::Vector3d::Zero();
  int tick = 0;
  auto step = [&]() {
    const double now = PpNowWallSec(), sec = std::floor(now);
    base->SetFromFlat({2, 1, double(tick + 1), sec, std::floor((now - sec) * 1e9),
                       -.5, -.7625, 1., 1, 0, 0, 0, 1, double(kV17RequiredBaseFlags), 1, 1});
    robot_io::RobotCommand command;
    require(runner.ComputeCommand(tick++, state, command), "control step failed");
    return runner.last_obs_unsafe().tail(7).eval();  // position, velocity, time to strike
  };

  runner.rearm_yaw_align();
  for (int i = 0; i < 20; ++i) step();
  const auto home = runner.session_home_unsafe();
  require(home.epoch != 0, "missing session HOME");
  int seq = 0;
  auto packet = [&](int revision, double y, double vx, double lead) {
    const double now = PpNowWallSec(), sec = std::floor(now);
    racket->SetFromFlat({4, 1, y <= -.275 ? 1. : -1., home.x + home.plane_x, home.y + y, argc == 5 ? std::stod(argv[3]) : 1.03, vx, 0, .7,
                         lead, now + lead, 0, sec, std::floor((now - sec) * 1e9),
                         double(++seq), 1, double(revision), 12, .06, double(home.epoch)});
  };

  if (argc == 5) {
    const double y = std::stod(argv[2]);
    packet(1, y, 1.8, .24);
    step();
    require(runner.last_obs_unsafe()[81] == std::stoi(argv[4]), "wrong six-stroke code or rejected edge");
    packet(2, y < -.275 ? -.29 : .09, 1.8, .20);
    step();
    require(runner.last_obs_unsafe()[81] == std::stoi(argv[4]), "same-side revision changed locked stroke");
    std::cout << "MIXED_SIX_PASS " << y << " " << argv[3] << " " << argv[4] << "\n";
    return 0;
  }
  if (argc == 3) {
    packet(1, -.29, 1.8, .98);
    auto early = step();
    require(early[6] > .89 && runner.last_obs_unsafe()[76] > .10 && runner.last_obs_unsafe()[81] == 0.,
            "first packet did not reach a provisional actor");
    packet(2, -.24, 1.8, .95);
    require(step()[1]-early[1] > .04 && runner.last_obs_unsafe()[81] == 0., "provisional hand could not reverse");
    packet(3, -.02, 1.8, .92);
    step();
    packet(4, -.01, 1.8, .89);
    const auto locked = step();
    require(runner.last_obs_unsafe()[81] == (mixed_stream ? 6. : 1.), "clear consecutive revisions did not lock expected stroke");
    packet(5, -.40, 2., .86);
    require(std::abs(step()[1]-locked[1]) < 1e-5, "cross-side packet escaped lock");
    if (mixed_stream) {
      packet(6, .03, 2., .82);
      const auto revised = step();
      require(std::abs(revised[1]-locked[1]-.04) < 1e-5 && std::abs(revised[3]-locked[3]-.2) < 1e-5 &&
              revised[6] < locked[6] && runner.last_obs_unsafe()[81] == 6., "locked same-side correction missing");
      packet(6, .08, 2.1, .76);
      require(std::abs(step()[1]-revised[1]) < 1e-5, "duplicate revision changed actor target");
      while (runner.last_obs_unsafe()[109] > .035 && tick < 100) step();
      require(runner.last_obs_unsafe()[109] <= .035, "did not reach freeze window");
      packet(7, .07, 2.1, .08);
      const auto frozen = step();
      require(std::abs(frozen[1]-revised[1]) < 1e-5 && std::abs(frozen[3]-revised[3]) < 1e-5, "freeze failed");
    }
    std::cout << (mixed_stream ? "MIXED_STREAM_PASS\n" : "CAUSAL_STREAM_PASS\n");
    return 0;
  }
  packet(1, .02, 1.8, .35);
  const auto first = step();
  packet(2, .05, 2., .31);
  const auto revised = step();
  require(std::abs(revised[1] - first[1] - .03) < 1e-5, "position revision missing");
  require(std::abs(revised[3] - first[3] - .2) < 1e-5, "velocity revision missing");
  require(revised[6] < first[6] - .025 && revised[6] > first[6] - .06, "deadline revision missing");
  packet(2, .09, 2.2, .25);
  require(std::abs(step()[3] - revised[3]) < 1e-5, "duplicate revision changed actor input");
  for (int i = 0; i < 20 && runner.last_obs_unsafe()[109] > .035; ++i) step();
  require(runner.last_obs_unsafe()[109] <= .035, "actor did not enter freeze window");
  packet(3, .08, 2.1, .08);
  const auto frozen = step();
  require(std::abs(frozen[3] - revised[3]) < 1e-5 && std::abs(frozen[1] - revised[1]) < 1e-5,
          "late revision changed actor input");
  std::cout << "DUAL_STREAM_PASS\n";
}
