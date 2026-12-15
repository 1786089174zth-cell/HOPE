// Replay the recorded camera stream through the production packetizer, estimator and predictor
// from hope_ws/src/hope_planner_cpp. Built and driven by commit_replay.py.
//
//   commit_replay <return_physics.yaml> <ball_profile.yaml> <packetizer.yaml> <planner.yaml> <plane_x> <gate_x|nan> <policy_lead_s> < in.bin > out.bin
//
// Optional first-valid or late-stream mode emits revisions and appends the racket
// solve validity and requested vx,vy,vz (17 doubles per row).
// Append --events to replay one continuous stream, poll on clock ticks (NaN positions), and
// write starts, epochs and packet revisions to stderr as CSV.
// first-valid-ft48-spin uses the same forecasts to isolate the field return-spin correction.
// in: rows of 4 float64 in time order: time (s), ball position in the table frame (x from the robot's edge towards
// the net, z of the ball's centre above the table top). out: one row of 13 float64 per commit: time of the
// commit (its latest sample), samples and span (s) of the fit, valid, predicted strike time, ball position (3) and
// velocity (3) at the plane, predicted bounces, time the gate (or the net) was passed.
#include "hope_planner_cpp/batch_physics_estimator.hpp"
#include "hope_planner_cpp/future_contact_predictor.hpp"
#include "hope_planner_cpp/incoming_trajectory.hpp"
#include "hope_planner_cpp/return_physics_yaml.hpp"
#include "hope_planner_cpp/spin_estimator.hpp"
#include "hope_planner_cpp/racket_target_planner.hpp"
#include "hope_planner_cpp/return_spin/solution.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <array>
#include <cstdint>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace hp = hope_planner_cpp;

static double val(YAML::Node n, const char* k, double fallback) { return n[k] ? n[k].as<double>() : fallback; }
static bool flag(YAML::Node n, const char* k, bool fallback) { return n[k] ? n[k].as<bool>() : fallback; }

static hp::EstimatorConfig estimator_config(YAML::Node n, const char* window) {
  hp::EstimatorConfig c;
  c.window_s = val(n, window, .18);
  c.max_sample_gap_s = val(n, "batch_max_sample_gap_s", 0.);
  c.single_flight_only = flag(n, "batch_single_flight_only", false);
  c.min_span_s = val(n, "batch_estimator_min_span_s", .08);
  c.min_samples = val(n, "batch_estimator_min_samples", 12);
  c.post_bounce_min_span_s = val(n, "batch_post_bounce_min_span_s", 0.);
  c.post_bounce_exclusion_s = val(n, "batch_post_bounce_exclusion_s", .008);
  c.spin_enabled = flag(n, "future_contact_magnus_enabled", true);
  c.spin_min_coherence = val(n, "future_contact_spin_min_coherence", .4);
  return c;
}

static hp::FutureContactConfig future_config(YAML::Node n) {
  hp::FutureContactConfig c;
  c.spin_enabled = flag(n, "future_contact_spin_enabled", true);
  c.magnus_enabled = flag(n, "future_contact_magnus_enabled", true);
  c.tangential_gain = val(n, "future_contact_spin_tangential_gain", .41642144985036184);
  c.omega_scale = val(n, "future_contact_spin_omega_scale", 1.);
  c.min_coherence = val(n, "future_contact_spin_min_coherence", .4);
  c.require_spin_for_future_contact = flag(n, "future_contact_require_spin", true);
  return c;
}

int main(int argc, char** argv) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  const bool batch = argc == 10 && std::string(argv[9]) == "--batch";
  const bool trace = argc == 10 && std::string(argv[9]) == "--events";
  const std::string mode = argc >= 9 ? argv[8] : "";
  const bool field_spin = mode == "first-valid-ft48-spin" || mode == "late-stream-ft48-spin";
  const bool field_estimator = field_spin || mode == "first-valid-ft48-estimator";
  const bool score_truth = mode == "score-truth";
  const bool stream = mode == "first-valid" || mode == "late-stream" || field_estimator;
  if (argc != 8 && !(argc == 9 && (stream || score_truth)) && !((batch || trace) && stream)) {
    std::fprintf(stderr, "usage: commit_replay <return.yaml> <ball.yaml> <packetizer.yaml> <planner.yaml> <plane_x> <gate_x|nan> <policy_lead_s> [mode [--batch|--events]]\n");
    return 2;
  }
  const double plane = std::atof(argv[5]), gate = std::atof(argv[6]), lead = std::atof(argv[7]);
  hp::BallPhysics ball;
  hp::PlannerConfig pc;
  hp::load_return_physics_yaml(argv[1], ball, pc);
  hp::load_ball_profile_yaml(argv[2], ball);
  pc.max_predict_time_s = 2.6;
  auto pk = YAML::LoadFile(argv[3])["hope_ball_flight_packetizer"]["ros__parameters"];
  auto pn = YAML::LoadFile(argv[4])["hope_planner"]["ros__parameters"];
  if (flag(pn, "ft48_v12", false)) pc.ft48_v11 = true;
  hp::EstimatorConfig ec = estimator_config(pn, "batch_estimator_window_s");
  hp::SpinEstimatorConfig sc;
  sc.window_s = val(pn, "spin_window_s", .18);
  hp::FutureContactPredictor predictor(ball, pc, hp::TableParams{}, future_config(pn));

  hp::IncomingTrajectoryConfig ic;  // as flight_packetizer_node.cpp reads it
  ic.net_x = val(pk, "net_x", 1.37);
  ic.commit_gate_x = gate;
  ic.estimator_window_s = val(pk, "flight_window_s", .18);
  ic.estimator_max_sample_gap_s = val(pk, "batch_max_sample_gap_s", 0.);
  ic.commit_delay_s = val(pk, "post_net_commit_delay_s", .05);
  ic.opponent_side_margin_m = val(pk, "incoming_opponent_side_margin_m", .05);
  ic.incoming_speed_threshold_mps = val(pk, "incoming_speed_threshold_mps", .25);
  ic.outgoing_speed_threshold_mps = val(pk, "outgoing_speed_threshold_mps", .25);
  ic.source_gap_reset_s = val(pk, "incoming_source_gap_reset_s", .25);
  ic.direction_fit_samples = std::max(3, int(val(pk, "incoming_direction_fit_samples", 4)));
  ic.direction_confirmations = std::max(1, int(val(pk, "incoming_direction_confirmations", 2)));
  ic.pre_roll_samples = std::max(6, int(val(pk, "incoming_pre_roll_samples", 24)));
  ic.adaptive.enabled = flag(pk, "adaptive_commit_enabled", true);
  ic.adaptive.policy_lead_s = lead;
  ic.adaptive.transport_budget_s = val(pk, "adaptive_transport_budget_s", .03);
  ic.adaptive.solve_budget_s = val(pk, "adaptive_solve_budget_s", .005);
  ic.adaptive.policy_tick_s = val(pk, "adaptive_policy_tick_s", .02);
  ic.adaptive.max_sample_age_s = val(pk, "adaptive_max_sample_age_s", .05);
  ic.adaptive.evaluation_period_s = val(pk, "adaptive_evaluation_period_s", .01);
  hp::CommitPredictionConfig cp;
  cp.observed_physics = ball;
  cp.future_physics = ball;
  cp.estimator = estimator_config(pk, "flight_window_s");
  cp.spin_estimator = sc;
  cp.future_contact = future_config(pk);
  cp.planner = pc;
  cp.planner.x_hit = plane;
  ic.adaptive.first_valid = stream && mode.rfind("first-valid", 0) == 0;
  ic.adaptive.stream_period_s = stream ? 0.02 : 0.0;
  if (stream || score_truth) hp::load_return_timing_yaml(argv[4], pc);
  const hp::RacketTargetPlanner racket(ball, pc, hp::TableParams{});
  if (score_truth) {
    // Isolated offline scoring process. This input cannot enter the flight packetizer.
    double state[9];
    while (std::fread(state, sizeof(double), 9, stdin) == 9) {
      hp::StrikeTarget truth;
      truth.valid = true;
      truth.ball_position = Eigen::Map<hp::Vec3>(state);
      truth.ball_velocity = Eigen::Map<hp::Vec3>(state + 3);
      truth.ball_spin_rad_s = Eigen::Map<hp::Vec3>(state + 6);
      const auto command = racket.plan(truth, pc.target_land, pc.delta_t_flight);
      const double output[] = {double(command.valid), command.velocity.x(), command.velocity.y(), command.velocity.z()};
      std::fwrite(output, sizeof(double), 4, stdout);
    }
    return 0;
  }
  using Sample = std::array<double, 4>;
  auto replay = [&](auto next_sample) {
    hp::IncomingTrajectory incoming(ic, cp);
    incoming.set_prediction_x_hit(plane);

    std::vector<double> out;
    std::uint64_t sequence = 0;
    // --events is a single persistent camera stream. NaN positions carry clock
    // ticks during occlusions. The normal per-flight archive format is unchanged.
    if (trace) std::fprintf(stderr, "time,event,epoch,revision\n");
    auto handle = [&](double now, const hp::IncomingTrajectoryUpdate& update) {
      auto event = [&](const char* kind, unsigned long long revision = 0) {
        if (trace) std::fprintf(stderr, "%.9f,%s,%llu,%llu\n", now, kind,
                                static_cast<unsigned long long>(incoming.trajectory_epoch()), revision);
      };
      if (update.source_epoch_reset) event("source_gap_or_reset");
      if (update.incoming_started) event("start");
      if (update.incoming_cancelled) event("cancel");
      if (!update.snapshot_ready) return;
      hp::BatchPhysicsEstimator est(ball, ec, sc);
      hp::SpinEstimator spin(sc);
      for (std::size_t i = 0; i < update.snapshot.sample_count; i++) {
        est.push(update.snapshot.samples[i]);
        spin.push(update.snapshot.samples[i]);
      }
      if (field_estimator && update.snapshot.carried_spin.valid && update.snapshot.carried_spin.own_bounce)
        est.set_free_flight_spin(update.snapshot.carried_spin.omega_rad_s);
      const auto state = est.estimate();
      hp::StrikeTarget strike;
      if (state.valid) {
        strike = stream ? predictor.predict(state, plane, spin.estimate(), update.snapshot.carried_spin)
                        : predictor.predict(state, plane, spin.estimate());
      }
      const double nan = std::nan("");
      const bool ok = state.valid && strike.valid;
      out.insert(out.end(), {now, double(state.sample_count), state.sample_span_s, ok ? 1. : 0.,
                             ok ? strike.strike_source_time_s : nan,
                             ok ? strike.ball_position.x() : nan, ok ? strike.ball_position.y() : nan, ok ? strike.ball_position.z() : nan,
                             ok ? strike.ball_velocity.x() : nan, ok ? strike.ball_velocity.y() : nan, ok ? strike.ball_velocity.z() : nan,
                             ok ? double(strike.predicted_bounces) : nan, update.snapshot.one_shot.net_cross_source_time_s});
      if (stream) {
        auto cmd = racket.plan(strike, pc.target_land, pc.delta_t_flight);
        if (field_spin && strike.valid) {
          const auto& snapshot = update.snapshot;
          const auto observation = hp::return_spin::observe(snapshot.samples.data(), snapshot.sample_count);
          const auto input = hp::return_spin::inputs(strike, state, predictor, snapshot.carried_spin,
                                                     observation, snapshot.latest_sample()->source_time_s);
          if (input.in_domain) {
            const auto adjusted = racket.plan(hp::return_spin::effective_target(strike, input),
                                              pc.target_land, pc.delta_t_flight);
            if (adjusted.valid) cmd = adjusted;
          }
        }
        event(cmd.valid ? "valid_packet" : "invalid_packet",
              update.snapshot.one_shot.flight_sequence >> 40);
        out.insert(out.end(), {cmd.valid ? 1. : 0., cmd.valid ? cmd.velocity.x() : nan,
                               cmd.valid ? cmd.velocity.y() : nan, cmd.valid ? cmd.velocity.z() : nan});
      }
    };
    Sample row;
    while (next_sample(row)) {
      hp::BallSample sample;
      sample.source_time_s = row[0];
      sample.source_time_ns = std::llround(row[0] * 1e9);
      sample.position = hp::Vec3(row[1], row[2], row[3]);
      if (trace) handle(row[0], incoming.poll(row[0]));
      if (sample.position.allFinite()) {
        sample.sequence = ++sequence;
        handle(row[0], incoming.observe(sample));
      }
    }
    return out;
  };
  if (batch) {
    // Fixed-length camera tracks, with a fresh packetizer and clock for each flight.
    // Output is a packet count and the 17-column packet matrix for every input flight.
    std::uint32_t header[2];
    if (std::fread(header, sizeof(*header), 2, stdin) != 2 || header[0] > 8192 ||
        header[1] > 4096 || header[1] == 0) return 3;
    std::vector<std::vector<Sample>> tracks(header[0], std::vector<Sample>(header[1]));
    for (auto& track : tracks)
      if (std::fread(track.data(), sizeof(Sample), track.size(), stdin) != track.size()) return 3;
    std::vector<std::vector<double>> results(header[0]);
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < static_cast<int>(tracks.size()); ++i) {
      std::size_t index = 0;
      results[i] = replay([&](Sample& row) {
        if (index == tracks[i].size()) return false;
        row = tracks[i][index++];
        return true;
      });
    }
    for (const auto& out : results) {
      std::uint32_t count = static_cast<std::uint32_t>(out.size() / 17);
      std::fwrite(&count, sizeof(count), 1, stdout);
      std::fwrite(out.data(), sizeof(double), out.size(), stdout);
    }
  } else {
    const auto out = replay([](Sample& row) {
      return std::fread(row.data(), sizeof(double), 4, stdin) == 4;
    });
    std::fwrite(out.data(), sizeof(double), out.size(), stdout);
  }
  return 0;
}
