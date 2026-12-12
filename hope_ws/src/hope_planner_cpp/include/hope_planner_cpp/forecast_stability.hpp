#pragma once

#include <cmath>
#include <cstdint>

namespace hope_planner_cpp {

// Track the published forecasts only. The receiver recomputes this test on
// its own accepted subsequence so a dropped revision cannot certify a pair.
struct ForecastStability {
  std::uint64_t flight = 0, revision = 0;
  double time = 0., strike = 0., y = 0., z = 0.;
  bool valid = false;

  bool observe(bool ok, std::uint64_t id, std::uint64_t rev, double stamp,
               double deadline, double lateral, double height) noexcept {
    ok = ok && std::isfinite(stamp) && std::isfinite(deadline) &&
         std::isfinite(lateral) && std::isfinite(height) && deadline > stamp;
    const bool stable = ok && valid && id == flight && rev == revision+1 &&
        stamp > time && stamp-time <= .060+1e-9 && std::abs(deadline-strike) <= .020+1e-9 &&
        std::hypot(lateral-y, height-z) <= .030+1e-12;
    *this = {id, rev, stamp, deadline, lateral, height, ok};
    return stable;
  }
};

}  // namespace hope_planner_cpp
