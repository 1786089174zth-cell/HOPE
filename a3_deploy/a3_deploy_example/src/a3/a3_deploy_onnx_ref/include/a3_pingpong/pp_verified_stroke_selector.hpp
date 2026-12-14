#pragma once

#include <algorithm>
#include <array>
#include <initializer_list>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace a3_pingpong {

inline bool v11_revision_allowed(double current, double proposed, bool paired_opposite) {
  return std::isfinite(current) && current >= .04 - 1e-8 &&
         std::isfinite(proposed) && proposed > 0. &&
         (paired_opposite ? proposed >= .04 : std::abs(proposed - current) <= .060 + 1e-9);
}

// Preorder tree fitted on public commands. Leaves contain zero-based stroke families.
class VerifiedStrokeSelector {
 public:
  template <typename Values>
  void load(const Values& flat) {
    if (flat.size() == 0 || flat.size() % 3) throw std::invalid_argument("Invalid stroke tree size");
    const int count = static_cast<int>(flat.size() / 3);
    std::vector<Node> nodes;
    nodes.reserve(count);
    for (int i = 0; i < count; ++i) {
      const double feature = flat[3*i], cut = flat[3*i+1], right = flat[3*i+2];
      if (!std::isfinite(cut) || !(feature >= -1 && feature <= 4 && feature == std::floor(feature)) ||
          !(right >= 0 && right == std::floor(right)) ||
          (feature == -1 ? right >= 6 : !(right > i+1 && right < count)))
        throw std::invalid_argument("Invalid stroke tree node");
      nodes.push_back({static_cast<int>(feature), cut, static_cast<int>(right)});
    }
    nodes_.swap(nodes);
  }

  // (y_lo, y_hi, z_min): the tree's forehands there become the tree's choice at y mirrored about y_hi,
  // or the stand backhand. Mirrors StrokeSelector.predict in training, in float32.
  template <typename Values>
  void load_backhand_zone(const Values& zone) {
    if (zone.size() != 3 || !std::isfinite(zone[0]) || !std::isfinite(zone[1]) ||
        !std::isfinite(zone[2]) || !(zone[0] < zone[1]))
      throw std::invalid_argument("Invalid forced-backhand zone");
    zone_ = true;
    zone_lo_ = static_cast<float>(zone[0]);
    zone_hi_ = static_cast<float>(zone[1]);
    zone_z_ = static_cast<float>(zone[2]);
    zone_mirror_ = static_cast<float>(2.0 * zone[1]);
  }

  void set_adaptive(bool active) { adaptive_ = active; }
  void set_reachable(bool active) { reachable_ = active; }
  template <typename Values>
  void load_v11(const Values& keys) {
    if (keys.size() != 22) throw std::invalid_argument("Invalid V11 cell count");
    std::vector<int> cells;
    for (int k = 0; k < keys.size(); ++k) {
      const double key = keys[k];
      if (!(key >= 0 && key < 4032 && key == std::floor(key)) ||
          (!cells.empty() && key <= cells.back()))
        throw std::invalid_argument("Invalid V11 cell");
      cells.push_back(static_cast<int>(key));
    }
    low_.swap(cells);
  }
  bool adaptive() const { return adaptive_; }
  bool enabled() const { return !nodes_.empty(); }
  bool backhand_zone() const { return zone_; }

  int code(double y, double z, double vx, double vy, double vz) const {
    std::array<float, 5> x = {static_cast<float>(y), static_cast<float>(z),
        static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
    int family = leaf(x);
    if (!low_.empty() && (family == 0 || family == 2)) {
      // Match ft48_v11.low_cells exactly, including equality at float32 edges.
      int key = 0;
      auto append = [&](float value, std::initializer_list<float> edges) {
        const auto bucket = std::upper_bound(edges.begin(), edges.end(), value) - edges.begin();
        key = key * (1 + static_cast<int>(edges.size())) + static_cast<int>(bucket);
      };
      append(x[0], {-.575f, -.500f, -.425f});
      append(x[1], {.79f, .87f, .95f});
      append(x[2], {.5f, 1.1f, 1.7f, 2.3f, 2.9f});
      append(x[3], {-.40f, 0.f, .40f, .80f, 1.20f});
      append(x[4], {-.5f, 0.f, .5f, 1.f, 1.5f, 2.f});
      if (std::binary_search(low_.begin(), low_.end(), key)) return 2;
    }
    if (adaptive_ && !reachable_) {
      if (x[0] >= -.475f && x[0] < -.075f && x[1] >= 1.15f && family % 2 == 0) return 2;
      if (x[0] >= -.575f && x[0] < -.375f && x[1] < 1.15f && family % 2 == 1) return 1;
    }
    if (zone_ && family % 2 == 0 && x[0] >= zone_lo_ && x[0] <= zone_hi_ && x[1] >= zone_z_) {
      x[0] = zone_mirror_ - x[0];
      family = leaf(x);
      if (family % 2 == 0) family = 1;
    }
    return family+1;
  }

 private:
  int leaf(const std::array<float, 5>& x) const {
    int i = 0;
    while (nodes_[i].feature >= 0) {
      const auto& n = nodes_[i];
      i = x[n.feature] <= n.cut ? i+1 : n.right;
    }
    return nodes_[i].right;
  }

  struct Node { int feature; double cut; int right; };
  std::vector<Node> nodes_;
  std::vector<int> low_;
  bool adaptive_ = false, reachable_ = false;
  bool zone_ = false;
  float zone_lo_ = 0.f, zone_hi_ = 0.f, zone_z_ = 0.f, zone_mirror_ = 0.f;
};

// Per-flight state, mirrored by causal_stream.timeline. Codes are one based.
// Filter only the provisional stroke. Position, speed and time still follow fresh packets.
struct StrokeVote {
  int raw = 0, count = 0;
  double deadline = 0.;
  bool coherent = false, previous_valid = false;
  unsigned long long revision = 0;
  double source = 0., y = 0., z = 0., arm_start = 0.;

  // The band surrounds the local decision boundary, including changes in height.
  template<class Route>
  static bool clears_band(int code, double lateral, double height, double width, Route route) {
    return route(lateral-width, height)%2 == code%2 && route(lateral+width, height)%2 == code%2 &&
           route(lateral, height-width)%2 == code%2 && route(lateral, height+width)%2 == code%2;
  }

  int update(int next, int current, double lead, double lateral, double height,
             unsigned long long rev, double stamp, bool smooth = false,
             bool clears_narrow = true, bool clears_wide = true, bool reachable = false,
             double strike = 0., bool loaded = false, bool invalid_after = false) {
    coherent = previous_valid && !invalid_after && rev == revision+1 && stamp > source &&
               stamp-source <= .060+1e-9 && std::hypot(lateral-y, height-z) <= .030+1e-12 &&
               std::abs(strike-deadline) <= .020+1e-9;
    previous_valid = !invalid_after;
    deadline = strike;
    if ((!current || (reachable && current != next)) && lead <= .30 + 1e-8) {
      if (next == 4 && lateral >= -.475 && lateral <= .10) next = 2;
      if (next == 5 && lateral >= -.575 && lateral <= -.275) next = 1;
    }
    const bool repeat = next == raw && rev == revision + 1 &&
                        stamp > source && stamp - source <= .060 + 1e-9;
    count = repeat && (!reachable || coherent) ? count + 1 : 1;
    if (reachable && invalid_after) count = 0;
    const bool near = std::hypot(lateral-y, height-z) < .05;
    raw = next;
    revision = rev;
    source = stamp;
    y = lateral;
    z = height;
    const bool deep = smooth && current && ((reachable && loaded) || stamp-arm_start >= .10-1e-9);
    if (smooth && current && current%2 != next%2 && !(deep ? clears_wide : clears_narrow)) count = 0;
    if (current && current != next && count < (near ? 3 : 2) + int(deep)) return current;
    if (smooth && next != current) arm_start = stamp + (!reachable && lead > .60 ? lead-.60 : 0.);
    return next;
  }
};

}  // namespace a3_pingpong
