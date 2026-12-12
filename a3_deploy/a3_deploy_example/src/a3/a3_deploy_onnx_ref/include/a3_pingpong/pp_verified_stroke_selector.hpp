#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace a3_pingpong {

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

  bool enabled() const { return !nodes_.empty(); }
  bool backhand_zone() const { return zone_; }

  int code(double y, double z, double vx, double vy, double vz) const {
    std::array<float, 5> x = {static_cast<float>(y), static_cast<float>(z),
        static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
    int family = leaf(x);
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
  bool zone_ = false;
  float zone_lo_ = 0.f, zone_hi_ = 0.f, zone_z_ = 0.f, zone_mirror_ = 0.f;
};

}  // namespace a3_pingpong
