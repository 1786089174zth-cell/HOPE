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

  bool enabled() const { return !nodes_.empty(); }

  int code(double y, double z, double vx, double vy, double vz) const {
    const std::array<float, 5> x = {static_cast<float>(y), static_cast<float>(z),
        static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
    int i = 0;
    while (nodes_[i].feature >= 0) {
      const auto& n = nodes_[i];
      i = x[n.feature] <= n.cut ? i+1 : n.right;
    }
    return nodes_[i].right+1;
  }

 private:
  struct Node { int feature; double cut; int right; };
  std::vector<Node> nodes_;
};

}  // namespace a3_pingpong
