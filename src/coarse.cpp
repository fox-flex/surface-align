// Global registration: FPFH features (Rusu et al. 2009) + RANSAC over mutual feature matches.
#include <tbb/parallel_for.h>

#include <array>
#include <cmath>
#include <random>

#include "surface_align.hpp"

namespace sa {

namespace {

constexpr int kBins = 11, kDim = 3 * kBins;
using Feature = std::array<float, kDim>;

struct FeatAdaptor {
  const std::vector<Feature>* f;
  size_t kdtree_get_point_count() const { return f->size(); }
  float kdtree_get_pt(size_t i, size_t d) const { return (*f)[i][d]; }
  template <class B> bool kdtree_get_bbox(B&) const { return false; }
};
using FeatTree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, FeatAdaptor>, FeatAdaptor, kDim, uint32_t>;

// Darboux-frame angles between two oriented points (same convention as PCL).
void pair_features(Vec3 p1, Vec3 n1, Vec3 p2, Vec3 n2, float& f1, float& f2, float& f3) {
  Vec3 dp = p2 - p1;
  float d = dp.norm();
  f1 = f2 = f3 = 0;
  if (d == 0) return;
  float a1 = n1.dot(dp) / d, a2 = n2.dot(dp) / d;
  if (std::acos(std::abs(a1)) > std::acos(std::abs(a2))) {
    std::swap(n1, n2);
    dp = -dp;
    f3 = -a2;
  } else {
    f3 = a1;
  }
  Vec3 v = dp.cross(n1);
  float vn = v.norm();
  if (vn == 0) return;
  v /= vn;
  Vec3 w = n1.cross(v);
  f2 = v.dot(n2);
  f1 = std::atan2(w.dot(n2), n1.dot(n2));
}

std::vector<Feature> fpfh(const Points& p, const Points& n, float radius) {
  CloudAdaptor ad{&p};
  KDTree tree(3, ad, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  tree.buildIndex();
  std::vector<std::vector<nanoflann::ResultItem<uint32_t, float>>> nb(p.size());
  std::vector<Feature> spfh(p.size());
  auto bin = [](float x, float lo, float hi) { return std::clamp(int(kBins * (x - lo) / (hi - lo)), 0, kBins - 1); };
  tbb::parallel_for(size_t(0), p.size(), [&](size_t i) {
    (void)tree.radiusSearch(p[i].data(), radius * radius, nb[i]);
    Feature h{};
    const float inc = 100.0f / std::max<size_t>(1, nb[i].size() - 1);
    for (const auto& m : nb[i]) {
      if (m.first == i) continue;
      float f1, f2, f3;
      pair_features(p[i], n[i], p[m.first], n[m.first], f1, f2, f3);
      h[bin(f1, -float(M_PI), float(M_PI))] += inc;
      h[kBins + bin(f2, -1, 1)] += inc;
      h[2 * kBins + bin(f3, -1, 1)] += inc;
    }
    spfh[i] = h;
  });
  std::vector<Feature> out(p.size());
  tbb::parallel_for(size_t(0), p.size(), [&](size_t i) {
    Feature f = spfh[i];
    float wsum = 0;
    Feature acc{};
    for (const auto& m : nb[i]) {
      if (m.first == i || m.second == 0) continue;
      float w = 1.0f / std::sqrt(m.second);
      wsum += w;
      for (int k = 0; k < kDim; ++k) acc[k] += w * spfh[m.first][k];
    }
    if (wsum > 0)
      for (int k = 0; k < kDim; ++k) f[k] += acc[k] / wsum;
    out[i] = f;
  });
  return out;
}

std::vector<uint32_t> nearest(const std::vector<Feature>& from, const std::vector<Feature>& to) {
  FeatAdaptor ad{&to};
  FeatTree tree(kDim, ad, nanoflann::KDTreeSingleIndexAdaptorParams(15));
  tree.buildIndex();
  std::vector<uint32_t> nn(from.size());
  tbb::parallel_for(size_t(0), from.size(), [&](size_t i) {
    float d2;
    (void)tree.knnSearch(from[i].data(), 1, &nn[i], &d2);
  });
  return nn;
}

Pose kabsch(const std::vector<Vec3>& src, const std::vector<Vec3>& dst) {
  Eigen::Matrix3Xd a(3, src.size()), b(3, dst.size());
  for (size_t i = 0; i < src.size(); ++i) a.col(i) = src[i].cast<double>(), b.col(i) = dst[i].cast<double>();
  Pose T;
  T.matrix() = Eigen::umeyama(a, b, false);
  return T;
}

}  // namespace

Pose coarse_align(const Reference& ref, const Points& live, const Vec3& viewpoint, float voxel) {
  // Downsample the reference and reuse its normals (nearest original point).
  Points rp = voxel_down(ref.pts, voxel), rn(rp.size());
  for (size_t i = 0; i < rp.size(); ++i) {
    uint32_t idx;
    float d2;
    (void)ref.tree->knnSearch(rp[i].data(), 1, &idx, &d2);
    rn[i] = ref.normals[idx];
  }
  Points lp = voxel_down(live, voxel);
  Points ln = estimate_normals(lp, viewpoint);
  if (rp.size() < 10 || lp.size() < 10) return Pose::Identity();
  const auto fr = fpfh(rp, rn, 5 * voxel), fl = fpfh(lp, ln, 5 * voxel);

  // Mutual nearest neighbours in feature space.
  const auto l2r = nearest(fl, fr), r2l = nearest(fr, fl);
  std::vector<std::pair<uint32_t, uint32_t>> corr;  // (live, ref)
  for (uint32_t i = 0; i < l2r.size(); ++i)
    if (r2l[l2r[i]] == i) corr.emplace_back(i, l2r[i]);
  if (corr.size() < 30)
    for (uint32_t i = 0; i < l2r.size(); ++i) corr.emplace_back(i, l2r[i]);

  // RANSAC: 3 matches -> rigid transform, reject early if edge lengths disagree,
  // score by how many matches land within 2 voxels.
  std::mt19937 rng(1);
  std::uniform_int_distribution<size_t> pick(0, corr.size() - 1);
  const float thr2 = (2 * voxel) * (2 * voxel);
  size_t best = 0;
  Pose best_T = Pose::Identity();
  for (int it = 0; it < 100000; ++it) {
    size_t s[3] = {pick(rng), pick(rng), pick(rng)};
    std::vector<Vec3> a, b;
    bool ok = true;
    for (int k = 0; k < 3; ++k) a.push_back(lp[corr[s[k]].first]), b.push_back(rp[corr[s[k]].second]);
    for (int k = 0; k < 3 && ok; ++k) {
      float la = (a[k] - a[(k + 1) % 3]).norm(), lb = (b[k] - b[(k + 1) % 3]).norm();
      ok = la > 2 * voxel && std::abs(la - lb) < 0.1f * std::max(la, lb);
    }
    if (!ok) continue;
    const Pose T = kabsch(a, b);
    size_t inl = 0;
    for (const auto& [l, r] : corr) inl += ((T * lp[l].cast<double>()).cast<float>() - rp[r]).squaredNorm() < thr2;
    if (inl > best) best = inl, best_T = T;
  }
  // Refit on all inliers of the best hypothesis.
  std::vector<Vec3> a, b;
  for (const auto& [l, r] : corr)
    if (((best_T * lp[l].cast<double>()).cast<float>() - rp[r]).squaredNorm() < thr2) a.push_back(lp[l]), b.push_back(rp[r]);
  return a.size() >= 3 ? kabsch(a, b) : best_T;
}

}  // namespace sa
