#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

#include "surface_align.hpp"

namespace sa {

namespace {

using Vec6f = Eigen::Matrix<float, 6, 1>;

struct Match {
  float r = 0;  // point-to-plane residual
  Vec6f J;      // d r / d [rotation, translation]
  bool ok = false;
};

// Nearest reference point for every transformed live point, in parallel.
void associate(const Reference& ref, const Points& live, const Pose& T, float max_dist, std::vector<Match>& m) {
  const Eigen::Matrix3f R = T.linear().cast<float>();
  const Vec3 t = T.translation().cast<float>();
  const float max_d2 = max_dist * max_dist;
  tbb::parallel_for(tbb::blocked_range<size_t>(0, live.size(), 512), [&](const auto& rg) {
    for (size_t i = rg.begin(); i < rg.end(); ++i) {
      Vec3 p = R * live[i] + t;
      uint32_t idx;
      float d2;
      (void)ref.tree->knnSearch(p.data(), 1, &idx, &d2);
      m[i].ok = d2 < max_d2;
      if (!m[i].ok) continue;
      const Vec3& n = ref.normals[idx];
      m[i].r = n.dot(p - ref.pts[idx]);
      m[i].J << p.cross(n), n;
    }
  });
}

Pose exp_se3(const Vec6& x) {
  Pose d = Pose::Identity();
  double a = x.head<3>().norm();
  if (a > 0) d.linear() = Eigen::AngleAxisd(a, x.head<3>() / a).toRotationMatrix();
  d.translation() = x.tail<3>();
  return d;
}

}  // namespace

IcpResult icp(const Reference& ref, const Points& live, const Pose& init, const IcpParams& prm) {
  IcpResult res;
  res.T = init;
  if (live.size() < 20 || ref.empty()) return res;
  std::vector<Match> m(live.size());
  std::vector<float> abs_r;
  abs_r.reserve(live.size());

  for (float max_dist : prm.max_dist) {
    for (int it = 0; it < prm.max_iter; ++it) {
      associate(ref, live, res.T, max_dist, m);
      abs_r.clear();
      for (const auto& x : m)
        if (x.ok) abs_r.push_back(std::abs(x.r));
      if (abs_r.size() < 20) break;
      auto mid = abs_r.begin() + abs_r.size() / 2;
      std::nth_element(abs_r.begin(), mid, abs_r.end());
      const double c = 4.685 * std::max(1.4826 * *mid, 3e-4);  // Tukey threshold from MAD scale
      Mat6 H = Mat6::Zero();
      Vec6 g = Vec6::Zero();
      for (const auto& x : m) {
        if (!x.ok || std::abs(x.r) >= c) continue;
        double u = x.r / c, w = (1 - u * u) * (1 - u * u);
        Vec6 J = x.J.cast<double>();
        H.noalias() += w * J * J.transpose();
        g.noalias() += w * x.r * J;
      }
      H.diagonal().array() += 1e-6 * H.trace();  // damping keeps near-degenerate cases finite
      Vec6 dx = H.ldlt().solve(-g);
      // Trust region: with weak geometry a single step can jump far; never move more than
      // half the correspondence gate or ~3 degrees in one iteration.
      const double sr = dx.head<3>().norm() / 0.05, st = dx.tail<3>().norm() / (0.5 * max_dist);
      if (std::max(sr, st) > 1) dx /= std::max(sr, st);
      res.T = exp_se3(dx) * res.T;
      ++res.iters;
      if (dx.norm() < prm.eps) break;
    }
  }

  // Fit quality at the final gate.
  associate(ref, live, res.T, prm.max_dist.back(), m);
  const Eigen::Matrix3f R = res.T.linear().cast<float>();
  const Vec3 t = res.T.translation().cast<float>();
  Vec3 c = Vec3::Zero();
  double sse = 0;
  int n = 0;
  for (size_t i = 0; i < live.size(); ++i)
    if (m[i].ok) {
      c += R * live[i] + t;
      sse += double(m[i].r) * m[i].r;
      ++n;
    }
  res.inlier_ratio = double(n) / live.size();
  if (n < 6) return res;
  res.rmse = std::sqrt(sse / n);
  c /= float(n);

  // Degeneracy: eigenvalues of the Hessian with rotations taken about the cloud centre
  // and scaled by the cloud radius, so all six directions are comparable.
  double L2 = 0;
  for (size_t i = 0; i < live.size(); ++i)
    if (m[i].ok) L2 += (R * live[i] + t - c).squaredNorm();
  const double L = std::sqrt(L2 / n);
  Mat6 Hn = Mat6::Zero();
  for (size_t i = 0; i < live.size(); ++i) {
    if (!m[i].ok) continue;
    Eigen::Vector3d p = (R * live[i] + t - c).cast<double>();
    Eigen::Vector3d nrm = m[i].J.tail<3>().cast<double>();
    Vec6 J;
    J << p.cross(nrm) / L, nrm;
    Hn.noalias() += J * J.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Mat6> es(Hn / n);
  res.cond = std::max(0.0, es.eigenvalues()(0)) / es.eigenvalues()(5);
  res.weak_dir = es.eigenvectors().col(0);
  return res;
}

double mean_signed_distance(const Reference& ref, const Points& live, const Pose& T, float max_dist) {
  if (ref.empty() || live.empty()) return std::nan("");
  std::vector<Match> m(live.size());
  associate(ref, live, T, max_dist, m);
  double s = 0;
  int n = 0;
  for (const auto& x : m)
    if (x.ok) s += x.r, ++n;
  return n ? s / n : std::nan("");
}

}  // namespace sa
