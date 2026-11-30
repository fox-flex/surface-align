#include <tbb/parallel_for.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <unordered_map>

#include "surface_align.hpp"

namespace sa {

Points crop(const Points& pts, const Box& keep, const Box* drop) {
  Points out;
  out.reserve(pts.size());
  for (const auto& p : pts)
    if (keep.contains(p) && !(drop && drop->set && drop->contains(p))) out.push_back(p);
  return out;
}

Points voxel_down(const Points& pts, float voxel) {
  struct Acc { Vec3 sum = Vec3::Zero(); int n = 0; };
  std::unordered_map<uint64_t, Acc> grid;
  grid.reserve(pts.size() / 4);
  const float inv = 1.0f / voxel;
  for (const auto& p : pts) {
    auto key = [&](int i) { return uint64_t(int64_t(std::floor(p[i] * inv)) + (1 << 20)) & 0x1FFFFF; };
    auto& a = grid[key(0) | key(1) << 21 | key(2) << 42];
    a.sum += p;
    ++a.n;
  }
  Points out;
  out.reserve(grid.size());
  for (const auto& [k, a] : grid) out.push_back(a.sum / float(a.n));
  return out;
}

Vec3 centroid(const Points& pts) {
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  for (const auto& p : pts) c += p.cast<double>();
  return (c / double(std::max<size_t>(1, pts.size()))).cast<float>();
}

Points estimate_normals(const Points& pts, const Vec3& viewpoint, int k) {
  CloudAdaptor ad{&pts};
  KDTree tree(3, ad, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  tree.buildIndex();
  Points normals(pts.size(), Vec3::UnitZ());
  tbb::parallel_for(size_t(0), pts.size(), [&](size_t i) {
    std::vector<uint32_t> idx(k);
    std::vector<float> d2(k);
    size_t n = tree.knnSearch(pts[i].data(), k, idx.data(), d2.data());
    if (n < 3) return;
    Vec3 mean = Vec3::Zero();
    for (size_t j = 0; j < n; ++j) mean += pts[idx[j]];
    mean /= float(n);
    Eigen::Matrix3f C = Eigen::Matrix3f::Zero();
    for (size_t j = 0; j < n; ++j) {
      Vec3 d = pts[idx[j]] - mean;
      C += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> es(C);
    Vec3 nrm = es.eigenvectors().col(0);  // smallest eigenvalue
    if (nrm.dot(viewpoint - pts[i]) < 0) nrm = -nrm;
    normals[i] = nrm;
  });
  return normals;
}

void Reference::build(Points p, Points n) {
  pts = std::move(p);
  normals = std::move(n);
  adaptor.p = &pts;
  tree = std::make_unique<KDTree>(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  tree->buildIndex();
}

}  // namespace sa
