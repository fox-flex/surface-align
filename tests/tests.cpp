#include <gtest/gtest.h>

#include <random>

#include "surface_align.hpp"

using namespace sa;

namespace {

// Smooth bumpy patch (well constrained in all 6 directions), normals facing +z.
void bumpy(Points& p, Points& n, float step = 0.002f) {
  for (float x = -0.15f; x <= 0.15f; x += step)
    for (float y = -0.12f; y <= 0.12f; y += step) {
      auto f = [](float x, float y) { return 0.04f * std::sin(14 * x) * std::cos(11 * y) + 0.6f * x * x + 0.03f * std::exp(-((x - 0.05f) * (x - 0.05f) + y * y) / 0.002f); };
      const float h = 1e-4f;
      p.emplace_back(x, y, f(x, y));
      n.push_back(Vec3(-(f(x + h, y) - f(x - h, y)) / (2 * h), -(f(x, y + h) - f(x, y - h)) / (2 * h), 1).normalized());
    }
}

// Upper half of a long cylinder along y: rotation about y and sliding along y are unobservable.
void cylinder(Points& p, Points& n) {
  for (float y = -0.3f; y <= 0.3f; y += 0.003f)
    for (float a = 0.1f; a < 3.04f; a += 0.02f) {
      Vec3 d(std::cos(a), 0, std::sin(a));
      p.push_back(Vec3(0, y, 0) + 0.1f * d);
      n.push_back(d);
    }
}

Pose make_pose(double deg, Eigen::Vector3d axis, Eigen::Vector3d t_mm) {
  Pose M = Pose::Identity();
  M.linear() = Eigen::AngleAxisd(deg * M_PI / 180, axis.normalized()).toRotationMatrix();
  M.translation() = t_mm / 1000;
  return M;
}

Points transform(const Points& p, const Pose& M, size_t stride = 1) {
  Points out;
  for (size_t i = 0; i < p.size(); i += stride) out.push_back((M * p[i].cast<double>()).cast<float>());
  return out;
}

double t_err_mm(const Pose& A, const Pose& B) { return (A.translation() - B.translation()).norm() * 1000; }
double r_err_deg(const Pose& A, const Pose& B) {
  return Eigen::AngleAxisd(A.linear().transpose() * B.linear()).angle() * 180 / M_PI;
}

}  // namespace

TEST(Icp, RecoversKnownOffset) {
  Points p, n;
  bumpy(p, n);
  Reference ref;
  ref.build(p, n);
  const Pose M = make_pose(2.0, {0.3, -0.5, 1}, {3, -2, 4});  // object moved by M
  const IcpResult r = icp(ref, transform(p, M, 3), Pose::Identity());
  EXPECT_LT(t_err_mm(r.T, M.inverse()), 0.05);
  EXPECT_LT(r_err_deg(r.T, M.inverse()), 0.01);
  EXPECT_GT(r.inlier_ratio, 0.95);
}

TEST(Icp, RobustToNoiseAndOutliers) {
  Points p, n;
  bumpy(p, n);
  Reference ref;
  ref.build(p, n);
  const Pose M = make_pose(1.5, {1, 0.2, 0}, {-4, 1, 2});
  Points live = transform(p, M, 2);
  std::mt19937 rng(1);
  std::normal_distribution<float> noise(0, 0.001f);
  std::uniform_real_distribution<float> u(-0.15f, 0.15f);
  for (auto& q : live) q += Vec3(noise(rng), noise(rng), noise(rng));
  for (size_t i = 0; i < live.size() / 10; ++i) live.emplace_back(u(rng), u(rng), 0.05f + u(rng));  // clutter
  const IcpResult r = icp(ref, live, Pose::Identity());
  EXPECT_LT(t_err_mm(r.T, M.inverse()), 0.3);
  EXPECT_LT(r_err_deg(r.T, M.inverse()), 0.1);
}

TEST(Icp, FlagsDegenerateGeometry) {
  Points p, n, q, m;
  bumpy(p, n);
  cylinder(q, m);
  Reference good, bad;
  good.build(p, n);
  bad.build(q, m);
  const IcpResult rg = icp(good, transform(p, Pose::Identity(), 2), Pose::Identity());
  const IcpResult rb = icp(bad, transform(q, Pose::Identity(), 2), Pose::Identity());
  const sa::Setup s;
  EXPECT_GT(rg.cond, s.min_cond);
  EXPECT_LT(rb.cond, s.min_cond);
  // Weakest direction: mostly rotation about y / sliding along y. Rotations are taken about
  // the cloud centre (above the cylinder axis), so rolling also shows up as a small x/z shift.
  EXPECT_GT(std::hypot(rb.weak_dir(1), rb.weak_dir(4)), 0.9);
}

TEST(Monitor, OffsetAboutIsocenter) {
  const Eigen::Vector3d c(0.1, 0.2, 0.3);
  Pose M = Pose::Identity();
  M.linear() = Eigen::AngleAxisd(5 * M_PI / 180, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  M.translation() = c - M.linear() * c + Eigen::Vector3d(0.002, 0, 0);  // rotate about c, then 2 mm in x
  const Offset o = offset_about(M, c);
  EXPECT_NEAR(o.t_mm.x(), 2.0, 1e-9);
  EXPECT_NEAR(o.t_mm.tail<2>().norm(), 0.0, 1e-9);
  EXPECT_NEAR(o.r_deg.z(), 5.0, 1e-9);
}

TEST(Monitor, StateMachine) {
  sa::Setup s;
  s.hold_frames = 3;
  Monitor mon(s);
  IcpResult good;
  good.inlier_ratio = 0.9, good.rmse = 0.001, good.cond = 0.1;
  auto at = [](double mm) { Offset o; o.t_mm.x() = mm; return o; };
  EXPECT_EQ(mon.update(at(1), good), State::OK);
  EXPECT_EQ(mon.update(at(5), good), State::OK);  // one frame out: not yet
  EXPECT_EQ(mon.update(at(5), good), State::OK);
  EXPECT_EQ(mon.update(at(5), good), State::HOLD);
  EXPECT_EQ(mon.update(at(2.7), good), State::HOLD);  // inside tolerance but not below 80 %: stay
  for (int i = 0; i < 2; ++i) EXPECT_EQ(mon.update(at(1), good), State::HOLD);
  EXPECT_EQ(mon.update(at(1), good), State::OK);
  IcpResult bad = good;
  bad.cond = 1e-4;
  EXPECT_EQ(mon.update(at(0), bad), State::UNCERTAIN);
  Offset bg = at(3);  // background moved by 3 mm: camera was bumped
  EXPECT_EQ(mon.update(at(0), good, &bg), State::CAMERA_MOVED);
  Offset still;
  EXPECT_EQ(mon.update(at(0), good, &still), State::CAMERA_MOVED);  // sticky
}

TEST(Cloud, VoxelAndDeproject) {
  Points p = {{0.0001f, 0.0001f, 0}, {0.0003f, 0.0003f, 0}, {0.01f, 0, 0}};
  EXPECT_EQ(voxel_down(p, 0.001f).size(), 2u);
  Depth d{3, 3, std::vector<uint16_t>(9, 0)};
  d.data[4] = 1000;
  Intrinsics K{100, 100, 1, 1, 0.001};
  Points q = deproject(d, K, Pose::Identity(), 3.0f);
  ASSERT_EQ(q.size(), 1u);
  EXPECT_NEAR((q[0] - Vec3(0, 0, 1)).norm(), 0, 1e-6);
}
