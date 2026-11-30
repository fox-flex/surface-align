// surface-align: real-time surface-based 6-DoF alignment and drift monitoring.
#pragma once
#include <Eigen/Geometry>
#include <memory>
#include <nanoflann.hpp>
#include <string>
#include <vector>

namespace sa {

using Vec3 = Eigen::Vector3f;
using Points = std::vector<Vec3>;
using Pose = Eigen::Isometry3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

// ---------- setup and data ----------

struct Intrinsics {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double depth_scale = 0.001;  // metres per depth unit
};

struct Box {
  Vec3 lo = Vec3::Constant(-1e9f), hi = Vec3::Constant(1e9f);
  bool set = false;
  bool contains(const Vec3& p) const { return (p.array() >= lo.array()).all() && (p.array() <= hi.array()).all(); }
};

struct Setup {
  Intrinsics cam;
  Pose T_table_cam = Pose::Identity();  // camera pose in the table frame
  Eigen::Vector3d isocenter = Eigen::Vector3d::Zero();
  bool has_isocenter = false;
  Box roi, bg_roi, breath_roi;
  float max_depth = 3.0f;
  float voxel = 0.004f;      // live cloud voxel size, m
  float ref_voxel = 0.002f;  // reference voxel size, m
  int ref_frames = 10;       // frames averaged into the reference
  std::vector<float> icp_gates = {0.02f, 0.008f, 0.004f};  // ICP correspondence gates, m
  double tol_mm = 3.0, tol_deg = 1.0;  // alignment tolerance
  int hold_frames = 5;                 // consecutive frames before HOLD / release
  double min_inliers = 0.6, max_rmse_mm = 4.0, min_cond = 2e-3;  // quality gate
  double bg_tol_mm = 1.5, bg_tol_deg = 0.3;  // camera-moved check
};

Setup load_setup(const std::string& path);

struct FrameRef {
  double t;
  std::string path;
};
std::vector<FrameRef> load_depth_list(const std::string& seq_dir);

struct Depth {  // 16-bit depth image, 0 = no measurement
  int width = 0, height = 0;
  std::vector<uint16_t> data;
  uint16_t at(int u, int v) const { return data[size_t(v) * width + u]; }
};
Depth read_depth(const std::string& png_path);  // 16-bit PNG (8-bit is expanded)

// Depth image -> points in the frame given by T (camera pose in that frame).
Points deproject(const Depth& depth, const Intrinsics& K, const Pose& T, float max_depth);

// ---------- point clouds ----------

Points crop(const Points& pts, const Box& keep, const Box* drop = nullptr);
Points voxel_down(const Points& pts, float voxel);
Points estimate_normals(const Points& pts, const Vec3& viewpoint, int k = 16);
Vec3 centroid(const Points& pts);

struct CloudAdaptor {
  const Points* p = nullptr;
  size_t kdtree_get_point_count() const { return p->size(); }
  float kdtree_get_pt(size_t i, size_t d) const { return (*p)[i][d]; }
  template <class B> bool kdtree_get_bbox(B&) const { return false; }
};
using KDTree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, CloudAdaptor>, CloudAdaptor, 3, uint32_t>;

// Reference surface: points + outward normals + search tree. Built once.
struct Reference {
  Points pts, normals;
  CloudAdaptor adaptor;
  std::unique_ptr<KDTree> tree;
  Reference() = default;
  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;
  void build(Points p, Points n);
  bool empty() const { return pts.empty(); }
};

// ---------- registration ----------

struct IcpParams {
  std::vector<float> max_dist = {0.02f, 0.008f, 0.004f};  // coarse-to-fine correspondence gates, m
  int max_iter = 30;
  double eps = 1e-5;  // stop when the update is below ~0.01 mm / 0.0006 deg
};

struct IcpResult {
  Pose T = Pose::Identity();  // maps live points onto the reference
  double inlier_ratio = 0, rmse = 0;  // rmse of point-to-plane residuals, m
  double cond = 0;  // smallest / largest eigenvalue of the normalised Hessian (0 = unconstrained)
  Vec6 weak_dir = Vec6::Zero();  // least-constrained direction [rx ry rz tx ty tz]
  int iters = 0;
};

// Robust point-to-plane ICP (Tukey weights, scale from MAD), warm-started from init.
IcpResult icp(const Reference& ref, const Points& live, const Pose& init, const IcpParams& p = {});

// Global registration: FPFH features + RANSAC (PCL). Returns live -> reference.
// viewpoint = camera position, used to orient the live normals.
Pose coarse_align(const Reference& ref, const Points& live, const Vec3& viewpoint, float voxel = 0.005f);

// Mean signed distance (m) of live points to the reference surface along its normals.
double mean_signed_distance(const Reference& ref, const Points& live, const Pose& T, float max_dist = 0.02f);

// ---------- monitoring ----------

// Displacement of the object, as translation at the isocenter and rotations about it.
struct Offset {
  Eigen::Vector3d t_mm = Eigen::Vector3d::Zero();
  Eigen::Vector3d r_deg = Eigen::Vector3d::Zero();  // rotations about x, y, z (R = Rz*Ry*Rx)
};
Offset offset_about(const Pose& M, const Eigen::Vector3d& c);

enum class State { OK, HOLD, UNCERTAIN, CAMERA_MOVED };
const char* to_string(State s);

struct Monitor {
  Setup s;
  int out_run = 0, in_run = 0;
  bool holding = false, camera_moved = false;
  explicit Monitor(Setup setup) : s(std::move(setup)) {}
  State update(const Offset& off, const IcpResult& fit, const Offset* bg = nullptr);
};

}  // namespace sa
