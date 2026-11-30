#include <cmath>

#include "surface_align.hpp"

namespace sa {

Offset offset_about(const Pose& M, const Eigen::Vector3d& c) {
  const Eigen::Matrix3d R = M.linear();
  Offset o;
  o.t_mm = (M * c - c) * 1000.0;
  const double k = 180.0 / M_PI;
  o.r_deg = {std::atan2(R(2, 1), R(2, 2)) * k, std::asin(std::clamp(-R(2, 0), -1.0, 1.0)) * k,
             std::atan2(R(1, 0), R(0, 0)) * k};
  return o;
}

const char* to_string(State s) {
  switch (s) {
    case State::OK: return "OK";
    case State::HOLD: return "HOLD";
    case State::UNCERTAIN: return "UNCERTAIN";
    case State::CAMERA_MOVED: return "CAMERA_MOVED";
  }
  return "?";
}

State Monitor::update(const Offset& off, const IcpResult& fit, const Offset* bg) {
  if (bg && (bg->t_mm.norm() > s.bg_tol_mm || bg->r_deg.cwiseAbs().maxCoeff() > s.bg_tol_deg))
    camera_moved = true;  // sticky: needs a new calibration
  if (camera_moved) return State::CAMERA_MOVED;

  if (fit.inlier_ratio < s.min_inliers || fit.rmse * 1000 > s.max_rmse_mm || fit.cond < s.min_cond) {
    out_run = in_run = 0;
    return State::UNCERTAIN;
  }
  const double t = off.t_mm.norm(), r = off.r_deg.cwiseAbs().maxCoeff();
  out_run = (t > s.tol_mm || r > s.tol_deg) ? out_run + 1 : 0;
  in_run = (t < 0.8 * s.tol_mm && r < 0.8 * s.tol_deg) ? in_run + 1 : 0;  // hysteresis
  if (out_run >= s.hold_frames) holding = true;
  if (in_run >= s.hold_frames) holding = false;
  return holding ? State::HOLD : State::OK;
}

}  // namespace sa
