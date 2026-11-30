#include <fstream>
#include <nlohmann/json.hpp>
#include <png.h>

#include <cstdio>
#include <sstream>
#include <stdexcept>

#include "surface_align.hpp"

namespace sa {

static Box read_box(const nlohmann::json& j, const std::string& name) {
  Box b;
  if (j.contains(name + "_min")) {
    for (int i = 0; i < 3; ++i) {
      b.lo[i] = j[name + "_min"][i].get<float>();
      b.hi[i] = j[name + "_max"][i].get<float>();
    }
    b.set = true;
  }
  return b;
}

Setup load_setup(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  auto j = nlohmann::json::parse(f);
  Setup s;
  s.cam = {j["fx"].get<double>(), j["fy"].get<double>(), j["cx"].get<double>(), j["cy"].get<double>(),
           j["depth_scale"].get<double>()};
  if (j.contains("T_table_cam"))
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) s.T_table_cam.matrix()(r, c) = j["T_table_cam"][r][c].get<double>();
  if (j.contains("isocenter")) {
    for (int i = 0; i < 3; ++i) s.isocenter[i] = j["isocenter"][i].get<double>();
    s.has_isocenter = true;
  }
  s.roi = read_box(j, "roi");
  s.bg_roi = read_box(j, "bg_roi");
  s.breath_roi = read_box(j, "breath_roi");
  auto opt = [&](const char* k, auto& v) { if (j.contains(k)) v = j[k].get<std::decay_t<decltype(v)>>(); };
  opt("max_depth", s.max_depth);
  opt("voxel", s.voxel);
  opt("ref_voxel", s.ref_voxel);
  opt("ref_frames", s.ref_frames);
  opt("icp_gates", s.icp_gates);
  opt("tol_mm", s.tol_mm);
  opt("tol_deg", s.tol_deg);
  opt("hold_frames", s.hold_frames);
  opt("min_inliers", s.min_inliers);
  opt("max_rmse_mm", s.max_rmse_mm);
  opt("min_cond", s.min_cond);
  opt("bg_tol_mm", s.bg_tol_mm);
  opt("bg_tol_deg", s.bg_tol_deg);
  return s;
}

std::vector<FrameRef> load_depth_list(const std::string& seq_dir) {
  std::ifstream f(seq_dir + "/depth.txt");
  if (!f) throw std::runtime_error("cannot open " + seq_dir + "/depth.txt");
  std::vector<FrameRef> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    FrameRef r;
    ss >> r.t >> r.path;
    r.path = seq_dir + "/" + r.path;
    out.push_back(r);
  }
  return out;
}

Depth read_depth(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("cannot open " + path);
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    throw std::runtime_error("bad png " + path);
  }
  png_init_io(png, fp);
  png_read_info(png, info);
  if (png_get_channels(png, info) != 1) {
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    throw std::runtime_error("expected a single-channel PNG: " + path);
  }
  if (png_get_bit_depth(png, info) < 16) png_set_expand_16(png);  // 8-bit masks -> 16 bit
  png_set_swap(png);  // PNG stores big-endian
  png_read_update_info(png, info);
  Depth d;
  d.width = int(png_get_image_width(png, info));
  d.height = int(png_get_image_height(png, info));
  d.data.resize(size_t(d.width) * d.height);
  for (int v = 0; v < d.height; ++v) png_read_row(png, reinterpret_cast<png_bytep>(&d.data[size_t(v) * d.width]), nullptr);
  png_destroy_read_struct(&png, &info, nullptr);
  std::fclose(fp);
  return d;
}

Points deproject(const Depth& depth, const Intrinsics& K, const Pose& T, float max_depth) {
  const Eigen::Matrix3f R = T.linear().cast<float>();
  const Vec3 t = T.translation().cast<float>();
  const float s = float(K.depth_scale), ifx = float(1 / K.fx), ify = float(1 / K.fy);
  Points out;
  out.reserve(depth.data.size());
  for (int v = 0; v < depth.height; ++v) {
    const uint16_t* row = &depth.data[size_t(v) * depth.width];
    for (int u = 0; u < depth.width; ++u) {
      if (!row[u]) continue;
      float z = row[u] * s;
      if (z > max_depth) continue;
      Vec3 p((u - float(K.cx)) * z * ifx, (v - float(K.cy)) * z * ify, z);
      out.push_back(R * p + t);
    }
  }
  return out;
}

}  // namespace sa
