// Registration accuracy on real depth images with ground-truth poses (BOP format, e.g. T-LESS).
//
//   tless_eval <scene_dir> <model_points_dir> --out results.csv [--mags 0:0,2:1,5:3,10:5]
//              [--coarse 50:30] [--min-visib 0.5] [--trials 3] [--max-images N]
//
// For every visible object instance the reference is the CAD surface placed at the
// ground-truth pose (the "planned position"); the live cloud is the measured depth around it.
// ICP starts from a random offset of the given size and must recover the ground truth.
// With --coarse the start offset is large and FPFH + RANSAC runs before ICP.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <unordered_set>

#include "surface_align.hpp"

using namespace sa;
using json = nlohmann::json;

static json load_json(const std::string& p) {
  std::ifstream f(p);
  if (!f) throw std::runtime_error("cannot open " + p);
  return json::parse(f);
}

// Model points with outward normals, metres: float32 x y z nx ny nz (from tools/prepare_data.py).
static void load_model(const std::string& path, Points& p, Points& n) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  float v[6];
  while (f.read(reinterpret_cast<char*>(v), sizeof v)) {
    p.emplace_back(v[0], v[1], v[2]);
    n.emplace_back(v[3], v[4], v[5]);
  }
}

static Pose perturbation(std::mt19937& rng, double t_mm, double r_deg, const Eigen::Vector3d& c) {
  std::normal_distribution<double> g;
  Eigen::Vector3d a(g(rng), g(rng), g(rng)), d(g(rng), g(rng), g(rng));
  Pose P = Pose::Identity();
  P.linear() = Eigen::AngleAxisd(r_deg * M_PI / 180, a.normalized()).toRotationMatrix();
  P.translation() = c - P.linear() * c + d.normalized() * t_mm / 1000;
  return P;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: tless_eval <scene_dir> <model_points_dir> --out results.csv [options]\n";
    return 1;
  }
  std::string scene = argv[1], models = argv[2], out_path = "tless.csv", mags_s = "0:0,2:1,5:3,10:5", coarse_s;
  double min_visib = 0.5;
  int trials = 3, max_images = 1 << 30;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--out") out_path = argv[++i];
    else if (a == "--mags") mags_s = argv[++i];
    else if (a == "--coarse") coarse_s = argv[++i];
    else if (a == "--min-visib") min_visib = std::stod(argv[++i]);
    else if (a == "--trials") trials = std::stoi(argv[++i]);
    else if (a == "--max-images") max_images = std::stoi(argv[++i]);
  }
  std::vector<std::pair<double, double>> mags;
  {
    std::stringstream ss(coarse_s.empty() ? mags_s : coarse_s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      auto k = tok.find(':');
      mags.emplace_back(std::stod(tok.substr(0, k)), std::stod(tok.substr(k + 1)));
    }
  }
  const bool use_coarse = !coarse_s.empty();

  const json cams = load_json(scene + "/scene_camera.json"), gts = load_json(scene + "/scene_gt.json");
  const json infos = std::filesystem::exists(scene + "/scene_gt_info.json") ? load_json(scene + "/scene_gt_info.json") : json();
  const std::string scene_name = std::filesystem::path(scene).filename().string();

  std::map<int, std::pair<Points, Points>> model_cache;
  std::mt19937 rng(42);
  std::filesystem::create_directories(std::filesystem::absolute(out_path).parent_path());
  std::ofstream out(out_path);
  out << "scene,im,obj,visib,init_mm,init_deg,err_t_mm,err_r_deg,inliers,rmse_mm,cond,iters,ms,n_live,n_ref\n";

  int images = 0;
  for (auto it = gts.begin(); it != gts.end() && images < max_images; ++it, ++images) {
    const std::string im = it.key();
    char name[32];
    std::snprintf(name, sizeof name, "/depth/%06d.png", std::stoi(im));
    if (!std::filesystem::exists(scene + name)) continue;
    const json& cam = cams[im];
    Intrinsics K{cam["cam_K"][0].get<double>(), cam["cam_K"][4].get<double>(), cam["cam_K"][2].get<double>(),
                 cam["cam_K"][5].get<double>(),
                 cam["depth_scale"].get<double>() / 1000.0};
    const Points scene_pts = deproject(read_depth(scene + name), K, Pose::Identity(), 3.0f);

    for (size_t j = 0; j < it.value().size(); ++j) {
      const json& g = it.value()[j];
      double visib = infos.is_null() ? 1.0 : infos[im][j]["visib_fract"].get<double>();
      if (visib < min_visib) continue;
      const int obj = g["obj_id"];
      if (!model_cache.count(obj)) {
        char mp[64];
        std::snprintf(mp, sizeof mp, "/obj_%06d.bin", obj);
        load_model(models + mp, model_cache[obj].first, model_cache[obj].second);
      }
      Pose gt = Pose::Identity();
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) gt.linear()(r, c) = g["cam_R_m2c"][3 * r + c];
        gt.translation()(r) = g["cam_t_m2c"][r].get<double>() / 1000.0;
      }
      // Reference: camera-facing model surface at the ground-truth pose, one point per 2 mm voxel.
      const auto& [mp, mn] = model_cache[obj];
      const Eigen::Matrix3f R = gt.linear().cast<float>();
      const Vec3 t = gt.translation().cast<float>();
      Points rp, rn;
      std::unordered_set<uint64_t> seen;
      for (size_t k = 0; k < mp.size(); ++k) {
        Vec3 p = R * mp[k] + t, n = R * mn[k];
        if (n.dot(-p.normalized()) < 0.05f) continue;
        auto q = [&](int a) { return uint64_t(int64_t(std::floor(p[a] / 0.002f)) + (1 << 20)) & 0x1FFFFF; };
        if (!seen.insert(q(0) | q(1) << 21 | q(2) << 42).second) continue;
        rp.push_back(p), rn.push_back(n);
      }
      Box box;
      box.lo = box.hi = rp[0];
      for (const auto& p : rp) box.lo = box.lo.cwiseMin(p), box.hi = box.hi.cwiseMax(p);
      box.lo.array() -= 0.01f, box.hi.array() += 0.01f;
      box.set = true;
      const Points live = voxel_down(crop(scene_pts, box), 0.003f);
      Reference ref;
      ref.build(rp, rn);
      const Eigen::Vector3d c = centroid(rp).cast<double>();

      for (auto [mm, deg] : mags) {
        for (int k = 0; k < ((mm == 0 && deg == 0) ? 1 : trials); ++k) {
          const Pose init = perturbation(rng, mm, deg, c);
          auto t0 = std::chrono::steady_clock::now();
          Pose start = init;
          if (use_coarse) {
            // live cloud moved by the offset, so the global search has to find it
            Points moved;
            for (const auto& p : live) moved.push_back((init.inverse() * p.cast<double>()).cast<float>());
            start = coarse_align(ref, moved, Vec3::Zero(), 0.004f) * init.inverse();
          }
          IcpParams prm;
          const IcpResult fit = icp(ref, live, start, prm);
          double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          // Ground truth: live already sits at the reference, so the right answer is identity.
          double et = (fit.T * c - c).norm() * 1000;
          double er = Eigen::AngleAxisd(fit.T.linear()).angle() * 180 / M_PI;
          char row[256];
          std::snprintf(row, sizeof row, "%s,%s,%d,%.3f,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.5f,%d,%.2f,%zu,%zu\n",
                        scene_name.c_str(), im.c_str(), obj, visib, mm, deg, et, er, fit.inlier_ratio,
                        fit.rmse * 1000, fit.cond, fit.iters, ms, live.size(), rp.size());
          out << row;
        }
      }
    }
  }
  std::fprintf(stderr, "%s: %d images -> %s\n", scene_name.c_str(), images, out_path.c_str());
  return 0;
}
