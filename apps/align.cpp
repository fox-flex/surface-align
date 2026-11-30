// Runs the monitor on a depth sequence and writes one CSV row per processed frame.
//
//   align <sequence_dir> --out results.csv [--realtime] [--coarse] [--dump dir] [--max-frames N]
//         [--displace tx,ty,tz,rx,ry,rz]  move the live cloud by a known offset (mm, deg about the
//                                          isocenter) to test setup from a large offset
//
// --realtime plays frames at their recorded timestamps on a separate thread; frames that
// arrive while the previous one is still being processed are dropped (latest frame wins).
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

#include "surface_align.hpp"

using namespace sa;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Reference depth = per-pixel mean of the first n frames (pixels valid in at least half).
static Depth average_depth(const std::vector<FrameRef>& frames, int n) {
  n = std::max(1, std::min<int>(n, frames.size()));
  Depth out = read_depth(frames[0].path);
  std::vector<double> sum(out.data.size(), 0.0);
  std::vector<int> cnt(out.data.size(), 0);
  for (int i = 0; i < n; ++i) {
    const Depth d = i ? read_depth(frames[i].path) : out;
    for (size_t k = 0; k < d.data.size(); ++k)
      if (d.data[k]) sum[k] += d.data[k], ++cnt[k];
  }
  for (size_t k = 0; k < sum.size(); ++k)
    out.data[k] = cnt[k] * 2 >= n ? uint16_t(std::lround(sum[k] / cnt[k])) : 0;
  return out;
}

static void write_xyz(const std::string& path, const Points& p, const Points* n = nullptr) {
  std::ofstream f(path, std::ios::binary);
  for (size_t i = 0; i < p.size(); ++i) {
    f.write(reinterpret_cast<const char*>(p[i].data()), 12);
    if (n) f.write(reinterpret_cast<const char*>((*n)[i].data()), 12);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: align <sequence_dir> --out results.csv [--realtime] [--coarse] [--dump dir] [--max-frames N]\n";
    return 1;
  }
  std::string seq = argv[1], out_path = "results.csv", dump;
  bool realtime = false, use_coarse = false;
  size_t max_frames = SIZE_MAX;
  int normal_k = 30;
  double disp[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--out") out_path = argv[++i];
    else if (a == "--realtime") realtime = true;
    else if (a == "--coarse") use_coarse = true;
    else if (a == "--dump") dump = argv[++i];
    else if (a == "--max-frames") max_frames = std::stoul(argv[++i]);
    else if (a == "--normal-k") normal_k = std::stoi(argv[++i]);
    else if (a == "--displace")
      std::sscanf(argv[++i], "%lf,%lf,%lf,%lf,%lf,%lf", &disp[0], &disp[1], &disp[2], &disp[3], &disp[4], &disp[5]);
  }

  const Setup s = load_setup(seq + "/setup.json");
  auto frames = load_depth_list(seq);
  if (frames.size() > max_frames) frames.resize(max_frames);
  const Vec3 cam_pos = s.T_table_cam.translation().cast<float>();

  // Reference surfaces from the first frames ("capture reference at setup").
  auto t_ref = Clock::now();
  const Points all = deproject(average_depth(frames, s.ref_frames), s.cam, s.T_table_cam, s.max_depth);
  auto make_ref = [&](Reference& r, const Box& keep, const Box* drop) {
    Points p = voxel_down(crop(all, keep, drop), s.ref_voxel);
    r.build(p, estimate_normals(p, cam_pos, normal_k));
  };
  Reference ref, ref_breath, ref_bg;
  make_ref(ref, s.roi, &s.breath_roi);
  if (s.breath_roi.set) make_ref(ref_breath, s.breath_roi, nullptr);
  if (s.bg_roi.set) make_ref(ref_bg, s.bg_roi, nullptr);
  const Eigen::Vector3d iso = s.has_isocenter ? s.isocenter : centroid(ref.pts).cast<double>();
  std::fprintf(stderr, "reference: %zu pts (breath %zu, background %zu) in %.0f ms\n", ref.pts.size(),
               ref_breath.pts.size(), ref_bg.pts.size(), ms_since(t_ref));
  if (!dump.empty()) {
    std::filesystem::create_directories(dump);
    write_xyz(dump + "/ref.bin", ref.pts, &ref.normals);
  }

  std::filesystem::create_directories(std::filesystem::absolute(out_path).parent_path());
  std::ofstream out(out_path);
  out << "# isocenter " << iso.x() << " " << iso.y() << " " << iso.z() << "\n";
  out << "frame,t,tx_mm,ty_mm,tz_mm,rx_deg,ry_deg,rz_deg,inliers,rmse_mm,cond,breath_mm,bg_t_mm,bg_r_deg,"
         "state,iters,n_live,icp_ms,proc_ms,latency_ms,dropped\n";

  Monitor mon(s);
  Pose T = Pose::Identity(), T_bg = Pose::Identity();
  // Known displacement D of the object (R = Rz*Ry*Rx about the isocenter, then a shift of it).
  Pose D = Pose::Identity();
  {
    const double k = M_PI / 180;
    D.linear() = (Eigen::AngleAxisd(disp[5] * k, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(disp[4] * k, Eigen::Vector3d::UnitY()) *
                  Eigen::AngleAxisd(disp[3] * k, Eigen::Vector3d::UnitX())).toRotationMatrix();
    D.translation() = iso - D.linear() * iso + Eigen::Vector3d(disp[0], disp[1], disp[2]) / 1000;
  }
  const bool displaced = !D.isApprox(Pose::Identity());
  std::atomic<int> dropped{0};

  auto process = [&](int i, const Depth& depth, Clock::time_point arrived) {
    auto t0 = Clock::now();
    const Points pts = deproject(depth, s.cam, s.T_table_cam, s.max_depth);
    Points live = voxel_down(crop(pts, s.roi, &s.breath_roi), s.voxel);
    if (displaced)
      for (auto& p : live) p = (D * p.cast<double>()).cast<float>();
    if (use_coarse && i == 0) {
      // Global match from scratch: move the cloud by the current (possibly wrong) start pose
      // so the search cannot benefit from it, then compose back.
      Points moved;
      for (const auto& p : live) moved.push_back((T * p.cast<double>()).cast<float>());
      const Vec3 view = (T * (displaced ? D : Pose::Identity()) * cam_pos.cast<double>()).cast<float>();
      T = coarse_align(ref, moved, view) * T;
    }
    IcpParams prm;
    prm.max_dist = s.icp_gates;
    auto t_icp = Clock::now();
    IcpResult fit = icp(ref, live, T, prm);
    const double icp_ms = ms_since(t_icp);
    if (fit.inlier_ratio < 0.5 * s.min_inliers) {
      // Lost track: try again from the reference pose (re-acquires when the object comes back).
      IcpResult r = icp(ref, live, Pose::Identity(), prm);
      if (r.inlier_ratio > fit.inlier_ratio) fit = r;
    }
    T = fit.T;
    const Offset off = offset_about(T.inverse(), iso);  // object displacement = inverse of live->ref

    double breath = std::nan("");
    if (s.breath_roi.set)
      breath = 1000 * mean_signed_distance(ref_breath, voxel_down(crop(pts, s.breath_roi), s.voxel), T);

    Offset bg_off;
    if (s.bg_roi.set && !mon.camera_moved) {  // once latched, CAMERA_MOVED stays until recalibration
      T_bg = icp(ref_bg, voxel_down(crop(pts, s.bg_roi), s.voxel), T_bg, prm).T;
      bg_off = offset_about(T_bg.inverse(), iso);
    }
    const State st = mon.update(off, fit, s.bg_roi.set ? &bg_off : nullptr);
    const double proc = ms_since(t0), lat = ms_since(arrived);

    char row[512];
    std::snprintf(row, sizeof row, "%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%s,%d,%zu,%.2f,%.2f,%.2f,%d\n",
                  i, frames[i].t, off.t_mm.x(), off.t_mm.y(), off.t_mm.z(), off.r_deg.x(), off.r_deg.y(),
                  off.r_deg.z(), fit.inlier_ratio, fit.rmse * 1000, fit.cond, breath, bg_off.t_mm.norm(),
                  bg_off.r_deg.cwiseAbs().maxCoeff(), to_string(st), fit.iters, live.size(), icp_ms, proc, lat, dropped.load());
    out << row;
    if (!dump.empty()) write_xyz(dump + "/" + std::to_string(i) + ".bin", live);
  };

  auto t_run = Clock::now();
  int processed = 0;
  if (!realtime) {
    for (size_t i = 0; i < frames.size(); ++i, ++processed) {
      Depth d = read_depth(frames[i].path);
      process(int(i), d, Clock::now());
    }
  } else {
    // Camera thread: publishes frames at their timestamps into a single slot.
    std::mutex mtx;
    std::condition_variable cond;
    Depth slot;
    int slot_idx = -1;
    bool done = false;
    Clock::time_point slot_time;
    std::thread camera([&] {
      const auto start = Clock::now();
      for (size_t i = 0; i < frames.size(); ++i) {
        std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                  std::chrono::duration<double>(frames[i].t - frames[0].t)));
        Depth d = read_depth(frames[i].path);
        std::lock_guard lk(mtx);
        if (slot_idx >= 0) ++dropped;  // previous frame never processed
        slot = d, slot_idx = int(i), slot_time = Clock::now();
        cond.notify_one();
      }
      std::lock_guard lk(mtx);
      done = true;
      cond.notify_one();
    });
    for (;;) {
      std::unique_lock lk(mtx);
      cond.wait(lk, [&] { return slot_idx >= 0 || done; });
      if (slot_idx < 0 && done) break;
      Depth d = std::move(slot);
      int i = slot_idx;
      auto arrived = slot_time;
      slot_idx = -1;
      lk.unlock();
      process(i, d, arrived);
      ++processed;
    }
    camera.join();
  }
  std::fprintf(stderr, "%d frames processed, %d dropped, %.1f fps -> %s\n", processed, dropped.load(),
               processed / (ms_since(t_run) / 1000), out_path.c_str());
  return 0;
}
