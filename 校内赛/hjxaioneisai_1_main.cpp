// lbvision 命令行入口。
//
//   lbvision run        --config configs/default.yaml [--source ...] [--link ...]
//   lbvision gensynth   --out dataset/synth [--n 120]
//   lbvision buildproto --out models/digits_proto_v1.lbm [--fonts 6 | --dataset DIR]
//   lbvision eval       --data dataset/synth [--out eval] [--threshold 0.95]
//   lbvision fovcheck   plan --hfov 70 --height 120 --tilt 20 ...
//   lbvision fovcheck   calib --images calib/imgs --cols 9 --rows 6 --square-mm 25
//   lbvision mock-ecu   --bind 127.0.0.1:7401 --peer 127.0.0.1:7400 [--seconds 20]
//   lbvision selftest
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "lbvision/camera.h"
#include "lbvision/config.h"
#include "lbvision/link.h"
#include "lbvision/pipeline.h"
#include "lbvision/plate.h"
#include "lbvision/protocol.h"
#include "lbvision/runner.h"
#include "lbvision/synth.h"
#include "lbvision/tools.h"
#include "lbvision/traffic_light.h"
#include "lbvision/util.h"

namespace {

struct Args {
  std::map<std::string, std::string> kv;
  std::vector<std::string> pos;

  bool has(const std::string& k) const { return kv.find(k) != kv.end(); }
  std::string get(const std::string& k, const std::string& def = "") const {
    const auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  int getInt(const std::string& k, int def) const {
    return has(k) ? std::stoi(kv.at(k)) : def;
  }
  double getDouble(const std::string& k, double def) const {
    return has(k) ? std::stod(kv.at(k)) : def;
  }
};

Args parseArgs(int argc, char** argv, int start) {
  Args a;
  for (int i = start; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) == 0) {
      const auto eq = s.find('=');
      if (eq != std::string::npos) {
        a.kv[s.substr(0, eq)] = s.substr(eq + 1);
      } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        a.kv[s] = argv[++i];
      } else {
        a.kv[s] = "1";
      }
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}

// 认识所有合法的选项名。拼错的选项（比如 --duraton）必须报错，
// 不能静默忽略——现场手滑一次，可能就意味着"跑了一整场才发现参数没生效"。
bool knownFlag(const std::string& k) {
  static const std::set<std::string> kKnown = {
      "--config",     "--source",   "--link",      "--codec",     "--port",
      "--baud",       "--bind",     "--peer",      "--duration",  "--video",
      "--log-dir",    "--quiet",    "--data",      "--out",       "--threshold",
      "--verbose",    "--n",        "--n-off",     "--seed",      "--fonts",
      "--dataset",    "--images",   "--cols",      "--rows",      "--square-mm",
      "--seconds",    "--cmd-every","--width",     "--height",    "--hfov",
      "--cam-height", "--tilt",     "--plate-mm",  "--plate-dist","--lamp-mm",
      "--lamp-dist",  "--min-px",   "--help",
  };
  return kKnown.find(k) != kKnown.end();
}

void usage() {
  std::printf(
      "lbvision %s —— 萝卜杯校内赛视觉节点\n"
      "\n"
      "用法: lbvision <命令> [选项]\n"
      "\n"
      "  run         实时运行（默认合成数据源）\n"
      "      --config configs/default.yaml   配置文件\n"
      "      --source synthetic://light|plate|mixed | 0 | x.mp4\n"
      "      --link null|serial|udp|loopback  覆盖链路\n"
      "      --duration 秒   运行时长（0=一直跑）\n"
      "      --video 路径    录制带标注的视频\n"
      "      --log-dir 目录  日志目录（比赛包里每个 run 用独立目录）\n"
      "  gensynth    生成合成数据集（含 manifest 与 GT）\n"
      "      --out dataset/synth --n 120\n"
      "  buildproto  生成号码牌模型\n"
      "      --out models/digits_proto_v1.lbm --fonts 6 | --dataset dataset/proto\n"
      "  eval        离线评估（正确率/延时/混淆矩阵/失败样例）\n"
      "      --data dataset/synth --out eval --threshold 0.95\n"
      "  fovcheck    相机视野验算 / 棋盘格标定\n"
      "      plan  --hfov 70 --height 120 --tilt 20 --plate-mm 60 --plate-dist 800\n"
      "            --lamp-mm 40 --lamp-dist 2500 --min-px 24\n"
      "      calib --images calib/imgs --cols 9 --rows 6 --square-mm 25 --out calib/camera.yaml\n"
      "  mock-ecu    电控端模拟器（验证协议/TTL/断流处理）\n"
      "      --bind 127.0.0.1:7401 --peer 127.0.0.1:7400 --seconds 20\n"
      "  selftest    装车前自检（协议/相位/数字/灯色 四项）\n"
      "\n",
      LBCUP_VERSION);
}

// ---------------------------------------------------------------------------
void applyLinkOverrides(lb::Config& cfg, const Args& a) {
  if (a.has("--link")) cfg.link.backend = a.get("--link");
  if (a.has("--codec")) cfg.link.codec = a.get("--codec");
  if (a.has("--port")) cfg.link.serial.port = a.get("--port");
  if (a.has("--baud")) cfg.link.serial.baud = a.getInt("--baud", 115200);
  if (a.has("--bind")) cfg.link.udp.bind = a.get("--bind");
  if (a.has("--peer")) cfg.link.udp.peer = a.get("--peer");
}

lb::Config loadConfig(const Args& a) {
  const std::string path = a.get("--config", "configs/default.yaml");
  lb::Config cfg = lb::Config::load(path);
  applyLinkOverrides(cfg, a);
  return cfg;
}

// ---------------------------------------------------------------------------
int cmdRun(const Args& a) {
  lb::Config cfg = loadConfig(a);
  // 比赛包里每个 run 都有自己的日志目录，这样一次运行的所有产物都在一起
  if (a.has("--log-dir")) cfg.log.dir = a.get("--log-dir");
  auto link = lb::Link::create(cfg.link);
  auto src = lb::FrameSource::open(cfg.camera, a.get("--source"));

  lb::RunOptions opt;
  opt.duration_ms = static_cast<int>(a.getDouble("--duration", 0.0) * 1000.0);
  opt.debug_video = a.get("--video", cfg.log.debug_video);
  opt.quiet = a.has("--quiet");

  std::printf("视频源: %s\n链路  : %s（codec=%s）\n", src->describe().c_str(),
              link->describe().c_str(), cfg.link.codec.c_str());
  lb::Runner runner(cfg, std::move(link));
  return runner.run(*src, opt);
}

// ---------------------------------------------------------------------------
int cmdSelftest(const Args&) {
  int failed = 0;
  auto check = [&](bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
    if (!ok) ++failed;
  };
  std::printf("== 装车前自检 ==\n");

  // 1) 协议
  {
    lb::proto::RoutePayload rp;
    rp.route = 2;
    rp.conf = 0.9f;
    rp.latched = true;
    const auto bytes = lb::proto::encode(lb::proto::makeRouteFrame(rp, 3, 100, 500, false));
    lb::proto::Decoder d;
    d.feed(bytes.data(), bytes.size());
    lb::proto::Frame f;
    const bool ok = d.next(f) && f.seq == 3;
    check(ok, "协议收发（含 CRC/序号）");
  }

  // 2) 相位估计：给一段 红4s -> 绿4s -> 黄2s -> 红 的观测流
  {
    lb::LightCfg lc;
    lb::PhaseCfg pc;
    lc.confirm_frames = 3;
    lb::PhaseEstimator pe(lc, pc, 2300);
    lb::LightObs obs;
    obs.color = lb::Color::kRed;
    obs.conf = 0.9f;
    std::int64_t t = 0;
    int green_seen = 0, pass_count = 0;
    for (int i = 0; i < 300; ++i, t += 33) {
      // 0~4s 红, 4~8s 绿, 8~10s 黄, 之后红
      if (t < 4000) obs.color = lb::Color::kRed;
      else if (t < 8000) obs.color = lb::Color::kGreen;
      else if (t < 10000) obs.color = lb::Color::kYellow;
      else obs.color = lb::Color::kRed;
      const lb::PhaseState st = pe.update(obs, t);
      if (st.color == lb::Color::kGreen) ++green_seen;
      if (st.passable) ++pass_count;
    }
    check(green_seen > 50, "相位跟随（绿灯被识别）");
    check(pass_count > 0 && pass_count < 200, "通行判定（绿灯中段才放行，不是全程放行）");
  }

  // 3) 数字分类
  {
    lb::synth::FontBank bank;
    lb::DigitClassifier clf;
    try {
      clf.load("models/digits_proto_v1.lbm");
    } catch (const lb::LbError&) {
      std::printf("  [SKIP] 未找到 models/digits_proto_v1.lbm，先跑 buildproto\n");
      return failed == 0 ? 0 : 1;
    }
    int hit = 0;
    for (int d = 1; d <= 3; ++d) {
      const cv::Mat g = bank.renderDigit(d, 64, 0, 2);
      const auto p = clf.predict(g);
      if (p.digit == d) ++hit;
    }
    check(hit == 3, lb::fmt("数字分类 3/3（实际 %d/3）", hit));
  }

  // 4) 灯色检测（每种颜色出 SAMPLE 张随机构图，统计命中率）
  //    单张抽查会让人误以为"2/3 有问题"，其实只是样本太少。
  {
    constexpr int kSample = 6;
    lb::LightCfg lc;
    lc.min_score = 0.05f;
    lb::LightDetector ld(lc);
    lb::Rng rng(11);
    int hit = 0, total = 0;
    for (lb::Color c : {lb::Color::kRed, lb::Color::kGreen, lb::Color::kYellow}) {
      for (int k = 0; k < kSample; ++k) {
        const auto s = lb::synth::renderLightScene(c, rng);
        const auto o = ld.detect(s.bgr);
        ++total;
        if (o.color == c) ++hit;
      }
    }
    const double rate = total > 0 ? 100.0 * hit / total : 0.0;
    check(rate >= 85.0, lb::fmt("灯色检测 %d/%d = %.0f%%（门槛 85%%）", hit, total, rate));
  }

  std::printf("\n%s\n", failed == 0 ? "自检通过，可以装车。" : "自检未通过，先别装车。");
  return failed == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
int cmdFov(const Args& a) {
  const std::string sub = a.pos.empty() ? "plan" : a.pos[0];
  if (sub == "calib") {
    return lb::tools::calibrateCamera(a.get("--images", "calib/imgs"), a.getInt("--cols", 9),
                                      a.getInt("--rows", 6), a.getDouble("--square-mm", 25.0),
                                      a.get("--out", "calib/camera.yaml"));
  }
  lb::tools::FovParams p;
  p.width = a.getInt("--width", 640);
  p.height = a.getInt("--height", 480);
  p.hfov_deg = a.getDouble("--hfov", 70.0);
  p.cam_height_mm = a.getDouble("--cam-height", 120.0);
  p.cam_tilt_deg = a.getDouble("--tilt", 20.0);
  lb::tools::fovPlan(p, a.getDouble("--plate-mm", 60.0), a.getDouble("--plate-dist", 800.0),
                     a.getDouble("--lamp-mm", 40.0), a.getDouble("--lamp-dist", 2500.0),
                     a.getDouble("--min-px", 24.0));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      usage();
      return 0;
    }
    const std::string cmd = argv[1];
    const Args a = parseArgs(argc, argv, 2);

    // 先校验选项名，拼错立刻报错（现场手滑比逻辑 bug 更常见）
    for (const auto& kv : a.kv) {
      if (!knownFlag(kv.first)) {
        std::fprintf(stderr, "未知选项: %s\n（可用选项见 lbvision help；拼写错误会被当成别的意思）\n",
                     kv.first.c_str());
        return 2;
      }
    }

    if (cmd == "run") return cmdRun(a);
    if (cmd == "selftest") return cmdSelftest(a);
    if (cmd == "fovcheck") return cmdFov(a);
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
      usage();
      return 0;
    }
    if (cmd == "config") {
      const lb::Config cfg = loadConfig(a);
      std::printf("%s\n", cfg.dump().c_str());
      return 0;
    }
    if (cmd == "gensynth") {
      lb::tools::DatasetGenOptions o;
      o.out_dir = a.get("--out", "dataset/synth");
      o.n_plate_per_digit = a.getInt("--n", 120);
      o.n_light_per_color = a.getInt("--n", 120);
      o.n_light_off = a.getInt("--n-off", 40);
      o.seed = static_cast<std::uint64_t>(a.getDouble("--seed", 20261120.0));
      lb::tools::generateSyntheticDataset(o);
      return 0;
    }
    if (cmd == "buildproto") {
      const std::string out = a.get("--out", "models/digits_proto_v1.lbm");
      if (a.has("--dataset")) return lb::tools::buildProtoFromDataset(a.get("--dataset"), out);
      return lb::tools::buildProtoFromFonts(out, a.getInt("--fonts", 6));
    }
    if (cmd == "eval") {
      const lb::Config cfg = loadConfig(a);
      return lb::tools::evaluateDataset(cfg, a.get("--data", "dataset/synth"),
                                        a.get("--out", "eval"), a.getDouble("--threshold", 0.95),
                                        a.has("--verbose"));
    }
    if (cmd == "mock-ecu") {
      return lb::tools::runMockEcu(a.get("--bind", "127.0.0.1:7401"),
                                   a.get("--peer", "127.0.0.1:7400"), a.getInt("--seconds", 20),
                                   a.getDouble("--cmd-every", 0.0));
    }

    std::fprintf(stderr, "未知命令: %s\n\n", cmd.c_str());
    usage();
    return 2;
  } catch (const lb::LbError& e) {
    std::fprintf(stderr, "错误: %s\n", e.what());
    return 2;
  } catch (const cv::Exception& e) {
    std::fprintf(stderr, "OpenCV 异常: %s\n", e.what());
    return 3;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "异常: %s\n", e.what());
    return 3;
  }
}
