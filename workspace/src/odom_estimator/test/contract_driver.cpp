#include "estimator.hpp"
#include "models.hpp"

#include <rapidjson/document.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace odom_estimator;
using namespace std::string_view_literals;
namespace {

using Json = rapidjson::Value;
using Path = std::filesystem::path;
constexpr double tolerance = 1e-5;
constexpr std::array modes{Mode::nominal, Mode::ridge, Mode::mlp};
constexpr std::array mode_names{"nominal", "ridge", "mlp"};

void check(bool pass, const char* message) {
    if (!pass) {
        throw std::runtime_error(message);
    }
}

std::string read(const Path& path) {
    std::ifstream input(path, std::ios::binary);
    check(input.good(), "Cannot open fixture");
    return {std::istreambuf_iterator<char>{input}, {}};
}

rapidjson::Document read_reference(const Path& root) {
    const auto data = read(root / "python_reference.json");
    rapidjson::Document json;
    json.Parse<rapidjson::kParseFullPrecisionFlag>(data.data(), data.size());
    check(!json.HasParseError() && json.IsObject(), "Invalid Python reference fixture");
    return json;
}

template<std::size_t N>
std::array<double, N> values(const Json& json) {
    check(json.IsArray() && json.Size() == N, "Invalid reference vector");
    std::array<double, N> result{};
    std::transform(json.Begin(), json.End(), result.begin(), [](const Json& value) {
        return value.GetDouble();
    });
    return result;
}

Gyro gyro(const Json& json) {
    const auto [wz, w, x, y, z] = values<5>(json);
    return {wz, {w, x, y, z}};
}

struct Input {
    Command cmd;
    Gyro first, second;
    XY lia_first, lia_second;
};

std::vector<Input> inputs(const Json& trajectory) {
    std::vector<Input> result;
    for (rapidjson::SizeType i = 0; i < trajectory["cmd"].Size(); ++i) {
        const auto [speed, steer] = values<2>(trajectory["cmd"][i]);
        const auto& imu = trajectory["imu"];
        const auto& lia = trajectory["lia"];
        result.push_back({{speed, steer}, gyro(imu[2*i]), gyro(imu[2*i+1]),
                          values<2>(lia[2*i]), values<2>(lia[2*i+1])});
    }
    return result;
}

Estimate feed(Estimator& estimator, Stamp tick, const Input& input) {
    estimator.command(tick - tick_ns, input.cmd);
    estimator.gyro(tick - sample_ns, input.first);
    estimator.acceleration(tick - sample_ns, input.lia_first);
    estimator.gyro(tick, input.second);
    estimator.acceleration(tick, input.lia_second);
    return estimator.step(tick);
}

std::unique_ptr<ResidualModel> model(Mode mode, const Path& root) {
    if (mode == Mode::ridge) {
        return load_ridge(root / "ridge_k20.json", root / "norm_k20.json");
    }
    if (mode == Mode::mlp) {
        return load_mlp(root / "mlp_k20_s0.onnx", root / "mlp_k20_s0.json", root / "norm_k20.json");
    }
    return {};
}

void measure_error(double& error, double actual, double expected) {
    check(std::isfinite(actual), "Nonfinite estimate");
    error = std::max(error, std::abs(actual - expected));
}

void windows(const Path& path, const Json& reference, ResidualModel& residual, double& error) {
    const auto data = read(path);
    check(data.size() >= 10 && std::string_view(data.data(), 8) == "\x93NUMPY\x01\x00"sv,
          "Unsupported NumPy header");
    const auto header_size = static_cast<unsigned char>(data[8])
                            + 256 * static_cast<unsigned char>(data[9]);
    const auto header = data.substr(10, header_size);
    check(header.find("'<f4'") != std::string::npos && header.find("'fortran_order': False") != std::string::npos
          && data.size() == 10 + header_size + reference.Size() * Window{}.size() * sizeof(float),
          "Unexpected NumPy fixture dtype or size");
    auto offset = 10 + header_size;
    for (const auto& expected : reference.GetArray()) {
        Window window;
        for (auto& value : window) {
            std::uint32_t bits{};
            for (std::size_t byte = 0; byte < sizeof(float); ++byte) {
                bits |= std::uint32_t{static_cast<unsigned char>(data[offset++])} << (8 * byte);
            }
            value = std::bit_cast<float>(bits);
        }
        const auto actual = residual.predict(window);
        for (rapidjson::SizeType axis = 0; axis < actual.size(); ++axis) {
            measure_error(error, actual[axis], expected[axis].GetDouble());
        }
    }
}

void parity(const Path& root, const Json& reference) {
    std::size_t checked_windows = 0;
    std::cout << "{\"modes\":{";
    for (std::size_t i = 0; i < modes.size(); ++i) {
        auto residual = model(modes[i], root);
        double residual_error = 0, twist_error = 0, pose_error = 0;
        if (residual) {
            for (const auto& fixture : reference["residuals"].GetObject()) {
                windows(root / fixture.name.GetString(), fixture.value[mode_names[i]], *residual, residual_error);
            }
        }
        for (const auto& trajectory : reference["trajectories"].GetArray()) {
            Estimator estimator(modes[i], residual.get());
            estimator.gyro(0, gyro(trajectory["initial_gyro"]));
            const auto samples = inputs(trajectory);
            for (rapidjson::SizeType j = 0; j < samples.size(); ++j) {
                const auto estimate = feed(estimator, (j + 1) * tick_ns, samples[j]);
                const auto expected = values<3>(trajectory["twist"][mode_names[i]][j]);
                measure_error(twist_error, estimate.vx, expected[0]);
                measure_error(twist_error, estimate.vy, expected[1]);
                measure_error(twist_error, estimate.wz, expected[2]);
                const auto position = values<2>(trajectory["position"][mode_names[i]][j]);
                measure_error(pose_error, estimate.x, position[0]);
                measure_error(pose_error, estimate.y, position[1]);
                measure_error(pose_error, estimate.yaw, trajectory["yaw"][j].GetDouble());
                if (residual) {
                    const bool window_valid = trajectory["window_valid"][j].GetBool();
                    check(estimate.window_valid == window_valid, "Window validity differs from Python");
                    if (window_valid) {
                        ++checked_windows;
                        for (std::size_t k = 0; k < history; ++k) {
                            const auto sample = values<5>(trajectory["sample"][j + k + 1 - history]);
                            check(std::equal(sample.begin(), sample.end(), estimator.window().begin() + k * sample.size()),
                                  "Causal feature window differs from Python");
                        }
                    }
                }
            }
        }
        check(residual_error <= tolerance && twist_error <= tolerance && pose_error <= tolerance,
              "Python parity tolerance exceeded");
        if (i) std::cout << ',';
        std::cout << '"' << mode_names[i] << "\":{\"residual_max_abs\":" << residual_error
                  << ",\"twist_max_abs\":" << twist_error << ",\"pose_max_abs\":" << pose_error << '}';
    }
    std::cout << "},\"exact_windows\":" << checked_windows << ",\"residual_windows_per_model\":"
              << reference["residuals"]["real_windows.npy"]["ridge"].Size()
                 + reference["residuals"]["mlp_k20_s0_edges.npy"]["ridge"].Size()
              << ",\"ticks_per_mode\":2000}\n";
}

class Lateral final : public ResidualModel {
public:
    bool bad{};
    XY predict(const Window&) override {
        return {0.0, bad ? std::numeric_limits<double>::quiet_NaN() : 0.25};
    }
};

void causality() {
    Lateral residual;
    Estimator estimator(Mode::ridge, &residual);
    const auto heading = [](double yaw, double wz) -> Gyro {
        return {wz, {std::cos(yaw / 2), 0.0, 0.0, std::sin(yaw / 2)}};
    };
    Input input{{1.0, 0.0}, heading(3.12, 0.4), heading(-3.12, 0.6), {2.0, 4.0}, {4.0, 8.0}};
    estimator.command(tick_ns, {7.0, 2.0});
    estimator.gyro(2 * tick_ns, heading(0.0, 2.0));

    const auto start = feed(estimator, tick_ns, input);
    check(start.vx == -std::expm1(-dt / 0.30) && start.wz == 0.5
          && start.reason == Fallback::warm_up && start.fallbacks == 1
          && start.yaw > std::numbers::pi, "Causal hold, two-sample mean, or unwrap failed");
    // Discard the future test message by consuming a duplicate at its acquisition time.
    const auto duplicate = feed(estimator, 2 * tick_ns, input);
    check(duplicate.reason == Fallback::missing_pair && duplicate.fallbacks == 2,
          "Duplicate sample should break the history");

    Estimate previous{};
    for (Stamp n = 3; n <= 12; ++n) {
        const auto estimate = feed(estimator, n * tick_ns, input);
        check(estimate.window_valid == (n == 12), "Warm-up must take ten consecutive valid ticks");
        if (n == 12) {
            const double dy = dt * (std::sin(estimate.yaw) * estimate.vx + std::cos(estimate.yaw) * estimate.vy);
            check(estimate.reason == Fallback::none && estimate.vy == 0.25 &&
                  std::abs((estimate.y - previous.y) - dy) < 1e-12, "Lateral pose integration failed");
            check(estimator.window()[2] == 3.0 && estimator.window()[3] == 6.0,
                  "LIA pair was not averaged exactly");
        }
        previous = estimate;
    }

    estimator.gyro(13 * tick_ns, input.second);
    estimator.acceleration(13 * tick_ns, input.lia_second);
    const auto gap = estimator.step(13 * tick_ns);
    check(gap.reason == Fallback::missing_pair && gap.vy == 0.0 && gap.fallbacks == previous.fallbacks + 1,
          "A missing acquisition sample should cause observable nominal fallback");
    estimator.acceleration(13 * tick_ns - sample_ns, input.lia_first);
    for (Stamp n = 14; n <= 23; ++n) {
        const auto estimate = feed(estimator, n * tick_ns, input);
        check(estimate.window_valid == (n == 23), "Gap recovery must take ten consecutive valid ticks");
    }
    residual.bad = true;
    const auto bad_output = feed(estimator, 24 * tick_ns, input);
    check(bad_output.reason == Fallback::inference && bad_output.vy == 0.0, "Invalid inference should fall back");

    input.lia_second[0] = std::numeric_limits<double>::infinity();
    const auto bad_pair = feed(estimator, 25 * tick_ns, input);
    check(bad_pair.reason == Fallback::invalid_imu && std::isfinite(bad_pair.vx),
          "Nonfinite LIA should invalidate the tick");
    input.cmd.speed = std::numeric_limits<double>::quiet_NaN();
    const auto bad_command = feed(estimator, 26 * tick_ns, input);
    check(bad_command.reason == Fallback::invalid_command && std::isfinite(bad_command.vx),
          "Nonfinite command should fall back");
}

void timing(const Path& root, const Json& reference) {
    constexpr int warm_up = 500, timed = 10'000;
    const auto representative = inputs(reference["trajectories"][0]);
    std::cout << "{\"ort\":\"" << ort_version() << "\",\"warm_up\":" << warm_up
              << ",\"timed_ticks\":" << timed << ",\"samples_ns\":{";
    for (std::size_t i = 0; i < modes.size(); ++i) {
        auto residual = model(modes[i], root);
        Estimator estimator(modes[i], residual.get());
        std::vector<std::int64_t> elapsed(timed);
        for (int tick = 0; tick < warm_up + timed; ++tick) {
            const auto& input = representative[tick % representative.size()];
            const auto start = std::chrono::steady_clock::now();
            const auto estimate = feed(estimator, (tick + 1) * tick_ns, input);
            const auto stop = std::chrono::steady_clock::now();
            if (tick >= warm_up) {
                check(estimate.reason == Fallback::none && (modes[i] == Mode::nominal || estimate.window_valid),
                      "Timed learned tick fell back");
                elapsed[tick - warm_up] = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
            }
        }
        if (i) std::cout << ',';
        std::cout << '"' << mode_names[i] << "\":[";
        for (std::size_t j = 0; j < elapsed.size(); ++j) {
            if (j) std::cout << ',';
            std::cout << elapsed[j];
        }
        std::cout << ']';
    }
    std::cout << "}}\n";
}

}

int main(int argc, char** argv) {
    try {
        check(argc >= 2, "Expected a contract action");
        std::cout << std::setprecision(17);
        const std::string_view action = argv[1];
        if (action == "causality") {
            causality();
        } else {
            check(argc == 3, "Expected path to fixtures");
            const auto reference = read_reference(argv[2]);
            if (action == "parity") {
                parity(argv[2], reference);
            } else if (action == "timing") {
                timing(argv[2], reference);
            } else {
                throw std::runtime_error("Unknown contract action");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
