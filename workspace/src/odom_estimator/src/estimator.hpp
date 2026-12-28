#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string_view>

namespace odom_estimator {

using Stamp = std::int64_t;
inline constexpr Stamp sample_ns = 10'000'000;
inline constexpr Stamp tick_ns = 2 * sample_ns;
inline constexpr double dt = 0.020;
inline constexpr std::size_t history = 10;
using Sample = std::array<double, 5>;
using Window = std::array<double, history * Sample{}.size()>;
using XY = std::array<double, 2>;

enum class Mode { nominal, ridge, mlp };
Mode parse_mode(std::string_view value);

enum class Fallback { none, missing_command, invalid_command, missing_pair, invalid_imu,
                      warm_up, inference, count };
std::string_view reason_name(Fallback reason);

struct Command { double speed, steering; };
struct Gyro {
    double wz;
    std::array<double, 4> quaternion;  // w, x, y, z
};

struct Estimate {
    double vx{}, vy{}, wz{}, x{}, y{}, yaw{};
    XY residual{};
    Fallback reason{Fallback::none};
    std::uint64_t fallbacks{};
    bool window_valid{};
};

class ResidualModel {
public:
    virtual ~ResidualModel() = default;
    virtual XY predict(const Window& window) = 0;
};

class Estimator {
public:
    explicit Estimator(Mode mode, ResidualModel* model = nullptr, double tau_v = 0.30,
                       double wheelbase = 0.180, bool use_imu = true);

    void command(Stamp stamp, Command sample);
    void gyro(Stamp stamp, Gyro sample);
    void acceleration(Stamp stamp, XY sample);
    Estimate step(Stamp end);
    const Window& window() const { return window_; }
    void reset_clock();

private:
    template<class T>
    using SensorQueue = std::map<Stamp, std::optional<T>>;
    const Mode mode_;
    ResidualModel* const model_;
    const double alpha_, wheelbase_;
    const bool use_imu_;
    std::map<Stamp, Command> commands_;
    SensorQueue<Gyro> gyros_;
    SensorQueue<XY> accelerations_;
    std::optional<Stamp> last_end_;
    std::optional<Command> held_command_;
    std::optional<double> imu_yaw_;
    Window window_{};
    std::size_t valid_ticks_{};
    double speed_command_{}, nominal_speed_{}, x_{}, y_{}, yaw_{};
    std::uint64_t fallbacks_{};
};

}
