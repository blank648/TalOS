#include "estimator.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <ranges>
#include <stdexcept>

namespace odom_estimator {
namespace {

template<class Range>
bool finite(const Range& values) {
    return std::ranges::all_of(values, [](double value) { return std::isfinite(value); });
}

template<class T>
void enqueue(std::map<Stamp, std::optional<T>>& queue, Stamp stamp, T value) {
    // A duplicate acquisition identity cannot form an exact pair.
    auto [it, inserted] = queue.try_emplace(stamp, value);
    if (!inserted) {
        it->second.reset();
    }
    constexpr std::size_t capacity = 256;
    if (queue.size() > capacity) {
        queue.erase(queue.begin());
    }
}

template<class T>
const T* exact(const std::map<Stamp, std::optional<T>>& queue, Stamp stamp) {
    const auto it = queue.find(stamp);
    return it != queue.end() && it->second ? &*it->second : nullptr;
}

std::optional<double> quaternion_yaw(const Gyro& gyro) {
    const auto& [w, x, y, z] = gyro.quaternion;
    const double norm = std::sqrt(w*w + x*x + y*y + z*z);
    if (!std::isfinite(norm) || std::abs(norm - 1.0) > 1e-12) {
        return std::nullopt;
    }
    return std::atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z));
}

}

Mode parse_mode(std::string_view value) {
    if (value == "nominal") return Mode::nominal;
    if (value == "ridge") return Mode::ridge;
    if (value == "mlp") return Mode::mlp;
    throw std::invalid_argument("mode must be nominal, ridge, or mlp");
}

std::string_view reason_name(Fallback reason) {
    constexpr std::array<std::string_view, static_cast<std::size_t>(Fallback::count)> names{
        "none", "missing_command", "invalid_command", "missing_or_stale_pair", "invalid_imu",
        "warm_up", "inference"
    };
    return names.at(static_cast<std::size_t>(reason));
}

Estimator::Estimator(Mode mode, ResidualModel* model, double tau_v, double wheelbase, bool use_imu)
    : mode_(mode), model_(model), alpha_(-std::expm1(-dt / tau_v)), wheelbase_(wheelbase), use_imu_(use_imu) {
    if (!std::isfinite(tau_v) || tau_v <= 0.0 || !std::isfinite(wheelbase) || wheelbase <= 0.0) {
        throw std::invalid_argument("tau_v and wheelbase_L must be positive and finite");
    }
    if (mode_ != Mode::nominal && (!model_ || !use_imu_ || tau_v != 0.30)) {
        throw std::invalid_argument("learned modes require a model, IMU and tau_v=0.30");
    }
}

void Estimator::command(Stamp stamp, Command sample) {
    if (!last_end_ || stamp > *last_end_ - tick_ns) {
        commands_.insert_or_assign(stamp, sample);
        constexpr std::size_t capacity = 128;
        if (commands_.size() > capacity) {
            commands_.erase(commands_.begin());
        }
    }
}

void Estimator::gyro(Stamp stamp, Gyro sample) {
    if (use_imu_ && (!last_end_ || stamp > *last_end_)) {
        enqueue(gyros_, stamp, sample);
    }
}

void Estimator::acceleration(Stamp stamp, XY sample) {
    if (use_imu_ && (!last_end_ || stamp > *last_end_)) {
        enqueue(accelerations_, stamp, sample);
    }
}

void Estimator::reset_clock() {
    commands_.clear();
    gyros_.clear();
    accelerations_.clear();
    last_end_.reset();
    held_command_.reset();
    imu_yaw_.reset();
    valid_ticks_ = 0;
    speed_command_ = 0.0;
}

Estimate Estimator::step(Stamp end) {
    if (end < 0 || (last_end_ && end <= *last_end_)) {
        throw std::invalid_argument("the acquisition tick clock must increase");
    }
    if (last_end_ && end - *last_end_ != tick_ns) {
        valid_ticks_ = 0;
    }
    last_end_ = end;
    const auto command_end = commands_.upper_bound(end - tick_ns);
    if (command_end != commands_.begin()) {
        held_command_ = std::prev(command_end)->second;
        commands_.erase(commands_.begin(), command_end);
    }
    const bool command_valid = held_command_ && finite(XY{held_command_->speed, held_command_->steering});
    if (command_valid) {
        speed_command_ = held_command_->speed;
    }
    const double next_speed = nominal_speed_ + alpha_ * (speed_command_ - nominal_speed_);
    if (std::isfinite(next_speed)) {
        nominal_speed_ = next_speed;
    }

    const Gyro* gyro_first = exact(gyros_, end - sample_ns);
    const Gyro* gyro_second = exact(gyros_, end);
    const XY* lia_first = exact(accelerations_, end - sample_ns);
    const XY* lia_second = exact(accelerations_, end);
    const bool paired = gyro_first && gyro_second && lia_first && lia_second;
    const bool gyro_valid = gyro_first && gyro_second && finite(XY{gyro_first->wz, gyro_second->wz});
    const auto gyro_end = gyros_.upper_bound(end);
    for (auto it = gyros_.begin(); it != gyro_end; ++it) {
        if (it->second) {
            if (const auto heading = quaternion_yaw(*it->second)) {
                constexpr double two_pi = 2.0 * std::numbers::pi;
                imu_yaw_ = imu_yaw_ ? *imu_yaw_ + std::remainder(*heading - *imu_yaw_, two_pi) : *heading;
            }
        }
    }
    const bool imu_valid = paired && gyro_valid && finite(*lia_first) && finite(*lia_second) && imu_yaw_;

    Estimate out;
    out.vx = nominal_speed_;
    const double steering = command_valid ? held_command_->steering : 0.0;
    const double bicycle_wz = nominal_speed_ * std::tan(steering) / wheelbase_;
    out.wz = gyro_valid ? std::midpoint(gyro_first->wz, gyro_second->wz)
                       : (std::isfinite(bicycle_wz) ? bicycle_wz : 0.0);
    if (mode_ != Mode::nominal) {
        if (!command_valid || !imu_valid) {
            valid_ticks_ = 0;
            if (!held_command_) {
                out.reason = Fallback::missing_command;
            } else if (!command_valid) {
                out.reason = Fallback::invalid_command;
            } else {
                out.reason = paired ? Fallback::invalid_imu : Fallback::missing_pair;
            }
        } else {
            const Sample sample{held_command_->speed, steering,
                                std::midpoint((*lia_first)[0], (*lia_second)[0]),
                                std::midpoint((*lia_first)[1], (*lia_second)[1]), out.wz};
            std::move(window_.begin() + sample.size(), window_.end(), window_.begin());
            std::ranges::copy(sample, window_.end() - sample.size());
            valid_ticks_ = std::min(history, valid_ticks_ + 1);
            out.window_valid = valid_ticks_ == history;
            out.reason = out.window_valid ? Fallback::none : Fallback::warm_up;
            if (out.window_valid) {
                try {
                    const auto residual = model_->predict(window_);
                    if (finite(residual) && std::isfinite(out.vx + residual[0])) {
                        out.residual = residual;
                        out.vx += residual[0];
                        out.vy = residual[1];
                    } else {
                        out.reason = Fallback::inference;
                    }
                } catch (const std::exception&) {
                    out.reason = Fallback::inference;
                }
            }
        }
    }
    gyros_.erase(gyros_.begin(), gyro_end);
    accelerations_.erase(accelerations_.begin(), accelerations_.upper_bound(end));

    const double next_yaw = gyro_valid && imu_yaw_ ? *imu_yaw_ : yaw_ + dt * out.wz;
    if (std::isfinite(next_yaw)) {
        yaw_ = next_yaw;
    }
    const double c = std::cos(yaw_);
    const double s = std::sin(yaw_);
    const double next_x = x_ + (c * out.vx - s * out.vy) * dt;
    const double next_y = y_ + (s * out.vx + c * out.vy) * dt;
    if (finite(XY{next_x, next_y})) {
        x_ = next_x;
        y_ = next_y;
    }
    out.x = x_;
    out.y = y_;
    out.yaw = yaw_;
    out.fallbacks = fallbacks_ += out.reason != Fallback::none;
    return out;
}

}
