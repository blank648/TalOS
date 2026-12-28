#include "estimator.hpp"
#include "models.hpp"

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include <cmath>

namespace odom_estimator {
namespace {

using Cmd = ackermann_msgs::msg::AckermannDriveStamped;
using Imu = sensor_msgs::msg::Imu;
using Lia = geometry_msgs::msg::Vector3Stamped;
using Odom = nav_msgs::msg::Odometry;
using Diagnostics = diagnostic_msgs::msg::DiagnosticArray;
using Status = diagnostic_msgs::msg::DiagnosticStatus;

constexpr Stamp ns_per_second = 1'000'000'000;

std::optional<Stamp> stamp(const builtin_interfaces::msg::Time& header) {
    if (header.sec < 0 || header.nanosec >= ns_per_second) {
        return std::nullopt;
    }
    return static_cast<Stamp>(header.sec) * ns_per_second + header.nanosec;
}

class OdomEstimator final : public rclcpp::Node {
public:
    OdomEstimator() : Node("odom_estimator") {
        const auto mode = parse_mode(setting("mode", std::string("nominal")));
        const auto tau_v = setting("tau_v", 0.30);
        const auto wheelbase = setting("wheelbase_L", 0.180);
        const auto use_imu = setting("use_imu", true);
        const double rate = setting("rate_hz", 50.0);
        origin_ = setting<Stamp>("tick_origin_ns", -1);
        if (rate != 50.0 || origin_ < -1) {
            throw std::invalid_argument("rate_hz must be 50 and tick_origin_ns must be at least -1");
        }
        const auto norm = setting("norm_path", std::string{});
        const auto ridge = setting("ridge_path", std::string{});
        const auto mlp = setting("mlp_path", std::string{});
        const auto metadata = setting("mlp_metadata_path", std::string{});
        if (mode == Mode::ridge) {
            model_ = load_ridge(ridge, norm);
        } else if (mode == Mode::mlp) {
            model_ = load_mlp(mlp, metadata, norm);
        }
        estimator_ = std::make_unique<Estimator>(mode, model_.get(), tau_v, wheelbase, use_imu);
        odometry_ = create_publisher<Odom>("/talos/odom_est", rclcpp::QoS(10).reliable());
        diagnostics_ = create_publisher<Diagnostics>("/talos/odom_est/diagnostics", rclcpp::QoS(10).reliable());
        command_ = create_subscription<Cmd>("/talos/cmd_applied", rclcpp::QoS(10).reliable(),
            [this](const Cmd& msg) {
                if (const auto time = stamp(msg.header.stamp)) {
                    estimator_->command(*time, {msg.drive.speed, msg.drive.steering_angle});
                }
            });
        if (use_imu) {
            gyro_ = create_subscription<Imu>("/imu/data", rclcpp::SensorDataQoS(), [this](const Imu& msg) {
                if (const auto time = stamp(msg.header.stamp)) {
                    if (origin_ < 0 && !sensor_origin_) {
                        sensor_origin_ = *time;
                    }
                    const auto& q = msg.orientation;
                    estimator_->gyro(*time, {msg.angular_velocity.z, {q.w, q.x, q.y, q.z}});
                }
            });
            acceleration_ = create_subscription<Lia>("/imu/linear_accel", rclcpp::SensorDataQoS(),
                [this](const Lia& msg) {
                    if (const auto time = stamp(msg.header.stamp)) {
                        estimator_->acceleration(*time, {msg.vector.x, msg.vector.y});
                    }
                });
        }
        timer_ = create_wall_timer(std::chrono::milliseconds(5), [this] { tick(); });
    }

private:
    template<class T>
    T setting(const std::string& name, const T& default_value) {
        rcl_interfaces::msg::ParameterDescriptor descriptor;
        descriptor.read_only = true;
        return declare_parameter<T>(name, default_value, descriptor);
    }

    void tick() {
        const auto now_ns = now().nanoseconds();
        if (last_now_ && now_ns < *last_now_) {
            estimator_->reset_clock();
            last_tick_.reset();
            sensor_origin_.reset();
        }
        last_now_ = now_ns;
        // Allow a fixed transport grace period. Header stamps determine every
        // pairing, held command and published tick, independent of receipt time.
        const Stamp origin = origin_ >= 0 ? origin_ : sensor_origin_.value_or(0);
        const Stamp cutoff = now_ns - sample_ns;
        if (cutoff < origin) {
            return;
        }
        const Stamp latest = cutoff - (cutoff - origin) % tick_ns;
        Stamp next = latest;
        if (last_tick_) {
            if (latest <= *last_tick_) {
                return;
            }
            // Bound catch-up after an executor pause and preserve the lattice.
            constexpr Stamp catch_up = 3 * tick_ns;
            next = std::max(latest - catch_up, latest - (latest - *last_tick_ - 1) / tick_ns * tick_ns);
        }
        for (; next <= latest; next += tick_ns) {
            publish(next, estimator_->step(next));
            last_tick_ = next;
        }
    }

    void publish(Stamp end, const Estimate& estimate) {
        Odom msg;
        msg.header.stamp = rclcpp::Time(end);
        msg.header.frame_id = "odom";
        msg.child_frame_id = "base_link";
        msg.pose.pose.position.x = estimate.x;
        msg.pose.pose.position.y = estimate.y;
        msg.pose.pose.orientation.z = std::sin(estimate.yaw / 2.0);
        msg.pose.pose.orientation.w = std::cos(estimate.yaw / 2.0);
        msg.twist.twist.linear.x = estimate.vx;
        msg.twist.twist.linear.y = estimate.vy;
        msg.twist.twist.angular.z = estimate.wz;
        odometry_->publish(msg);

        Diagnostics diagnostics;
        diagnostics.header = msg.header;
        auto& status = diagnostics.status.emplace_back();
        status.name = "odom_estimator";
        status.hardware_id = "base_link";
        status.level = estimate.reason == Fallback::none ? Status::OK : Status::WARN;
        status.message = reason_name(estimate.reason);
        auto& count = status.values.emplace_back();
        count.key = "nominal_fallback_ticks";
        count.value = std::to_string(estimate.fallbacks);
        diagnostics_->publish(diagnostics);
    }

    Stamp origin_;
    std::optional<Stamp> sensor_origin_, last_tick_, last_now_;
    std::unique_ptr<ResidualModel> model_;
    std::unique_ptr<Estimator> estimator_;
    rclcpp::Publisher<Odom>::SharedPtr odometry_;
    rclcpp::Publisher<Diagnostics>::SharedPtr diagnostics_;
    rclcpp::Subscription<Cmd>::SharedPtr command_;
    rclcpp::Subscription<Imu>::SharedPtr gyro_;
    rclcpp::Subscription<Lia>::SharedPtr acceleration_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}
}

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    try {
        rclcpp::spin(std::make_shared<odom_estimator::OdomEstimator>());
    } catch (const std::exception& error) {
        RCLCPP_FATAL(rclcpp::get_logger("odom_estimator"), "%s", error.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
