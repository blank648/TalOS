// odom_estimator: Sprint 1 supports mode "nominal" (first-order speed lag, kinematic bicycle).
#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include <chrono>
#include <cmath>

class OdomEstimator : public rclcpp::Node {
public:
    OdomEstimator() : Node("odom_estimator") {
        mode_ = declare_parameter("mode", std::string("nominal"));
        tau_v_ = declare_parameter("tau_v", 0.30);
        wheelbase_ = declare_parameter("wheelbase_L", 0.180);
        rate_hz_ = declare_parameter("rate_hz", 50.0);
        use_imu_ = declare_parameter("use_imu", true);
        if (mode_ != "nominal") {
            RCLCPP_WARN(get_logger(), "mode '%s' not available in Sprint 1; using nominal", mode_.c_str());
        }
        pub_ = create_publisher<nav_msgs::msg::Odometry>("/talos/odom_est", 10);
        sub_cmd_ = create_subscription<ackermann_msgs::msg::AckermannDriveStamped>(
            "/talos/cmd_applied", 10, [this](ackermann_msgs::msg::AckermannDriveStamped::SharedPtr m) {
                v_cmd_ = m->drive.speed;
                delta_cmd_ = m->drive.steering_angle;
            });
        sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
            "/imu/data", rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::Imu::SharedPtr m) {
                imu_wz_ = m->angular_velocity.z;
                imu_stamp_ = now();
                have_imu_ = true;
            });
        timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::duration<double>(1.0 / rate_hz_)),
                                   [this] { step(); });
    }

private:
    void step() {
        const double dt = 1.0 / rate_hz_;
        v_ += dt / tau_v_ * (v_cmd_ - v_);  // first-order lag (tau_v)
        double wz = v_ * std::tan(delta_cmd_) / wheelbase_;
        if (use_imu_ && have_imu_ && (now() - imu_stamp_).seconds() < 0.1) wz = imu_wz_;
        yaw_ += wz * dt;
        x_ += v_ * std::cos(yaw_) * dt;
        y_ += v_ * std::sin(yaw_) * dt;
        nav_msgs::msg::Odometry o;
        o.header.stamp = now();
        o.header.frame_id = "odom";
        o.child_frame_id = "base_link";
        o.pose.pose.position.x = x_;
        o.pose.pose.position.y = y_;
        o.pose.pose.orientation.z = std::sin(yaw_ / 2);
        o.pose.pose.orientation.w = std::cos(yaw_ / 2);
        o.twist.twist.linear.x = v_;
        o.twist.twist.linear.y = 0.0;
        o.twist.twist.angular.z = wz;
        pub_->publish(o);
    }

    std::string mode_;
    double tau_v_, wheelbase_, rate_hz_;
    bool use_imu_, have_imu_ = false;
    double v_cmd_ = 0, delta_cmd_ = 0, v_ = 0, x_ = 0, y_ = 0, yaw_ = 0, imu_wz_ = 0;
    rclcpp::Time imu_stamp_{0, 0, RCL_ROS_TIME};
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_;
    rclcpp::Subscription<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr sub_cmd_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<OdomEstimator>());
    rclcpp::shutdown();
    return 0;
}
