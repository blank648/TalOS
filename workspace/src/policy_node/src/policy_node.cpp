// Sprint 1 stub: consumes /talos/obs, publishes (v, delta) = (0, 0) at 50 Hz. No ONNX (S1-21 is CUT).
#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <talos_msgs/msg/observation.hpp>

#include <chrono>

class PolicyNode : public rclcpp::Node {
public:
    PolicyNode() : Node("policy_node") {
        const double rate = declare_parameter("rate_hz", 50.0);
        pub_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/talos/cmd_policy", 10);
        sub_ = create_subscription<talos_msgs::msg::Observation>(
            "/talos/obs", 10, [this](talos_msgs::msg::Observation::SharedPtr) { have_obs_ = true; });
        timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::duration<double>(1.0 / rate)),
                                   [this] {
                                       if (!have_obs_) return;
                                       ackermann_msgs::msg::AckermannDriveStamped cmd;
                                       cmd.header.stamp = now();
                                       cmd.header.frame_id = "base_link";
                                       cmd.drive.speed = 0.0F;
                                       cmd.drive.steering_angle = 0.0F;
                                       pub_->publish(cmd);
                                   });
    }

private:
    bool have_obs_ = false;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr pub_;
    rclcpp::Subscription<talos_msgs::msg::Observation>::SharedPtr sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PolicyNode>());
    rclcpp::shutdown();
    return 0;
}
