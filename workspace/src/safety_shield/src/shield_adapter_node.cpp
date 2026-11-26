// shield_adapter_node: PASSTHROUGH forwards /talos/cmd_policy -> /talos/cmd_applied at 50 Hz
// and publishes /talos/shield/status (mode PASSTHROUGH in Sprint 1).
#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <talos_msgs/msg/shield_status.hpp>

#include <chrono>
#include <optional>

class ShieldAdapterNode : public rclcpp::Node {
public:
    ShieldAdapterNode() : Node("shield_adapter_node") {
        const double rate = declare_parameter("rate_hz", 50.0);
        pub_cmd_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/talos/cmd_applied", 10);
        pub_status_ = create_publisher<talos_msgs::msg::ShieldStatus>("/talos/shield/status", 10);
        sub_ = create_subscription<ackermann_msgs::msg::AckermannDriveStamped>(
            "/talos/cmd_policy", 10,
            [this](ackermann_msgs::msg::AckermannDriveStamped::SharedPtr m) { last_ = *m; });
        timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::duration<double>(1.0 / rate)),
                                   [this] { tick(); });
    }

private:
    void tick() {
        talos_msgs::msg::ShieldStatus st;
        st.header.stamp = now();
        st.mode = "PASSTHROUGH";
        st.veto = false;
        pub_status_->publish(st);
        if (!last_) return;
        auto out = *last_;
        out.header.stamp = now();
        pub_cmd_->publish(out);
    }

    std::optional<ackermann_msgs::msg::AckermannDriveStamped> last_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr pub_cmd_;
    rclcpp::Publisher<talos_msgs::msg::ShieldStatus>::SharedPtr pub_status_;
    rclcpp::Subscription<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ShieldAdapterNode>());
    rclcpp::shutdown();
    return 0;
}
