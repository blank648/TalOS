#include <chrono>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

class DummyPingNode : public rclcpp::Node {
public:
  DummyPingNode() : Node("dummy_ping_node"), count_(0) {
    // C++20 check at compile-time
    static_assert(__cplusplus >= 202002L, "C++20 standard is required!");

    publisher_ = this->create_publisher<std_msgs::msg::String>("/dummy_ping", 10);
    timer_ = this->create_wall_timer(
        200ms, std::bind(&DummyPingNode::timer_callback, this));
    RCLCPP_INFO(this->get_logger(), "DummyPingNode (C++20) pornit la 5 Hz!");
  }

private:
  void timer_callback() {
    auto message = std_msgs::msg::String();
    message.data = "TalOS Ping #" + std::to_string(count_++);
    publisher_->publish(message);
  }

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
  size_t count_;
};

int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DummyPingNode>());
  rclcpp::shutdown();
  return 0;
}
