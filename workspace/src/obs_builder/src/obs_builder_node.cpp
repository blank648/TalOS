// obs_builder: single consumer of talos_core::build_obs56 (contract ROS-1 / OBS-1).
#include "five_way_neighbors.hpp"

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <talos_msgs/msg/observation.hpp>
#include <talos_msgs/msg/v2_v_state_array.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "talos_core/obs.hpp"

using namespace std::chrono_literals;
namespace tc = talos_core;

namespace {
int64_t ns(const builtin_interfaces::msg::Time& t) { return int64_t(t.sec) * 1000000000LL + t.nanosec; }
double yaw_of(const geometry_msgs::msg::Quaternion& q) {
    return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}
// Latest entry whose stamp <= t (or the oldest one if none qualifies).
template <class T>
const T* at_or_before(const std::deque<T>& hist, int64_t t) {
    const T* best = nullptr;
    for (const auto& e : hist) {
        if (ns(e.header.stamp) <= t) best = &e;
    }
    return best ? best : (hist.empty() ? nullptr : &hist.front());
}
}  // namespace

class ObsBuilder : public rclcpp::Node {
public:
    ObsBuilder() : Node("obs_builder") {
        ego_id_ = declare_parameter("ego_id", 0);
        rate_hz_ = declare_parameter("rate_hz", 50.0);
        const auto topology = declare_parameter<std::string>("topology", "4way");
        if (topology != "4way" && topology != "3way" && topology != "5way") {
            throw std::invalid_argument("topology must be 4way, 3way or 5way");
        }
        five_way_ = topology == "5way";
        map_.b = declare_parameter("map_b", five_way_ ? 2.00 : map_.b);
        map_.w = declare_parameter("map_w", map_.w);
        map_.chassis_offset = declare_parameter("chassis_offset", map_.chassis_offset);
        map_.length = declare_parameter("chassis_length", map_.length);
        map_.width = declare_parameter("chassis_width", map_.width);
        r_min_ = declare_parameter("r_min", 0.05);
        r_max_ = declare_parameter("r_max", 6.0);

        pub_ = create_publisher<talos_msgs::msg::Observation>("/talos/obs", 10);
        sub_scan_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/talos/scan_composed", rclcpp::SensorDataQoS(),
            [this](sensor_msgs::msg::LaserScan::SharedPtr m) { pending_scan_ = *m; wait_ticks_ = 0; });
        sub_pose_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/talos/pose", 10, [this](geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr m) {
                poses_.push_back(*m);
                if (poses_.size() > 100) poses_.pop_front();
            });
        sub_v2v_ = create_subscription<talos_msgs::msg::V2VStateArray>(
            "/talos/v2v", 10, [this](talos_msgs::msg::V2VStateArray::SharedPtr m) {
                v2v_.push_back(*m);
                if (v2v_.size() > 100) v2v_.pop_front();
            });
        sub_goal_ = create_subscription<geometry_msgs::msg::PoseStamped>(
            "/talos/goal", rclcpp::QoS(1).reliable().transient_local(),
            [this](geometry_msgs::msg::PoseStamped::SharedPtr m) { goal_ = *m; });
        sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
            "/talos/odom_est", 10, [this](nav_msgs::msg::Odometry::SharedPtr m) {
                const auto& t = m->twist.twist;
                proprio_[0] = t.linear.x;
                proprio_[1] = t.linear.y;
                proprio_[2] = t.angular.z;
            });
        sub_cmd_ = create_subscription<ackermann_msgs::msg::AckermannDriveStamped>(
            "/talos/cmd_applied", 10, [this](ackermann_msgs::msg::AckermannDriveStamped::SharedPtr m) {
                proprio_[3] = m->drive.speed;
                proprio_[4] = m->drive.steering_angle;
            });
        timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::duration<double>(1.0 / rate_hz_)),
                                   [this] { tick(); });
    }

private:
    void recompute_geometry() {
        if (!pending_scan_ || poses_.empty() || v2v_.empty() || !goal_) return;
        const auto& scan = *pending_scan_;
        const int64_t t = ns(scan.header.stamp);
        // Wait (<= 5 ticks) until pose/V2V at least as new as the scan have arrived.
        const bool fresh = ns(poses_.back().header.stamp) >= t && ns(v2v_.back().header.stamp) >= t;
        if (!fresh && ++wait_ticks_ <= 5) return;

        const auto* pose = at_or_before(poses_, t);
        const auto* states = at_or_before(v2v_, t);
        tc::Agent ego{ego_id_, {pose->pose.pose.position.x, pose->pose.pose.position.y,
                                yaw_of(pose->pose.pose.orientation)}, proprio_[0]};
        std::vector<tc::Agent> others;
        for (const auto& s : states->states) {
            if (static_cast<int>(s.agent_id) == ego_id_) {
                ego.speed = s.v;
            } else {
                others.push_back({static_cast<int>(s.agent_id), {s.x, s.y, s.theta}, s.v});
            }
        }
        tc::Scan360 phys;
        phys.fill(r_max_);
        const double inc = scan.angle_increment;
        if (scan.ranges.size() == 360 && std::abs(inc - M_PI / 180.0) < 1e-6 && std::abs(scan.angle_min) < 1e-6) {
            for (std::size_t i = 0; i < 360; ++i) {
                const double r = scan.ranges[i];
                phys[i] = std::isfinite(r) ? std::clamp(r, r_min_, r_max_) : r_max_;
            }
        } else {
            std::vector<double> ranges(scan.ranges.begin(), scan.ranges.end());
            phys = tc::resample_to_360(ranges, scan.angle_min, inc, r_min_, r_max_);
        }
        tc::Scan360 virt;  // sim_bridge already supplies the composed scan; nothing virtual to add.
        virt.fill(r_max_);
        const tc::Pose2D goal{goal_->pose.position.x, goal_->pose.position.y, yaw_of(goal_->pose.orientation)};
        auto builder_map = map_;
        if (five_way_) {
            others = obs_builder::select_five_way_neighbors(ego, others, map_);
            // Disable cardinal lane filtering after applying the pentagon's lane rules.
            builder_map.b = 1e6;
        }
        const auto result = tc::build_obs56(ego, others, builder_map, goal, proprio_, phys, virt, r_max_);
        geometry_ = result.values;
        stamp_scan_ = scan.header.stamp;
        have_geometry_ = true;
        pending_scan_.reset();
    }

    void tick() {
        recompute_geometry();
        if (!have_geometry_) return;
        talos_msgs::msg::Observation msg;
        for (int i = 0; i < 5; ++i) msg.data[i] = static_cast<float>(proprio_[i]);
        for (int i = 5; i < 56; ++i) msg.data[i] = static_cast<float>(geometry_[i]);
        msg.obs_version = std::string(tc::Obs56Result::obs_version);
        msg.stamp_scan = stamp_scan_;
        pub_->publish(msg);
    }

    int ego_id_;
    double rate_hz_, r_min_, r_max_;
    bool five_way_;
    tc::MapSpec map_;
    std::array<double, 5> proprio_{};
    std::array<double, 56> geometry_{};
    bool have_geometry_ = false;
    int wait_ticks_ = 0;
    builtin_interfaces::msg::Time stamp_scan_;
    std::optional<sensor_msgs::msg::LaserScan> pending_scan_;
    std::optional<geometry_msgs::msg::PoseStamped> goal_;
    std::deque<geometry_msgs::msg::PoseWithCovarianceStamped> poses_;
    std::deque<talos_msgs::msg::V2VStateArray> v2v_;

    rclcpp::Publisher<talos_msgs::msg::Observation>::SharedPtr pub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_scan_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr sub_pose_;
    rclcpp::Subscription<talos_msgs::msg::V2VStateArray>::SharedPtr sub_v2v_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr sub_goal_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
    rclcpp::Subscription<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr sub_cmd_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ObsBuilder>());
    rclcpp::shutdown();
    return 0;
}
