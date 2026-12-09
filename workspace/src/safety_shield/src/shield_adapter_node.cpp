#include "shield_ros.hpp"

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <talos_msgs/msg/shield_status.hpp>

#ifdef TALOS_AEGIS_CORE_AVAILABLE
#include <talos_msgs/msg/exit_ack.hpp>
#include <talos_msgs/msg/lease.hpp>
#include <talos_msgs/srv/lease_request.hpp>
#include <talos_msgs/srv/try_cross.hpp>
#endif

#include <chrono>
#include <optional>

class ShieldAdapterNode : public rclcpp::Node {
public:
    ShieldAdapterNode() : Node("shield_adapter_node") {
        const double rate = declare_parameter("rate_hz", 50.0);
        const auto mode = declare_parameter<std::string>("mode", "passthrough");
        if (mode != "aegis" && mode != "passthrough") {
            throw std::invalid_argument("mode must be aegis or passthrough");
        }
        const double margin = declare_parameter("stop_veto_margin_m", 0.05);
        if (!std::isfinite(margin) || margin < 0) {
            throw std::invalid_argument("stop_veto_margin_m must be finite and nonnegative");
        }
        if (!std::isfinite(rate) || rate <= 0) {
            throw std::invalid_argument("rate_hz must be finite and positive");
        }
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        if (mode == "aegis") {
            init_aegis(margin);
        }
#else
        if (mode == "aegis") {
            RCLCPP_WARN(get_logger(), "AEGIS core absent, using PASSTHROUGH");
        }
#endif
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
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        if (aegis_mode_) {
            st.mode = "AEGIS";
            if (occupied_ && lease_) {
                st.lease = *lease_;
            }
            if (!occupied_ && !exited_) {
                const auto stop_distance_m = pose_
                    ? std::optional{talos_core::IntersectionGeometry::front_to_stop_line(entry_arm_, *pose_)}
                    : std::nullopt;
                st.veto = !stop_distance_m || *stop_distance_m <= stop_veto_margin_m_;
                if (stop_distance_m) {
                    if (lease_ && st.veto && last_ && last_->drive.speed > 0) {
                        try_cross();
                    } else if (!lease_ && *stop_distance_m <= talos_core::IntersectionGeometry::d_app + 1e-12) {
                        request_lease();
                    }
                }
            }
        }
#endif
        pub_status_->publish(st);
        if (!last_) return;
        auto out = *last_;
        out.header.stamp = st.header.stamp;
        if (st.veto) {
            out.drive.speed = 0.0;
        }
        pub_cmd_->publish(out);
    }

#ifdef TALOS_AEGIS_CORE_AVAILABLE
    using Lease = talos_msgs::msg::Lease;
    using LeaseRequest = talos_msgs::srv::LeaseRequest;
    using TryCross = talos_msgs::srv::TryCross;

    void init_aegis(double margin) {
        aegis_mode_ = true;
        stop_veto_margin_m_ = margin;
        ego_id_ = safety_shield::agent_id(declare_parameter("ego_id", 0));
        entry_arm_ = safety_shield::entry_arm(declare_parameter<std::string>("entry_arm", "W"));
        request_ = create_client<LeaseRequest>("/aegis/request");
        cross_ = create_client<TryCross>("/aegis/try_cross");
        grants_ = create_subscription<Lease>(
            "/aegis/grants", safety_shield::event_qos(), [this](const Lease& msg) { accept_grant(msg); });
        exit_ = create_publisher<talos_msgs::msg::ExitAck>("/aegis/exit_confirm", safety_shield::event_qos());
        pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/talos/pose", 10, [this](const geometry_msgs::msg::PoseWithCovarianceStamped& msg) {
                pose_ = safety_shield::map_pose(msg);
                observe_traversal();
            });
    }

    void accept_grant(const Lease& msg) {
        if (!occupied_ && !exited_ && msg.agent == ego_id_ &&
            msg.zone == safety_shield::zone_name && msg.gen > latest_generation_) {
            latest_generation_ = msg.gen;
            lease_ = msg;
        }
    }

    void request_lease() {
        const auto now = std::chrono::steady_clock::now();
        if (request_pending_ || now < next_request_ || !request_->service_is_ready()) {
            return;
        }
        next_request_ = now + std::chrono::milliseconds(200);
        request_pending_ = true;
        auto msg = std::make_shared<LeaseRequest::Request>();
        msg->agent = ego_id_;
        msg->zone = safety_shield::zone_name;
        request_->async_send_request(msg, [this](rclcpp::Client<LeaseRequest>::SharedFuture future) {
            request_pending_ = false;
            const auto response = future.get();
            if (response->granted) {
                accept_grant(response->lease);
            }
        });
    }

    void try_cross() {
        if (cross_pending_ || !cross_->service_is_ready()) {
            return;
        }
        cross_pending_ = true;
        const auto lease = *lease_;
        auto msg = std::make_shared<TryCross::Request>();
        msg->lease = lease;
        cross_->async_send_request(msg, [this, lease](rclcpp::Client<TryCross>::SharedFuture future) {
            cross_pending_ = false;
            if (future.get()->ok) {
                lease_ = lease;
                occupied_ = true;
                observe_traversal();
            } else if (lease_ && lease_->gen == lease.gen) {
                // This reservation can no longer authorize travel. Re-request if needed.
                lease_.reset();
            }
        });
    }

    void observe_traversal() {
        if (!occupied_ || !lease_ || !pose_) {
            return;
        }
        if (safety_shield::intersects_z1(*pose_)) {
            seen_inside_ = true;
        } else if (seen_inside_) {
            talos_msgs::msg::ExitAck ack;
            ack.agent = lease_->agent;
            ack.zone = lease_->zone;
            ack.gen = lease_->gen;
            exit_->publish(ack);
            occupied_ = false;
            exited_ = true;
            lease_.reset();
        }
    }

    bool aegis_mode_ = false;
    bool occupied_ = false;
    bool seen_inside_ = false;
    bool exited_ = false;
    bool request_pending_ = false;
    bool cross_pending_ = false;
    double stop_veto_margin_m_ = 0.05;
    std::uint32_t ego_id_ = 0;
    std::uint64_t latest_generation_ = 0;
    talos_core::Arm entry_arm_ = talos_core::Arm::West;
    std::chrono::steady_clock::time_point next_request_{};
    std::optional<talos_core::Pose2D> pose_;
    std::optional<Lease> lease_;
    rclcpp::Client<LeaseRequest>::SharedPtr request_;
    rclcpp::Client<TryCross>::SharedPtr cross_;
    rclcpp::Subscription<Lease>::SharedPtr grants_;
    rclcpp::Publisher<talos_msgs::msg::ExitAck>::SharedPtr exit_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_sub_;
#endif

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
