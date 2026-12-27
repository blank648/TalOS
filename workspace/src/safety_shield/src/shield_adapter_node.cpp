#include "shield_ros.hpp"

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <talos_msgs/msg/shield_status.hpp>

#ifdef TALOS_AEGIS_CORE_AVAILABLE
#include "longitudinal_envelope.hpp"

#include <nav_msgs/msg/odometry.hpp>
#include <talos_msgs/msg/exit_ack.hpp>
#include <talos_msgs/msg/lease.hpp>
#include <talos_msgs/msg/v2_v_state_array.hpp>
#include <talos_msgs/srv/lease_request.hpp>
#include <talos_msgs/srv/try_cross.hpp>
#endif

#include <chrono>
#include <optional>
#include <utility>

class ShieldAdapterNode : public rclcpp::Node {
public:
    ShieldAdapterNode()
        : Node("shield_adapter_node")
        , topology_(safety_shield::parse_topology(declare_parameter<std::string>("topology", "4way")))
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        , world_(topology_)
#endif
    {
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
        enable_follow_ = declare_parameter("enable_follow", true);
        enable_brake_envelope_ = declare_parameter("enable_brake_envelope", false);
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
    const safety_shield::Topology topology_;

    void tick() {
        talos_msgs::msg::ShieldStatus st;
        st.header.stamp = now();
        st.mode = "PASSTHROUGH";
        const double policy_speed = last_ ? last_->drive.speed : 0.0;
        double speed = policy_speed;
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        if (aegis_mode_) {
            st.mode = "AEGIS";
            if (occupied_ && lease_) {
                st.lease = *lease_;
            }
            const double coast = safety_shield::coast_distance(v_act_);
            speed = std::min(policy_speed, leader_limit(coast));
            apply_stop(coast, policy_speed, speed, st.veto);
            st.veto = st.veto || speed < policy_speed - 1e-6;
        }
#endif
        pub_status_->publish(st);
        if (!last_) return;
        auto out = *last_;
        out.header.stamp = st.header.stamp;
        out.drive.speed = speed;
        pub_cmd_->publish(out);
    }

#ifdef TALOS_AEGIS_CORE_AVAILABLE
    using Lease = talos_msgs::msg::Lease;
    using LeaseRequest = talos_msgs::srv::LeaseRequest;
    using TryCross = talos_msgs::srv::TryCross;
    using V2V = talos_msgs::msg::V2VStateArray;
    using Odometry = nav_msgs::msg::Odometry;
    void init_aegis(double margin) {
        aegis_mode_ = true;
        stop_veto_margin_m_ = margin;
        ego_id_ = safety_shield::agent_id(declare_parameter("ego_id", 0));
        entry_arm_ = world_.entry_arm(declare_parameter<std::string>(
            "entry_arm", safety_shield::TopologyGeometry::default_entry(topology_)));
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
        if (enable_follow_) {
            v2v_sub_ = create_subscription<V2V>(
                "/talos/v2v", 10, [this](V2V::ConstSharedPtr msg) {
                    if (msg->header.frame_id == "map") {
                        peers_ = std::move(msg);
                    }
                });
        }
        if (enable_follow_ || enable_brake_envelope_) {
            odom_sub_ = create_subscription<Odometry>(
                "/talos/odom_est", 10, [this](const Odometry& msg) {
                    const double v = msg.twist.twist.linear.x;
                    if (std::isfinite(v)) {
                        v_act_ = v;
                    }
                });
        }
    }

    double leader_limit(double coast) const {
        double nearest = std::numeric_limits<double>::infinity();
        if (!peers_ || !pose_ || world_.inbound_arm(*pose_) != entry_arm_) {
            return nearest;
        }
        const double heading = world_.inbound_heading(entry_arm_);
        const talos_msgs::msg::V2VState* leader = nullptr;
        for (const auto& peer : peers_->states) {
            const talos_core::Pose2D peer_pose{peer.x, peer.y, peer.theta};
            if (peer.agent_id == ego_id_ || !safety_shield::finite_pose(peer_pose) ||
                !std::isfinite(peer.v) || world_.inbound_arm(peer_pose) != entry_arm_) {
                continue;
            }
            const double separation = safety_shield::longitudinal_separation(*pose_, peer_pose, heading);
            if (separation > safety_shield::geometry_tolerance && separation < nearest) {
                nearest = separation;
                leader = &peer;
            }
        }
        return leader ? safety_shield::follow_limit(*pose_, {leader->x, leader->y, leader->theta},
                                                   heading, coast, leader->v)
                      : std::numeric_limits<double>::infinity();
    }

    void apply_stop(double coast, double policy_speed, double& speed, bool& veto) {
        if (occupied_ || exited_) {
            return;
        }
        if (!pose_) {
            speed = 0.0;
            veto = true;
            return;
        }

        const double distance = world_.front_to_stop_line(entry_arm_, *pose_);
        const bool at_margin = distance <= stop_veto_margin_m_;
        bool stopped = at_margin;
        if (enable_brake_envelope_) {
            const double limit = safety_shield::stop_limit(distance, coast);
            speed = distance < 0.0 ? 0.0 : std::min(speed, limit);
            stopped = limit == 0.0;
            veto = !lease_ && stopped && speed == 0.0;
        } else if (at_margin) {
            speed = 0.0;
            veto = true;
        }

        // Request crossing at the existing margin, or when the envelope would
        // leave no forward command before that margin.
        if (lease_ && (at_margin || stopped) && policy_speed > 0.0) {
            try_cross();
        } else if (!lease_ && distance <= world_.d_app + safety_shield::geometry_tolerance) {
            request_lease();
        }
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
        if (world_.intersects_z1(*pose_)) {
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
    const safety_shield::TopologyGeometry world_;
    safety_shield::ArmIndex entry_arm_ = 0;
    std::chrono::steady_clock::time_point next_request_{};
    std::optional<talos_core::Pose2D> pose_;
    std::optional<Lease> lease_;
    double v_act_ = 0.0;
    V2V::ConstSharedPtr peers_;
    rclcpp::Client<LeaseRequest>::SharedPtr request_;
    rclcpp::Client<TryCross>::SharedPtr cross_;
    rclcpp::Subscription<Lease>::SharedPtr grants_;
    rclcpp::Publisher<talos_msgs::msg::ExitAck>::SharedPtr exit_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_sub_;
    rclcpp::Subscription<V2V>::SharedPtr v2v_sub_;
    rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
#endif

    bool enable_follow_ = true;
    bool enable_brake_envelope_ = false;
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
