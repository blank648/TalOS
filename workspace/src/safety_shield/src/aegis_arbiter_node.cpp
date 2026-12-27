#include <rclcpp/rclcpp.hpp>
#include "shield_ros.hpp"

#ifdef TALOS_AEGIS_CORE_AVAILABLE
#include "reservation_manager.hpp"

#include <talos_msgs/msg/exit_ack.hpp>
#include <talos_msgs/msg/lease.hpp>
#include <talos_msgs/msg/v2_v_state_array.hpp>
#include <talos_msgs/srv/lease_request.hpp>
#include <talos_msgs/srv/try_cross.hpp>

#include <algorithm>
#include <chrono>
#include <map>
#include <utility>
#include <vector>
#endif

class AegisArbiterNode : public rclcpp::Node {
public:
    AegisArbiterNode()
        : Node("aegis_arbiter_node")
        , topology_(safety_shield::parse_topology(declare_parameter<std::string>("topology", "4way")))
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        , ego_id_(safety_shield::agent_id(declare_parameter("ego_id", 0)))
        , ttl_ticks_(declare_ttl())
        , world_(topology_, declare_parameter<std::string>(
              "landmark_quadrant", safety_shield::TopologyGeometry::default_variant(topology_)))
        , priority_(world_)
        , manager_(declare_agents(), {zone_id})
#endif
    {
#ifdef TALOS_AEGIS_CORE_AVAILABLE
        using safety_shield::event_qos;
        grants_ = create_publisher<talos_msgs::msg::Lease>("/aegis/grants", event_qos());
        exit_ = create_subscription<talos_msgs::msg::ExitAck>(
            "/aegis/exit_confirm", event_qos(), [this](const talos_msgs::msg::ExitAck& msg) {
                if (traversal_ && msg.zone == safety_shield::zone_name &&
                    msg.agent == traversal_->lease.agent && msg.gen == traversal_->lease.gen) {
                    // The robot and arbiter may receive the exit pose in either order.
                    exit_confirmation_ = aegis::ExitAck{msg.agent, zone_id, msg.gen};
                    record_exit(std::nullopt);
                }
            });
        pose_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/talos/pose", 10, [this](const geometry_msgs::msg::PoseWithCovarianceStamped& msg) {
                ego_pose_ = safety_shield::map_pose(msg);
                if (traversal_ && traversal_->lease.agent == ego_id_) {
                    observe_traversal(ego_pose_);
                }
            });
        v2v_ = create_subscription<talos_msgs::msg::V2VStateArray>(
            "/talos/v2v", 10, [this](const talos_msgs::msg::V2VStateArray& msg) {
                if (msg.header.frame_id != "map") {
                    return;
                }
                peer_poses_.clear();
                for (const auto& peer : msg.states) {
                    const talos_core::Pose2D pose{peer.x, peer.y, peer.theta};
                    if (peer.agent_id != ego_id_ && safety_shield::finite_pose(pose)) {
                        peer_poses_.insert_or_assign(peer.agent_id, pose);
                    }
                }
                if (traversal_ && traversal_->lease.agent != ego_id_) {
                    observe_traversal(pose_for(traversal_->lease.agent));
                }
            });
        request_ = create_service<LeaseRequest>(
            "/aegis/request", [this](const std::shared_ptr<LeaseRequest::Request> request,
                                     std::shared_ptr<LeaseRequest::Response> response) {
                // New requests enter the next arbitration round; grants arrive on the topic.
                if (request->zone != safety_shield::zone_name ||
                    manager_.request(request->agent, zone_id) != aegis::RequestResult::Busy) {
                    return;
                }
                const auto snapshot = manager_.snapshot();
                const auto& agent = snapshot.agents.at(request->agent);
                if (agent.stage == aegis::Stage::Reserved && agent.token) {
                    response->granted = true;
                    response->lease = to_msg(*agent.token);
                }
            });
        cross_ = create_service<TryCross>(
            "/aegis/try_cross", [this](const std::shared_ptr<TryCross::Request> request,
                                       std::shared_ptr<TryCross::Response> response) {
                const auto& msg = request->lease;
                const aegis::Lease lease{msg.agent, zone_id, msg.gen};
                response->ok = msg.zone == safety_shield::zone_name && manager_.try_cross(lease, tick_);
                if (response->ok) {
                    const auto& approach = *granted_approach_;
                    traversal_ = Traversal{lease, approach.arm, approach.pose};
                    observe_traversal(pose_for(lease.agent));
                }
            });
        timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { tick(); });
        RCLCPP_INFO(get_logger(), "AEGIS arbiter active for %s", safety_shield::zone_name);
#else
        RCLCPP_INFO(get_logger(), "PASSTHROUGH build: AEGIS core absent, arbiter inactive");
#endif
    }

private:
    const safety_shield::Topology topology_;
#ifdef TALOS_AEGIS_CORE_AVAILABLE
    using LeaseRequest = talos_msgs::srv::LeaseRequest;
    using TryCross = talos_msgs::srv::TryCross;
    static constexpr aegis::ZoneId zone_id = 1;

    struct Traversal {
        aegis::Lease lease;
        safety_shield::ArmIndex entry_arm;
        talos_core::Pose2D pose;
        bool seen_inside = false;
        bool exit_observed = false;
    };

    aegis::Tick declare_ttl() {
        const auto ttl = declare_parameter<std::int64_t>("ttl_ticks", 150);
        if (ttl <= 0) {
            throw std::invalid_argument("ttl_ticks must be positive");
        }
        return static_cast<aegis::Tick>(ttl);
    }

    std::vector<aegis::AgentId> declare_agents() {
        const auto ids = declare_parameter("agent_ids", std::vector<std::int64_t>{ego_id_});
        std::vector<aegis::AgentId> agents;
        for (const auto id : ids) {
            agents.push_back(safety_shield::agent_id(id));
        }
        return agents;
    }

    static talos_msgs::msg::Lease to_msg(aegis::Lease lease) {
        talos_msgs::msg::Lease msg;
        msg.agent = lease.agent;
        msg.zone = safety_shield::zone_name;
        msg.gen = lease.gen;
        return msg;
    }

    std::optional<talos_core::Pose2D> pose_for(aegis::AgentId agent) const {
        if (agent == ego_id_) {
            return ego_pose_;
        }
        if (const auto peer = peer_poses_.find(agent); peer != peer_poses_.end()) {
            return peer->second;
        }
        return std::nullopt;
    }

    void observe_traversal(std::optional<talos_core::Pose2D> pose) {
        if (!pose) {
            return;
        }
        const auto previous = std::exchange(traversal_->pose, *pose);
        if (world_.intersects_z1(*pose)) {
            // try_cross already holds Z1. Defer both manager observations
            // until the current footprint is fully clear.
            traversal_->seen_inside = true;
            return;
        }
        record_exit(previous);
    }

    void record_exit(std::optional<talos_core::Pose2D> previous) {
        auto& tr = *traversal_;
        if (!world_.traversal_cleared_z1(
                tr.entry_arm, previous, tr.pose, tr.seen_inside, exit_confirmation_.has_value())) {
            return;
        }
        if (!tr.exit_observed && manager_.observe_entry(tr.lease)) {
            tr.exit_observed = manager_.observe_exit(tr.lease).has_value();
        }
        if (tr.exit_observed) {
            deliver_exit();
        }
    }

    void deliver_exit() {
        if (exit_confirmation_ && manager_.deliver(*exit_confirmation_)) {
            traversal_.reset();
            exit_confirmation_.reset();
        }
    }

    void tick() {
        manager_.advance_to(++tick_);
        const auto snapshot = manager_.snapshot();
        if (snapshot.zones.at(zone_id).phase != aegis::Phase::Free) {
            return;
        }

        std::map<aegis::AgentId, std::string> pending;
        for (const auto& [agent, state] : snapshot.agents) {
            if (state.stage == aegis::Stage::Waiting && state.requested == zone_id) {
                pending.emplace(agent, safety_shield::zone_name);
            }
        }
        if (pending.empty()) {
            return;
        }

        std::vector<safety_shield::LaneAgent> traffic;
        const auto add_to_traffic = [&](aegis::AgentId agent, talos_core::Pose2D pose) {
            const auto state = snapshot.agents.find(agent);
            if (state != snapshot.agents.end() && state->second.stage == aegis::Stage::Finished) {
                return;
            }
            if (const auto arm = world_.inbound_arm(pose)) {
                traffic.push_back({agent, *arm, pose});
            }
        };
        if (ego_pose_) {
            add_to_traffic(ego_id_, *ego_pose_);
        }
        for (const auto& [agent, pose] : peer_poses_) {
            add_to_traffic(agent, pose);
        }

        if (const auto winner = priority_.select(traffic, pending, safety_shield::zone_name)) {
            if (const auto lease = manager_.try_grant(*winner, ttl_ticks_)) {
                // Retain the entry arm and a pose even if the agent disappears
                // from V2V between the grant and try_cross.
                granted_approach_ = *std::ranges::find(traffic, *winner, &safety_shield::LaneAgent::agent);
                grants_->publish(to_msg(*lease));
            }
        }
    }

    const aegis::AgentId ego_id_;
    const aegis::Tick ttl_ticks_;
    const safety_shield::TopologyGeometry world_;
    const safety_shield::GeometricPriority priority_;
    aegis::ReservationManager manager_;
    aegis::Tick tick_ = 0;
    std::optional<talos_core::Pose2D> ego_pose_;
    std::map<aegis::AgentId, talos_core::Pose2D> peer_poses_;
    std::optional<safety_shield::LaneAgent> granted_approach_;
    std::optional<Traversal> traversal_;
    std::optional<aegis::ExitAck> exit_confirmation_;
    rclcpp::Publisher<talos_msgs::msg::Lease>::SharedPtr grants_;
    rclcpp::Subscription<talos_msgs::msg::ExitAck>::SharedPtr exit_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_;
    rclcpp::Subscription<talos_msgs::msg::V2VStateArray>::SharedPtr v2v_;
    rclcpp::Service<LeaseRequest>::SharedPtr request_;
    rclcpp::Service<TryCross>::SharedPtr cross_;
    rclcpp::TimerBase::SharedPtr timer_;
#endif
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AegisArbiterNode>());
    rclcpp::shutdown();
    return 0;
}
