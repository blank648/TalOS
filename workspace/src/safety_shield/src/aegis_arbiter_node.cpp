// aegis_arbiter_node: hosts aegis::ReservationManager in Sprint 2 (R-DEP-3).
// Sprint 1 (PASSTHROUGH): idle placeholder, no arbitration.
#include <rclcpp/rclcpp.hpp>

class AegisArbiterNode : public rclcpp::Node {
public:
    AegisArbiterNode() : Node("aegis_arbiter_node") {
#ifdef TALOS_SHIELD_PASSTHROUGH
        RCLCPP_INFO(get_logger(), "PASSTHROUGH build: aegis core absent, arbiter inactive");
#else
        RCLCPP_INFO(get_logger(), "aegis core present; arbiter hosting arrives in Sprint 2, arbiter inactive");
#endif
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AegisArbiterNode>());
    rclcpp::shutdown();
    return 0;
}
