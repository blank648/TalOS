#include "reservation_manager.hpp"

int main() {
    aegis::ReservationManager manager({1, 2}, {1});
    aegis::RoundRobinDispatcher dispatcher(manager);

    if (manager.request(1, 1) != aegis::RequestResult::Queued ||
        manager.advance_to(1) != aegis::TimeResult::Advanced) {
        return 1;
    }
    const auto grants = dispatcher.serve_round(2);
    if (grants.size() != 1 || !manager.try_cross(grants.front(), 1)) {
        return 2;
    }
    const auto lease = grants.front();
    if (!manager.observe_entry(lease) ||
        manager.request(2, 1) != aegis::RequestResult::Queued ||
        manager.advance_to(3) != aegis::TimeResult::Advanced ||
        !dispatcher.serve_round(2).empty()) {
        return 3;
    }
    const auto ack = manager.observe_exit(lease);
    if (!ack || !dispatcher.serve_round(2).empty() || !manager.deliver(*ack)) {
        return 4;
    }
    const auto next = dispatcher.serve_round(2);
    return next == std::vector<aegis::Lease>{{2, 1, 2}} && manager.rearm(lease) ? 0 : 5;
}
