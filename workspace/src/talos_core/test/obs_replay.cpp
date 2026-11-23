#include "talos_core/obs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace talos_core;

namespace {
Agent read_agent(std::istream& stream) {
    Agent a{};
    stream >> a.agent_id >> a.base.x >> a.base.y >> a.base.theta >> a.speed;
    return a;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) {
    require(argc >= 2, "expected fixture path");
    std::ifstream in(argv[1]);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    MapSpec map;
    in >> map.b >> map.w >> map.chassis_offset >> map.length >> map.width;
    Pose2D extrinsic;
    in >> extrinsic.x >> extrinsic.y >> extrinsic.theta;
    const Agent ego = read_agent(in);
    std::size_t count;
    in >> count;
    require(count == 4, "expected four neighbors");
    std::vector<Agent> others;
    std::vector<OBB2D> boxes;
    for (std::size_t i = 0; i < count; ++i) {
        others.push_back(read_agent(in));
        boxes.push_back(others.back().footprint(map));
    }
    Pose2D goal;
    in >> goal.x >> goal.y >> goal.theta;
    std::array<double, 5> proprio;
    for (auto& v : proprio) in >> v;
    in >> count;
    std::vector<Segment2D> walls(count);
    for (auto& wall : walls) in >> wall.x1 >> wall.y1 >> wall.x2 >> wall.y2;

    const auto neighbors = select_neighbors(ego, others, map);
    require(neighbors.size() == 3, "expected three neighbors");
    for (const auto& agent : neighbors) {
        int expected;
        in >> expected;
        require(agent.agent_id == expected, "unexpected neighbor");
    }
    const double c = std::cos(ego.base.theta), s = std::sin(ego.base.theta);
    Pose2D laser{ego.base.x + c * extrinsic.x - s * extrinsic.y,
                 ego.base.y + s * extrinsic.x + c * extrinsic.y,
                 ego.base.theta + extrinsic.theta};
    auto replay = [&] {
        return build_obs56(ego, others, map, goal, proprio, raycast(laser, walls, {}),
                           raycast(laser, {}, boxes));
    };
    const auto reference = replay();
    require(reference.obs_version == "obs56-v1", "version mismatch");
    require(std::equal(proprio.begin(), proprio.end(), reference.values.begin()), "tick block mismatch");
    require(std::abs(reference.values[8] - 0.31) < 1e-12, "north plaza wall mismatch");
    const auto physical = raycast(laser, walls, {});
    const auto hidden = std::find_if(others.begin(), others.end(), [](const Agent& a) {
        return a.agent_id == 31;
    });
    require(hidden != others.end(), "fixture missing hidden agent");
    const std::array hidden_box{hidden->footprint(map)};
    const auto isolated = raycast(laser, {}, hidden_box);
    bool hit = false;
    for (std::size_t i = 0; i < isolated.size(); ++i) {
        if (isolated[i] < 6) {
            hit = true;
            require(physical[i] < isolated[i], "hidden footprint visible through wall");
        }
    }
    require(hit, "hidden footprint outside scan range");

    const Agent origin{0, {0, 0, 0}, 0};
    const std::array tied{Agent{2, {0, -1, 0}, 0}, Agent{1, {0, 1, 0}, 0}};
    const auto ordered = select_neighbors(origin, tied, map);
    require(ordered.size() == 2 && ordered[0].agent_id == 1 && ordered[1].agent_id == 2,
            "equal chassis distances must use agent ID order");
    for (int i = 0; i < 10; ++i) {
        auto next = replay();
        require(std::memcmp(reference.values.data(), next.values.data(),
                            reference.values.size() * sizeof(double)) == 0, "replay mismatch");
    }
    if (argc == 3 && std::string_view(argv[2]) == "--dump") {
        for (auto value : reference.values) std::cout << std::hexfloat << value << '\n';
    }
}
