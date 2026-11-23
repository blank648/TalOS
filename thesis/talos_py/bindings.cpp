#include "talos_core/obs.hpp"

#include <algorithm>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace talos_core;

template<std::size_t N>
py::array_t<double> numpy_copy(const std::array<double, N>& values) {
    py::array_t<double> result(N);
    std::copy(values.begin(), values.end(), result.mutable_data());
    return result;
}

PYBIND11_MODULE(talos_py, m) {
    using namespace pybind11::literals;
    py::class_<Pose2D>(m, "Pose2D")
        .def(py::init<double, double, double>(), "x"_a, "y"_a, "theta"_a)
        .def(py::init([](std::array<double, 3> p) { return Pose2D{p[0], p[1], p[2]}; }))
        .def_readwrite("x", &Pose2D::x).def_readwrite("y", &Pose2D::y)
        .def_readwrite("theta", &Pose2D::theta);
    py::class_<Segment2D>(m, "Segment2D")
        .def(py::init<double, double, double, double>(), "x1"_a, "y1"_a, "x2"_a, "y2"_a)
        .def(py::init([](std::array<double, 4> s) { return Segment2D{s[0], s[1], s[2], s[3]}; }))
        .def_readwrite("x1", &Segment2D::x1).def_readwrite("y1", &Segment2D::y1)
        .def_readwrite("x2", &Segment2D::x2).def_readwrite("y2", &Segment2D::y2);
    py::class_<OBB2D>(m, "OBB2D")
        .def(py::init<double, double, double, double, double>(),
             "cx"_a, "cy"_a, "yaw"_a, "length"_a, "width"_a)
        .def(py::init([](std::array<double, 5> b) { return OBB2D{b[0], b[1], b[2], b[3], b[4]}; }))
        .def_readwrite("cx", &OBB2D::cx).def_readwrite("cy", &OBB2D::cy)
        .def_readwrite("yaw", &OBB2D::yaw).def_readwrite("length", &OBB2D::length)
        .def_readwrite("width", &OBB2D::width);
    py::implicitly_convertible<py::sequence, Pose2D>();
    py::implicitly_convertible<py::sequence, Segment2D>();
    py::implicitly_convertible<py::sequence, OBB2D>();

    m.def("raycast", [](Pose2D origin, const std::vector<Segment2D>& segments,
                        const std::vector<OBB2D>& obbs, double lo, double hi) {
        return numpy_copy(raycast(origin, segments, obbs, lo, hi));
    }, "origin_pose"_a, "segments"_a, "obbs"_a, "r_min"_a=0.05, "r_max"_a=6.0);
    m.def("compose_scan", [](const Scan360& phys, const Scan360& virt) {
        return numpy_copy(compose_scan(phys, virt));
    }, "phys"_a, "virt"_a);
    m.def("decimate36", [](const Scan360& scan, double hi) {
        return numpy_copy(decimate36(scan, hi));
    }, "scan360"_a, "r_max"_a=6.0);
    m.def("resample_to_360", [](const std::vector<double>& ranges, double start,
                                double increment, double lo, double hi) {
        return numpy_copy(resample_to_360(ranges, start, increment, lo, hi));
    }, "ranges"_a, "angle_min"_a, "angle_increment"_a, "r_min"_a=0.05, "r_max"_a=6.0);

    py::class_<MapSpec>(m, "MapSpec")
        .def(py::init<double, double, double, double, double>(),
             "b"_a=1.40, "w"_a=0.50, "chassis_offset"_a=0.090, "length"_a=0.259, "width"_a=0.223)
        .def_readonly("b", &MapSpec::b).def_readonly("w", &MapSpec::w)
        .def_readonly("chassis_offset", &MapSpec::chassis_offset)
        .def_readonly("length", &MapSpec::length).def_readonly("width", &MapSpec::width);
    py::class_<Agent>(m, "Agent")
        .def(py::init<int, Pose2D, double, std::optional<Vec2>>(),
             "agent_id"_a, "base"_a, "speed"_a, "velocity_world"_a=py::none())
        .def_readonly("agent_id", &Agent::agent_id).def_readonly("base", &Agent::base)
        .def_readonly("speed", &Agent::speed).def_readonly("velocity_world", &Agent::velocity_world)
        .def("footprint", &Agent::footprint, "map_spec"_a);
    py::class_<Obs56Result>(m, "Obs56Result")
        .def_property_readonly("values", [](const Obs56Result& r) { return numpy_copy(r.values); })
        .def_readonly_static("obs_version", &Obs56Result::obs_version);
    m.def("select_neighbors", [](const Agent& ego, const std::vector<Agent>& others, const MapSpec& map) {
        return select_neighbors(ego, others, map);
    }, "ego"_a, "others"_a, "map_spec"_a);
    m.def("build_obs56", [](const Agent& ego, const std::vector<Agent>& others, const MapSpec& map,
                            Pose2D goal, const std::array<double, 5>& proprioception,
                            const Scan360& phys, const Scan360& virt, double r_max) {
        return build_obs56(ego, others, map, goal, proprioception, phys, virt, r_max);
    }, "ego"_a, "others"_a, "map_spec"_a, "goal"_a, "proprioception"_a, "phys"_a, "virt"_a,
       "r_max"_a=6.0);
}
