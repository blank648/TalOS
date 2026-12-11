#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <onnxruntime_cxx_api.h>
#include <rclcpp/rclcpp.hpp>
#include <talos_msgs/msg/observation.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

constexpr const char* kInputName = "obs56";
constexpr const char* kOutputName = "actions";
using Observation = talos_msgs::msg::Observation;
using RawObs = std::array<float, 56>;
using Actions = std::array<float, 2>;

void validate_tensor(const Ort::TypeInfo& type, std::string_view name, std::int64_t width) {
    const std::string expected = std::string(name) + " must be a float32 tensor with shape [batch, "
                                 + std::to_string(width) + "] supporting batch 1";
    if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::runtime_error(expected);
    }
    const auto tensor = type.GetTensorTypeAndShapeInfo();
    const auto shape = tensor.GetShape();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 2
        || (shape[0] != 1 && shape[0] != -1) || shape[1] != width) {
        throw std::runtime_error(expected);
    }
}

class OnnxPolicy {
public:
    explicit OnnxPolicy(const std::string& path) {
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("file does not exist or is not a regular file");
        }
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        // The CPU Execution Provider is used by default when no EP is registered.
        session_ = Ort::Session(env_, path.c_str(), options);
        if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
            throw std::runtime_error("expected exactly one input (obs56) and one output (actions)");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        const auto input_name = session_.GetInputNameAllocated(0, allocator);
        const auto output_name = session_.GetOutputNameAllocated(0, allocator);
        if (std::string_view(input_name.get()) != kInputName || std::string_view(output_name.get()) != kOutputName) {
            throw std::runtime_error("expected input named obs56 and output named actions");
        }
        validate_tensor(session_.GetInputTypeInfo(0), kInputName, RawObs{}.size());
        validate_tensor(session_.GetOutputTypeInfo(0), kOutputName, Actions{}.size());
    }

    Actions infer(RawObs& obs) {
        constexpr std::array<std::int64_t, 2> input_shape{1, RawObs{}.size()};
        constexpr std::array<std::int64_t, 2> output_shape{1, Actions{}.size()};
        auto input = Ort::Value::CreateTensor<float>(memory_, obs.data(), obs.size(),
                                                     input_shape.data(), input_shape.size());
        Actions actions{};
        auto output = Ort::Value::CreateTensor<float>(memory_, actions.data(), actions.size(),
                                                      output_shape.data(), output_shape.size());
        session_.Run(Ort::RunOptions{nullptr}, &kInputName, &input, 1, &kOutputName, &output, 1);
        return actions;
    }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "policy_node"};
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

class PolicyNode : public rclcpp::Node {
public:
    PolicyNode() : Node("policy_node") {
        using namespace std::chrono;
        const double rate = declare_parameter("rate_hz", 50.0);
        const double period_ns = duration<double, std::nano>(duration<double>(1.0 / rate)).count();
        if (!(period_ns >= 1.0 && period_ns < static_cast<double>(nanoseconds::max().count()))) {
            throw std::runtime_error("rate_hz must be positive and produce a representable timer period");
        }

        const auto path = declare_parameter<std::string>("model_path", "");
        if (!path.empty()) {
            try {
                model_.emplace(path);
            } catch (const std::exception& error) {
                throw std::runtime_error("cannot load model_path '" + path + "': " + error.what());
            }
        }

        pub_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/talos/cmd_policy", 10);
        sub_ = create_subscription<Observation>("/talos/obs", 10, [this](const Observation& obs) {
            latest_obs_ = obs.data;
        });
        timer_ = create_wall_timer(nanoseconds(static_cast<nanoseconds::rep>(period_ns)),
                                   [this] { publish_command(); });
    }

private:
    void publish_command() {
        if (!latest_obs_) {
            return;
        }
        Actions actions{};
        if (model_) {
            const auto start = std::chrono::steady_clock::now();
            actions = model_->infer(*latest_obs_);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            RCLCPP_DEBUG(get_logger(), "Policy inference: %.6f ms",
                         std::chrono::duration<double, std::milli>(elapsed).count());
        }
        ackermann_msgs::msg::AckermannDriveStamped cmd;
        cmd.header.stamp = now();
        cmd.header.frame_id = "base_link";
        cmd.drive.speed = actions[0];
        cmd.drive.steering_angle = actions[1];
        pub_->publish(cmd);
    }

    std::optional<OnnxPolicy> model_;
    std::optional<RawObs> latest_obs_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr pub_;
    rclcpp::Subscription<Observation>::SharedPtr sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    int status = 0;
    try {
        rclcpp::spin(std::make_shared<PolicyNode>());
    } catch (const std::exception& error) {
        RCLCPP_FATAL(rclcpp::get_logger("policy_node"), "%s", error.what());
        status = 1;
    }
    rclcpp::shutdown();
    return status;
}
