#include "models.hpp"

#include "model_schema.pb.h"

#include <onnxruntime_cxx_api.h>
#include <openssl/sha.h>
#include <rapidjson/document.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace odom_estimator {
namespace {

using Json = rapidjson::Value;
constexpr auto features = Window{}.size();

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::invalid_argument(std::string(message));
    }
}

std::string read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "Cannot open model input " + path.string());
    std::string bytes(std::istreambuf_iterator<char>{input}, {});
    require(!input.bad() && !bytes.empty(), "Cannot read model input " + path.string());
    return bytes;
}

std::string digest(const std::string& bytes) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> hash{};
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), hash.data());
    constexpr std::string_view hex = "0123456789abcdef";
    std::string value;
    for (const auto byte : hash) {
        value += hex[byte >> 4];
        value += hex[byte & 15];
    }
    return value;
}

rapidjson::Document parse_json(const std::string& bytes) {
    rapidjson::Document json;
    json.Parse<rapidjson::kParseFullPrecisionFlag>(bytes.data(), bytes.size());
    require(!json.HasParseError() && json.IsObject(), "Invalid model JSON");
    for (const auto& member : json.GetObject()) {
        require(std::count_if(json.MemberBegin(), json.MemberEnd(), [&](const auto& other) {
            return member.name == other.name;
        }) == 1, "Duplicate model JSON field");
    }
    return json;
}

const Json& field(const Json& json, const char* key) {
    const auto it = json.FindMember(key);
    require(it != json.MemberEnd(), std::string("Missing model field ") + key);
    return it->value;
}

std::string_view string(const Json& json, const char* key) {
    const auto& value = field(json, key);
    require(value.IsString(), std::string("Expected string in model field ") + key);
    return {value.GetString(), value.GetStringLength()};
}

double number(const Json& json) {
    require(json.IsNumber() && std::isfinite(json.GetDouble()), "Expected finite model number");
    return json.GetDouble();
}

template<std::size_t N>
std::array<double, N> numbers(const Json& json, const char* key) {
    const auto& values = field(json, key);
    require(values.IsArray() && values.Size() == N, std::string("Invalid model dimensions for ") + key);
    std::array<double, N> result{};
    std::transform(values.Begin(), values.End(), result.begin(), number);
    return result;
}

struct Normalization {
    Window mean;
    Window scale;
    double k;
    std::string sha256;
};

Normalization normalization(const std::filesystem::path& path) {
    const auto bytes = read(path);
    const auto json = parse_json(bytes);
    constexpr double floor = 1e-6;
    require(string(json, "schema") == "ccr09-02/1" && string(json, "dtype") == "float64"
            && number(field(json, "history")) == history && number(field(json, "features")) == features
            && number(field(json, "std_floor")) == floor, "Invalid normalization schema");
    Normalization result{numbers<features>(json, "mean"), numbers<features>(json, "scale"),
                         number(field(json, "k")), digest(bytes)};
    require(result.k == 5 || result.k == 10 || result.k == 20, "Invalid normalization calibration size");
    const auto stddev = numbers<features>(json, "population_std");
    for (std::size_t i = 0; i < features; ++i) {
        require(stddev[i] >= 0.0 && result.scale[i] == std::max(stddev[i], floor),
                "Invalid normalization scale");
    }
    return result;
}

class Ridge final : public ResidualModel {
public:
    Ridge(Normalization norm, std::array<double, 2 * (features + 1)> beta)
        : norm_(std::move(norm)), beta_(beta) {}

    XY predict(const Window& window) override {
        XY result{beta_[2 * features], beta_[2 * features + 1]};
        for (std::size_t i = 0; i < features; ++i) {
            const double z = (window[i] - norm_.mean[i]) / norm_.scale[i];
            result[0] += beta_[2 * i] * z;
            result[1] += beta_[2 * i + 1] * z;
        }
        return result;
    }

private:
    Normalization norm_;
    std::array<double, 2 * (features + 1)> beta_;
};

void validate_tensor(const model_schema::Tensor& tensor, std::initializer_list<std::int64_t> shape,
                     const Window* reference) {
    require(tensor.data_type() == 1 && tensor.segment().empty() && tensor.external_data().empty()
            && tensor.data_location() == 0 && std::ranges::equal(tensor.dims(), shape),
            "Invalid ONNX initializer shape, dtype or storage");
    const auto count = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies{});
    const auto& raw = tensor.raw_data();
    const bool packed = !raw.empty();
    require(packed ? raw.size() == sizeof(float) * count && tensor.float_data().empty()
                   : tensor.float_data_size() == count, "Invalid ONNX initializer length");
    for (std::int64_t index = 0; index < count; ++index) {
        float value{};
        if (packed) {
            std::uint32_t bits{};
            for (std::size_t byte = 0; byte < sizeof(float); ++byte) {
                bits |= std::uint32_t{static_cast<unsigned char>(raw[index * sizeof(float) + byte])} << (8 * byte);
            }
            value = std::bit_cast<float>(bits);
        } else {
            value = tensor.float_data(static_cast<int>(index));
        }
        require(std::isfinite(value), "Nonfinite ONNX initializer");
        require(!reference || value == static_cast<float>((*reference)[index]),
                "ONNX embedded normalization differs from normalization file");
    }
}

void validate_attributes(const model_schema::Node& node) {
    if (node.op_type() != "Gemm") {
        require(node.attribute().empty(), "Unexpected ONNX node attribute");
        return;
    }
    require(node.attribute_size() == 3, "Invalid ONNX Gemm attributes");
    std::array<bool, 3> seen{};
    for (const auto& attr : node.attribute()) {
        if (attr.name() == "alpha" && attr.type() == 1 && attr.f() == 1.0F) {
            seen[0] = true;
        } else if (attr.name() == "beta" && attr.type() == 1 && attr.f() == 1.0F) {
            seen[1] = true;
        } else if (attr.name() == "transB" && attr.type() == 2 && attr.i() == 1) {
            seen[2] = true;
        }
    }
    require(std::ranges::all_of(seen, [](bool value) { return value; }), "Invalid ONNX Gemm attributes");
}

void validate_onnx(const std::string& bytes, const Normalization& norm) {
    model_schema::Model model;
    require(model.ParseFromString(bytes) && model.has_graph() && model.opset_import_size() == 1
            && model.opset_import(0).domain().empty() && model.opset_import(0).version() == 17
            && model.functions().empty() && model.training_info().empty(), "Invalid ONNX model schema");
    const auto& graph = model.graph();
    struct TensorSpec {
        std::string_view name;
        std::initializer_list<std::int64_t> dims;
        const Window* reference;
    };
    const TensorSpec specs[]{
        {"mean", {50}, &norm.mean}, {"scale", {50}, &norm.scale},
        {"layers.0.weight", {64, 50}, nullptr}, {"layers.0.bias", {64}, nullptr},
        {"layers.2.weight", {32, 64}, nullptr}, {"layers.2.bias", {32}, nullptr},
        {"layers.4.weight", {2, 32}, nullptr}, {"layers.4.bias", {2}, nullptr}
    };
    require(graph.initializer_size() == std::size(specs) && graph.sparse_initializer().empty()
            && graph.quantization_annotation().empty(), "Invalid ONNX initializer inventory");
    for (const auto& spec : specs) {
        const auto match = [&](const auto& tensor) { return tensor.name() == spec.name; };
        require(std::ranges::count_if(graph.initializer(), match) == 1, "Missing or duplicate ONNX initializer");
        validate_tensor(*std::ranges::find_if(graph.initializer(), match), spec.dims, spec.reference);
    }
    struct Layer {
        std::string_view op;
        std::initializer_list<std::string_view> parameters;
    };
    const Layer layers[]{
        {"Sub", {"mean"}}, {"Div", {"scale"}}, {"Gemm", {"layers.0.weight", "layers.0.bias"}},
        {"Relu", {}}, {"Gemm", {"layers.2.weight", "layers.2.bias"}},
        {"Relu", {}}, {"Gemm", {"layers.4.weight", "layers.4.bias"}}
    };
    require(graph.node_size() == std::size(layers), "Invalid ONNX layer count");
    std::string_view parent = "odom_window";
    for (std::size_t i = 0; i < std::size(layers); ++i) {
        const auto& node = graph.node(static_cast<int>(i));
        const auto& layer = layers[i];
        require(node.domain().empty() && node.op_type() == layer.op && node.output_size() == 1
                && node.input_size() == layer.parameters.size() + 1 && node.input(0) == parent
                && std::equal(layer.parameters.begin(), layer.parameters.end(), node.input().begin() + 1),
                "Invalid ONNX layer or connectivity");
        validate_attributes(node);
        parent = node.output(0);
    }
    require(parent == "delta_v", "Invalid ONNX output");
}

Ort::SessionOptions cpu_options() {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    return options;
}

void validate_interface(const Ort::Session& session) {
    require(session.GetInputCount() == 1 && session.GetOutputCount() == 1, "Invalid ONNX I/O count");
    Ort::AllocatorWithDefaultOptions allocator;
    for (const bool input : {true, false}) {
        const auto name = input ? session.GetInputNameAllocated(0, allocator)
                                : session.GetOutputNameAllocated(0, allocator);
        const auto info = input ? session.GetInputTypeInfo(0) : session.GetOutputTypeInfo(0);
        const auto tensor = info.GetTensorTypeAndShapeInfo();
        const auto shape = tensor.GetShape();
        const auto symbols = tensor.GetSymbolicDimensions();
        const auto width = static_cast<std::int64_t>(input ? features : 2);
        require(std::string_view(name.get()) == (input ? "odom_window" : "delta_v")
                && tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                && shape == std::vector<std::int64_t>{-1, width}
                && symbols[0] && std::string_view(symbols[0]) == "batch", "Invalid ONNX I/O name, dtype or dimensions");
    }
}

class Mlp final : public ResidualModel {
public:
    explicit Mlp(const std::string& bytes)
        : session_(env_, bytes.data(), bytes.size(), cpu_options()),
          input_(Ort::Value::CreateTensor<float>(memory_, input_data_.data(), input_data_.size(),
                                                 input_shape_.data(), input_shape_.size())),
          output_(Ort::Value::CreateTensor<float>(memory_, output_data_.data(), output_data_.size(),
                                                  output_shape_.data(), output_shape_.size())) {
        validate_interface(session_);
    }

    XY predict(const Window& window) override {
        std::transform(window.begin(), window.end(), input_data_.begin(), [](double value) {
            require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
                    "Window value outside finite float32 range");
            return static_cast<float>(value);
        });
        constexpr const char* input_names[]{"odom_window"};
        constexpr const char* output_names[]{"delta_v"};
        session_.Run(options_, input_names, &input_, 1, output_names, &output_, 1);
        return {output_data_[0], output_data_[1]};
    }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "odom_estimator"};
    Ort::Session session_;
    Ort::MemoryInfo memory_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    const std::array<std::int64_t, 2> input_shape_{1, features}, output_shape_{1, 2};
    std::array<float, features> input_data_{};
    std::array<float, 2> output_data_{};
    Ort::Value input_, output_;
    Ort::RunOptions options_;
};

}

std::unique_ptr<ResidualModel> load_ridge(const std::filesystem::path& weights,
                                          const std::filesystem::path& norm_path) {
    auto norm = normalization(norm_path);
    const auto json = parse_json(read(weights));
    require(string(json, "schema") == "ccr09-02/1" && string(json, "dtype") == "float64"
            && string(json, "vectorization") == "column_major_2x51" && number(field(json, "k")) == norm.k
            && string(json, "normalization_sha256") == norm.sha256, "Invalid Ridge schema or normalization digest");
    return std::make_unique<Ridge>(std::move(norm), numbers<2 * (features + 1)>(json, "beta"));
}

std::unique_ptr<ResidualModel> load_mlp(const std::filesystem::path& weights,
                                        const std::filesystem::path& metadata,
                                        const std::filesystem::path& norm_path) {
    const auto norm = normalization(norm_path);
    const auto bytes = read(weights);
    const auto json = parse_json(read(metadata));
    const auto& external = field(json, "external_data");
    require(string(json, "schema") == "ccr09-03/1" && number(field(json, "opset")) == 17
            && number(field(json, "k")) == norm.k && external.IsFalse()
            && string(json, "normalization_sha256") == norm.sha256
            && string(json, "onnx_sha256") == digest(bytes), "Invalid MLP schema, model or normalization digest");
    validate_onnx(bytes, norm);
    return std::make_unique<Mlp>(bytes);
}

std::string ort_version() { return Ort::GetVersionString(); }

}
