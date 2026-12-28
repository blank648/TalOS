#pragma once

#include "estimator.hpp"

#include <filesystem>
#include <string>

namespace odom_estimator {

std::unique_ptr<ResidualModel> load_ridge(const std::filesystem::path& weights,
                                          const std::filesystem::path& norm);
std::unique_ptr<ResidualModel> load_mlp(const std::filesystem::path& weights,
                                        const std::filesystem::path& metadata,
                                        const std::filesystem::path& norm);
std::string ort_version();

}
