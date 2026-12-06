#pragma once
#include "basalt/model/adapter.hpp"

namespace basalt::models::step35 {
/// Step-3.7-Flash (GGUF architecture `step35`): metadata validation and the model factory.
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::step35
