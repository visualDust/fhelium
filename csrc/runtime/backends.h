#pragma once

#include <pybind11/pybind11.h>
#include <cstddef>
#include <optional>
#include <vector>

namespace fhelium_runtime {
pybind11::dict query_machine(bool runtime_devices);
pybind11::dict measure_cpu(int numa_node,
                           int repeats,
                           std::optional<int> threads,
                           std::optional<int> memory_node);
pybind11::object sm_clock_hz(int index);
pybind11::dict measure_transfers(const pybind11::list& transfers,
                                 size_t size,
                                 int repeats);
}  // namespace fhelium_runtime
