#include "backends.h"
#include "cpu/info.h"

#include <stdexcept>

namespace fhelium_runtime {
pybind11::dict query_machine(bool runtime_devices) {
  (void)runtime_devices;
  namespace py = pybind11;
  py::dict result;
  result["host"] = host_info();
  result["devices"] = py::list();
  result["peers"] = py::list();
  result["physical_devices"] = py::list();
  result["physical_peers"] = py::list();
  return result;
}

pybind11::object sm_clock_hz(int index) {
  (void)index;
  return pybind11::none();
}

pybind11::dict measure_transfers(const pybind11::list&, size_t, int) {
  throw std::runtime_error(
      "Transfer measurement requires a CUDA or HIP backend");
}
}  // namespace fhelium_runtime
