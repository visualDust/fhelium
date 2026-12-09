#include <fhelium/runtime.h>
#include <pybind11/stl.h>
#include "backends.h"

namespace py = pybind11;

PYBIND11_MODULE(runtime_info, module) {
  using namespace fhelium_runtime;
  module.def(
      "host_numa_node",
      [](uintptr_t address) {
        return fhelium::runtime::host_numa_node(
            reinterpret_cast<const void*>(address));
      },
      py::arg("address"));
  module.def("measure_cpu",
             &measure_cpu,
             py::arg("numa_node"),
             py::arg("repeats") = 5,
             py::arg("threads") = py::none(),
             py::arg("memory_node") = py::none());
  module.def("query_machine",
             &query_machine,
             py::arg("runtime_devices") = true,
             "Query host and physical topology, optionally including "
             "runtime-visible devices.");
  module.def("sm_clock_hz", &sm_clock_hz, py::arg("index"));
  module.def("measure_transfers",
             &measure_transfers,
             py::arg("transfers"),
             py::arg("size") = 256u << 20,
             py::arg("repeats") = 5);
}
