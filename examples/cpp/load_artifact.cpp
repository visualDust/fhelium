// A compiled artifact loaded and called from C++.
//
// Usage: load_artifact [--seed SEED] [--tensors FILE] [--device DEVICES]
//                      ARTIFACT OUTPUT INPUT KEY...
//
// ARTIFACT is a file written by fhelium.compile.export, INPUT the value file
// of the Ciphertext argument of its first signature, and each KEY a value file
// of an evaluation key the artifact declares. FILE is a container (see
// fhelium/container.h) holding, in tensor name order, the Tensor arguments that
// the signature's per-call preparation entry encodes, such as a weight or mask
// passed to the exported function. DEVICES places the artifact's CUDA devices:
// a device such as cuda:1 places its execution device, the device the
// Ciphertext arguments lay on when it was exported, and a list such as
// cuda:0=cuda:1,cuda:1=cuda:0 maps each listed artifact device; unlisted
// devices keep their index. Without it, the program places the execution
// device on the first CUDA device (an artifact exported on the CPU stays
// there). The program reads INPUT, KEY and FILE onto the placed execution
// device, binds each key to the materials with its role and layout, expanding
// compact keys and skipping keys the artifact does not use, builds the
// operation tables the artifact records, runs the preparation entry on the
// Tensors of FILE, and runs the signature's entry with automatic CUDA Graph
// selection. It writes the result to OUTPUT as a value file that
// fhelium.load_value reads, and prints the latency of the first call and the
// median of the following calls. Plaintext encoding and real-scalar arithmetic
// in the exported function round with a random stream that the artifact's
// rounding state holds, seeded from the operating system, or derived from SEED
// as fhelium.Engine(rng_seed=SEED) derives it.

#include <fhelium/artifact.h>
#include <fhelium/container.h>
#include <fhelium/values.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

void synchronize(const torch::Device& device) {
  if (device.is_cuda()) torch::cuda::synchronize(device.index());
}

// The artifact loaded with the --device argument `devices`.
c10::intrusive_ptr<fhelium::Artifact> load(const std::string& path,
                                           const std::string& devices) {
  if (devices.find('=') == std::string::npos)
    return c10::make_intrusive<fhelium::Artifact>(path, torch::Device(devices));
  fhelium::DeviceMap map;
  std::istringstream items(devices);
  for (std::string item; std::getline(items, item, ',');) {
    const auto equals = item.find('=');
    map.emplace_back(torch::Device(item.substr(0, equals)),
                     torch::Device(item.substr(equals + 1)));
  }
  return c10::make_intrusive<fhelium::Artifact>(path, map);
}

}  // namespace

int main(int argc, char** argv) {
  std::optional<int64_t> seed;
  std::optional<std::string> tensors;
  std::string devices = torch::cuda::is_available() ? "cuda:0" : "cpu";
  while (argc > 2 && (std::string(argv[1]) == "--seed" ||
                      std::string(argv[1]) == "--tensors" ||
                      std::string(argv[1]) == "--device")) {
    if (std::string(argv[1]) == "--seed")
      seed = std::stoll(argv[2]);
    else if (std::string(argv[1]) == "--tensors")
      tensors = argv[2];
    else
      devices = argv[2];
    argv[2] = argv[0];
    argc -= 2;
    argv += 2;
  }
  if (argc < 4) {
    std::cerr << "usage: " << argv[0]
              << " [--seed SEED] [--tensors FILE] [--device DEVICES] "
                 "ARTIFACT OUTPUT INPUT KEY...\n";
    return 2;
  }
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
  };

  auto begin = Clock::now();
  auto artifact = load(argv[1], devices);
  // The placed execution device holds the Ciphertext input and the keys.
  const torch::Device device = artifact->devices().front().second;
  size_t bound = 0;
  for (int i = 4; i < argc; ++i)
    bound +=
        artifact->bind_key(fhelium::io::load_value(argv[i], device)).size();
  std::cout << "bound " << bound << " key materials from " << argc - 4
            << " key files\n";
  if (seed) artifact->seed_rounding(seed);
  artifact->prepare();
  const auto signature = artifact->signatures().at(0);
  if (!signature.prepare.empty()) {
    if (!tensors) {
      std::cerr << "the signature encodes " << signature.prepare_arguments
                << " Tensor arguments per call; pass them with --tensors\n";
      return 2;
    }
    auto stored = fhelium::io::load_container(*tensors, device).tensors;
    std::sort(stored.begin(), stored.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    std::vector<at::Tensor> arguments;
    for (auto& [name, tensor] : stored) arguments.push_back(std::move(tensor));
    artifact->refresh(signature.prepare, arguments);
  }
  auto runner = artifact->runner(signature.entry, std::nullopt, "auto", false);
  synchronize(device);
  std::cout << "load, key binding and preparation: " << seconds(begin)
            << " s\n";

  const auto input = fhelium::io::load_value(argv[3], device);
  std::vector<at::Tensor> outputs;
  std::vector<double> latencies;
  for (int call = 0; call < 20; ++call) {
    begin = Clock::now();
    outputs = runner->run({input.tensors.at("data")}, {}, {});
    synchronize(device);
    latencies.push_back(seconds(begin));
  }
  std::cout << "first call: " << latencies[0] * 1e3 << " ms\n";
  std::vector<double> steady(latencies.begin() + 1, latencies.end());
  std::nth_element(
      steady.begin(), steady.begin() + steady.size() / 2, steady.end());
  std::cout << "median of " << steady.size()
            << " further calls: " << steady[steady.size() / 2] * 1e3 << " ms\n";

  auto result = signature.results.at(0);
  result.tensors["data"] = outputs.at(0);
  fhelium::io::save_value(argv[2], result, false, true);
  std::cout << "wrote " << result.type << " to " << argv[2] << "\n";
  return 0;
}
