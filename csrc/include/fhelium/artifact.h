#pragma once

// Compiled FHElium artifacts.
//
// An artifact is a container (see fhelium/container.h) with the metadata keys
// `fhelium.format` ("fhelium-artifact"), `fhelium.schema_version` and
// `fhelium.manifest`, a JSON object with these fields:
//
//   identity   fhelium_version, native_schema_hash, torch_abi, cuda_runtime
//              of the producing library (see `io::native_identity`), and the
//              producing Triton version.
//   ckks_parameters  the CKKS parameter text; signatures: the exported call
//              signatures and the entry each one runs.
//   devices    {execution, other}: the device the entries' Ciphertext
//              payloads lay on when they were written ("cpu" or "cuda:<k>")
//              and the further CUDA devices that entries, constants and
//              materials use, such as a device a function moves a Tensor to.
//   materials  {keys, rounding, tables, weights, plaintext_tables}: records
//              {symbol, binding,
//              shape, dtype, ...}. `binding` is `caller` (bound with `bind`),
//              `embedded` (stored as container tensor `tensor`, or with
//              `view: {sizes, strides, offset}` in elements as that view of
//              it; records naming one tensor share its storage) or `built`
//              (output `output` of entry `entry`, normally `tables`). `device`
//              ("cpu" or "cuda:<k>") is the device the material lies on, placed
//              as the device mapping places it. Rounding records have kind
//              `rounding_state`: the random stream state that plaintext
//              encoding and real-scalar arithmetic advance. A weight with
//              binding `prepare` is output `output` of the per-call preparation
//              entry `entry`. A plaintext table has binding `table`: the int64
//              words of `weighted_sum_plaintext_table` for the materials
//              `members` (and `implicit` for a `strided_sparse` `layout`),
//              the batch `items` (-1 for a whole member) and `groups`, written
//              when the members are bound and rewritten at its address when
//              one of them is bound again.
//   prepare    {name: {entry, inputs, outputs}}: per-call preparation entries,
//              which compute materials from Tensors the caller supplies with
//              each call, such as plaintexts encoded from call arguments.
//              `inputs` lists the entry inputs in order: {argument: k} is the
//              k-th caller Tensor, a string names a bound material. `outputs`
//              names the materials the entry produces, in output order.
//   entries    {name: entry}: Runner schedules (see fhelium/runner.h).
//   kernels    [{name, num_warps, warp_size, num_ctas, shared,
//              parameter_types, scratch: [global size, global alignment,
//              profile size, profile alignment], triton_version, images:
//              {<arch>: tensor, ptx: tensor}}], with embedded images as uint8
//              tensors. Each distinct compiled record appears once; launch
//              instructions refer to its index. Cache images instead hold
//              {sha256: digest}, naming <digest>.bin in kernel_library.
//   kernel_library  optional directory relative to the artifact file, holding
//              the cache's content-addressed device binaries. Cache records
//              contain only their current-device binary, without PTX.
//   constants  [{tensor, sizes, strides, offset, device}]: link-time constant
//              Tensors, each a strided view of one stored tensor, on their
//              placed `device` ("cpu" or "cuda:<k>").
//
// An entry holds `strings` (a string table), `buffers` and `code` (names of
// int64 tensors), `int_registers`, `float_registers`, `inputs` ([kind, id]
// with kind buffer, int or float), `read_in_place` (input buffers that Graph
// segments read at their address), `output_buffers`, `outputs` (the result
// structure for the caller), `bindings` ([buffer, {material: symbol} or
// {constant: index}]), `graphs` (whether it has Graph segments), `callees`,
// `arena_bytes`, `output_bytes`, `working_set`, `groups` ([{symbol, size}]:
// the process group of each Runner group id, bound by symbol with
// `bind_group`, and the group size the entry was linked for) and `streams`
// (the role of each Runner stream id, or null without streams).
//
// `buffers` encodes, for each buffer in id order after a leading count:
// storage (string index), the size count or -1 followed by the sizes, the
// stride count or -1 followed by the strides, the dtype (string index of a
// Torch dtype name such as "torch.int32", or -1) and the device (string index
// or -1). `code` encodes the builder calls after a leading count: the method
// name (string index), the argument count and the arguments, each a tag and
// its payload:
//
//   0 None             1 int: value          2 float: IEEE-754 bits
//   3 bool: value      4 str: string index   5 list: count, then items
//   6 dtype: string    7 device: string      8 kernel: index into kernels
//   9 entry: string index of a callee entry name
//   10 memory format: string ("contiguous_format", "preserve_format",
//      "channels_last", "channels_last_3d")
//   11 layout: string ("strided", "sparse_coo", "_mkldnn")
//
// Loading places the artifact's CUDA devices by a device mapping: the CUDA
// devices of buffers, device arguments, launches, segments, streams,
// constants and materials that the mapping lists refer to the CUDA devices it
// maps them to, and the others keep their index. The CPU stays the CPU.

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/util/intrusive_ptr.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fhelium/runner.h"
#include "fhelium/torch_library.h"
#include "fhelium/values.h"

namespace fhelium {

// Pairs of an artifact CUDA device and the CUDA device it is placed on.
using DeviceMap = std::vector<std::pair<c10::Device, c10::Device>>;

// A recorded call signature: the entry that executes it and the value type
// and metadata of each result, in entry output order, without tensors.
// `prepare` names the per-call preparation entry the caller runs with
// `refresh` before the entry, with `prepare_arguments` Tensors, or is empty.
struct ArtifactSignature {
  std::string name;
  std::string entry;
  std::vector<io::Value> results;
  std::string prepare;
  int64_t prepare_arguments = 0;
};

class FHELIUM_TORCH_API Artifact : public torch::CustomClassHolder {
 public:
  // Reads the artifact at `path` and places its execution device (manifest
  // field `devices`) on CUDA device `device` ("cuda" is "cuda:0"); its other
  // CUDA devices keep their index. An artifact that executes on the CPU stays
  // there. The identity of the library that wrote it must match the loaded
  // library's. Constants and embedded materials are placed on their placed
  // devices, and each kernel selects the image of the placed execution
  // device's architecture, or its PTX. Raises a ValueError when a placed
  // device does not exist in the process, naming the artifact device that
  // needs a mapping.
  Artifact(const std::string& path, c10::Device device);
  // As above, placing each artifact CUDA device that `devices` lists on the
  // CUDA device it maps to, as torch.load(map_location=...) maps devices;
  // unlisted devices, including the execution device, keep their index.
  Artifact(const std::string& path, const DeviceMap& devices);
  ~Artifact() override;

  // The manifest JSON text as stored.
  std::string manifest() const;
  // Each device the artifact uses with the device it is placed on, the
  // execution device first.
  DeviceMap devices() const;
  std::vector<std::string> entries() const;
  std::vector<ArtifactSignature> signatures() const;
  // Binds material `symbol`; `value` must match the declared shape and dtype
  // and lie on the record's device (see `device` above). Runners already built
  // from the artifact bind `value` as well, keeping their captured graphs when
  // it has the previous Tensor's address and layout. The caller orders the
  // call against running entries, such as on their stream.
  void bind(const std::string& symbol, const at::Tensor& value);
  // Binds key value `key` (see `io::load_value`) to every caller material
  // whose record names the value type as its role and whose layout fields
  // equal the value's metadata fields. A compact key switching key is expanded
  // first when the record declares the expanded shape. Returns the bound
  // symbols, none for a key the artifact does not use.
  std::vector<std::string> bind_key(const io::Value& key);
  at::Tensor material(const std::string& symbol) const;
  // Binds each rounding-state material (records of kind `rounding_state`) to
  // a new stream per device: derived from `seed` and the device as
  // fhelium.Engine(rng_seed=seed) derives it, or seeded from the operating
  // system's random source without `seed`. `prepare` seeds unbound rounding
  // states from the operating system.
  void seed_rounding(std::optional<int64_t> seed);
  // Binds process group `symbol` of the entries to the c10d group registered
  // as `name`, or to `group`, for the Runners built afterwards.
  void bind_group(const std::string& symbol, const std::string& name);
  void bind_group(const std::string& symbol,
                  c10::intrusive_ptr<c10d::ProcessGroup> group);
  // Releases the groups of every Runner the artifact built (see
  // Runner::release_groups) and forgets the group bindings.
  void release_groups();
  // Caller materials not yet bound, and built materials and rounding states
  // before `prepare`.
  std::vector<std::string> unbound() const;
  // Seeds unbound rounding states, runs the entries of built materials once
  // and binds their outputs. Later calls return immediately.
  void prepare();
  // Runs per-call preparation entry `name` (see `prepare` above) with the
  // caller Tensors `arguments` and writes its outputs into their materials:
  // the first run binds them, later runs copy into the bound Tensors, so
  // Runners and their captured graphs keep reading the same addresses. The
  // entry advances the rounding state it reads. Call it after `prepare` and
  // before running an entry whenever the argument Tensors change.
  void refresh(const std::string& name,
               const std::vector<at::Tensor>& arguments);
  // Binds the called entry name `callee`, which the artifact does not hold,
  // to `runner`: entries that call it run that Runner, such as the Runner of
  // a called entry of another artifact. The binding replaces an earlier one
  // for the Runners built afterwards.
  void bind_callee(const std::string& callee,
                   c10::intrusive_ptr<exec::Runner> runner);
  // A finalized Runner of `entry` with its materials and constants bound.
  // `graphs` is the segment mode (off, on or auto); `arena` holds its arena
  // buffers instead of a Runner-owned region. Called entries run on Runners
  // that this artifact keeps, with private regions, or on the Runners that
  // `bind_callee` binds.
  c10::intrusive_ptr<exec::Runner> runner(
      const std::string& entry,
      const std::optional<c10::intrusive_ptr<exec::Arena>>& arena,
      const std::string& graphs,
      bool profile_segments);

 private:
  Artifact(const std::string& path,
           std::optional<c10::Device> device,
           const DeviceMap& devices);

  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace fhelium
