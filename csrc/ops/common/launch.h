#pragma once

// fhelium_launch launches every native kernel, with an explicit grid, block
// and shared-memory size or with the configuration of its L1 work
// (fhelium/cost/work.h). During a launch description (fhelium/describe.h) it
// first appends the launch row, whose work
// `annotate(fhelium::describe::Work&)` writes, and a recording description
// does not launch the kernel; otherwise it reads one thread-local pointer and
// does not evaluate `annotate`.

#include <fhelium/describe.h>

#include <utility>

template <typename... Parameters,
          typename Stream,
          typename Annotate,
          typename... Arguments>
inline void fhelium_launch(void (*kernel)(Parameters...),
                           dim3 grid,
                           dim3 block,
                           size_t shared,
                           Stream stream,
                           Annotate&& annotate,
                           Arguments&&... arguments) {
  if (auto* columns = fhelium::describe::active()) [[unlikely]] {
    fhelium::describe::note(*columns,
                            reinterpret_cast<const void*>(kernel),
                            {grid.x,
                             grid.y,
                             grid.z,
                             block.x,
                             block.y,
                             block.z,
                             static_cast<int64_t>(shared)},
                            annotate);
    if (columns->record) return;
  }
  kernel<<<grid, block, shared, stream>>>(
      std::forward<Arguments>(arguments)...);
}

template <typename... Parameters,
          typename Stream,
          typename Annotate,
          typename... Arguments>
inline void fhelium_launch(void (*kernel)(Parameters...),
                           const fhelium::work::Config& config,
                           Stream stream,
                           Annotate&& annotate,
                           Arguments&&... arguments) {
  fhelium_launch(kernel,
                 dim3(config.grid.x, config.grid.y, config.grid.z),
                 dim3(config.block.x, config.block.y, config.block.z),
                 static_cast<size_t>(config.shared_bytes),
                 stream,
                 std::forward<Annotate>(annotate),
                 std::forward<Arguments>(arguments)...);
}
