#include <c10/util/Exception.h>
#include <fhelium/describe.h>

#include <memory>
#include <utility>

namespace fhelium::describe {
namespace {

thread_local std::unique_ptr<Columns> columns;

}  // namespace

int32_t Columns::intern(const std::string& name) {
  auto found = variant_ids.find(name);
  if (found != variant_ids.end()) return found->second;
  const auto id = static_cast<int32_t>(variants.size());
  variants.push_back(name);
  variant_ids.emplace(name, id);
  return id;
}

Columns* active() { return columns.get(); }

void begin(int64_t multiprocessors, bool record) {
  TORCH_CHECK(!columns,
              "A launch description is already active on this thread");
  columns = std::make_unique<Columns>();
  columns->multiprocessors = multiprocessors;
  columns->record = record;
}

Columns end() {
  TORCH_CHECK(columns, "No launch description is active on this thread");
  auto result = std::move(*columns);
  columns.reset();
  return result;
}

}  // namespace fhelium::describe
