#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <ggml.h>

#include "metadata.h"

namespace zinferlm {
namespace internal {

class TensorInfo {
private:
  TensorInfo(MetadataStringValue n, const uint32_t nd, const ggml_type t,
             const uint64_t o)
      : name(std::move(n)), n_dimensions(nd), dtype(t), offset(o) {}

public:
  MetadataStringValue name;
  const uint32_t n_dimensions;
  std::vector<uint64_t> dimensions;
  const ggml_type dtype;
  const uint64_t offset;

  static TensorInfo from_ptr(const char *ptr);
  int size() const;
};

} // namespace internal
} // namespace zinferlm
