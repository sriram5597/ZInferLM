
if (ZINFERLM_BUILD_SHARED)
  set(ZINFERLM_LIBRARY_TYPE SHARED)
else()
  set(ZINFERLM_LIBRARY_TYPE STATIC)
endif()

add_library(zinferlm ${ZINFERLM_LIBRARY_TYPE}
    ./model_loader/gguf/gguf.h ./model_loader/gguf/gguf.cpp 
    ./model_loader/loader.h
    ./worker/worker.hpp
    ./model_loader/gguf/metadata.cpp ./model_loader/gguf/metadata.h
    ./model_loader/gguf/tensors.cpp ./model_loader/gguf/tensors.h
    ./tokenizer/tokenizer.cpp
    ./tokenizer/tokenizer_impl.cpp ./tokenizer/tokenizer_impl.h
    ./tokenizer/special_token_vocab.cpp
    ./inference/inference.cpp ./inference/inference.h
    ./inference/graph.cpp ./inference/graph.hpp
    ./inference/scheduler.hpp ./inference/scheduler.cpp
    ./inference/worker.cpp ./inference/worker.hpp
    ./engine/engine.h ./engine/engine.cpp ./engine/lifecycle.h
    ./engine/memplan.h ./engine/memplan.cpp ./engine/measure.h
    ./engine/tensors.cpp ./engine/tensors.h
    ./engine/debug.cpp ./engine/debug.h
    ./layers/layers.h ./layers/token_emb.cpp ./layers/token_unemb.cpp
    ./layers/block.cpp ./layers/grouped_attn.cpp ./layers/swiglu.cpp
    ./kv_cache/cache.h ./kv_cache/cache.cpp
    ./chat/chat_message.h ./chat/chat_message.cpp
    ./chat/chat.cpp 
    ./metrics/metrics.cpp
    ./events/events.cpp
    ./logging/log.h ./logging/log.cpp
    ./sampling/samplers.h ./sampling/samplers.cpp 
    ./models/qwen/model.cpp ./models/qwen/model.h
    ./models/model_impl.cpp ./models/model_impl.h
    ./models/models.cpp
    ./config/config.cpp
)

target_sources(zinferlm
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_SOURCE_DIR}/include
    FILES
      ${CMAKE_SOURCE_DIR}/include/zinferlm/models.h
      ${CMAKE_SOURCE_DIR}/include/zinferlm/tokenizer.h
      ${CMAKE_SOURCE_DIR}/include/zinferlm/chat.h
      ${CMAKE_SOURCE_DIR}/include/zinferlm/events.h
      ${CMAKE_SOURCE_DIR}/include/zinferlm/config.hpp
      ${CMAKE_SOURCE_DIR}/include/zinferlm/metrics.hpp
)


find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 QUIET pcre2-8)

if (NOT PCRE2_FOUND)
    find_path(PCRE2_INCLUDE_DIRS pcre2.h)
    find_library(PCRE2_LIBRARIES NAMES pcre2-8 pcre2-8d)
    if (PCRE2_INCLUDE_DIRS AND PCRE2_LIBRARIES)
        set(PCRE2_FOUND TRUE)
    endif()
endif()

if (NOT PCRE2_FOUND)
    message(FATAL_ERROR "PCRE2 (libpcre2-8) not found! Please install it via your package manager:\n"
                        "  Ubuntu/Debian: sudo apt install libpcre2-dev\n"
                        "  macOS:        brew install pcre2\n"
                        "  Windows:      vcpkg install pcre2")
endif()

target_include_directories(zinferlm
  PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/ggml/include
  PRIVATE
    ${PCRE2_INCLUDE_DIRS}
)

# Dependencies are targets provided by cmake/deps.cmake (included at the top
# level, before this directory). Fall back to a system install where upstream
# actually ships a CMake package.
if(NOT TARGET nlohmann_json::nlohmann_json)
  find_package(nlohmann_json CONFIG REQUIRED)
endif()
if(NOT TARGET minja)
  message(FATAL_ERROR
    "Target 'minja' is not defined. It is provided by cmake/deps.cmake, which "
    "must be included before add_subdirectory(src).")
endif()

if (NOT TARGET prometheus-cpp::core)
  find_package(prometheus-cpp CONFIG REQUIRED)
endif()

find_package(Threads REQUIRED)

target_link_libraries(zinferlm PRIVATE
  ${PCRE2_LIBRARIES}
  nlohmann_json::nlohmann_json
  minja
  ggml
  Threads::Threads
  prometheus-cpp::core
)

if (TARGET ggml-cuda)
  set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-14" CACHE FILEPATH "Host compiler for NVCC" FORCE)
  target_link_libraries(zinferlm PRIVATE ggml-cuda)
  target_compile_definitions(zinferlm PRIVATE CUDA_ENABLED=1)
endif()

if (ZINFER_NVTX_ENABLED)
  if (NOT TARGET ggml-cuda)
    message(FATAL_ERROR
      "ZINFER_NVTX_ENABLED requires a CUDA-enabled build")
  endif()
  target_compile_definitions(zinferlm PRIVATE ZINFER_NVTX_ENABLED=1)
endif()

if (NOT ZINFERLM_BUILD_SHARED)
  target_compile_definitions(zinferlm PUBLIC ZINFERLM_STATIC=1)
  set_target_properties(zinferlm PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Hide all symbols by default; only ZINFERLM_API-annotated symbols are exported.
# Debug builds export everything so gdb can see/call internal symbols.
if(ZINFERLM_BUILD_SHARED AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  set_target_properties(zinferlm PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
endif()

include(GNUInstallDirs)

install(TARGETS zinferlm
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/zinferlm
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
