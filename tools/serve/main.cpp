#include "server.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <zinferlm/models.h>

#include "../log_flags.h"
#include "logging/log.h"
#include "zinferlm/chat.h"
#include "zinferlm/config.hpp"

namespace {

void print_usage(const char *prog) {
  std::cout
      << "Usage: " << prog << " [options] <model_path> "
      << zinferlm_tools::log_flags_usage() << "\n\n"
      << "Server options:\n"
      << "  --host ADDR              Bind address (default: 0.0.0.0)\n"
      << "  --port PORT              Listen port (default: 8080)\n"
      << "  --web-root DIR           Built web UI directory "
         "(default: tools/serve/web/dist)\n"
      << "  --http-threads N         Server I/O threads (default: 4)\n"
      << "  --prefill-chunk-size N   Prefill tokens per step (default: 512)\n"
      << "  --max-batches N          Maximum active sequences per step "
         "(default: 8)\n"
      << "  --max-ctx N              Maximum context length (default: 4096)\n"
      << "  --max-tokens N           Maximum decode tokens (default: 1024)\n"
      << "  --mem-util F             Fraction of free memory to reserve "
         "(default: 0.015)\n"
      << "  -h, --help               Show this help\n";
}

bool parse_u64(const std::string &flag, const std::string &value,
               uint64_t &out) {
  if (value.empty()) {
    std::cerr << "error: " << flag << " requires a value\n";
    return false;
  }
  uint64_t parsed = 0;
  const char *begin = value.data();
  const char *end = begin + value.size();
  auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc() || result.ptr != end) {
    std::cerr << "error: invalid value for " << flag << ": '" << value
              << "'\n";
    return false;
  }
  out = parsed;
  return true;
}

bool parse_size(const std::string &flag, const std::string &value,
                size_t &out) {
  uint64_t parsed = 0;
  if (!parse_u64(flag, value, parsed)) {
    return false;
  }
  if (parsed > std::numeric_limits<size_t>::max()) {
    std::cerr << "error: value for " << flag
              << " exceeds platform size limit\n";
    return false;
  }
  out = static_cast<size_t>(parsed);
  return true;
}

bool parse_float(const std::string &flag, const std::string &value,
                 float &out) {
  if (value.empty()) {
    std::cerr << "error: " << flag << " requires a value\n";
    return false;
  }
  errno = 0;
  char *end = nullptr;
  const float parsed = std::strtof(value.c_str(), &end);
  if (errno == ERANGE || end == value.c_str() || *end != '\0' ||
      !std::isfinite(parsed)) {
    std::cerr << "error: invalid value for " << flag << ": '" << value
              << "'\n";
    return false;
  }
  out = parsed;
  return true;
}

} // namespace

int main(int argc, char *argv[]) {
  std::string ip = "0.0.0.0";
  uint64_t port = 8080;
  uint64_t num_threads = 4;
  std::string web_root = "tools/serve/web/dist";
  std::string model_path = "";

  zinferlm::config_t config;

  auto args = zinferlm_tools::parse_log_flags(argc, argv);

  for (size_t i = 0; i < args.size(); ++i) {
    std::string arg = args[i];
    std::string inline_value;
    bool has_inline_value = false;
    if (arg.rfind("--", 0) == 0) {
      const size_t eq = arg.find('=');
      if (eq != std::string::npos) {
        inline_value = arg.substr(eq + 1);
        arg = arg.substr(0, eq);
        has_inline_value = true;
      }
    }

    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }

    auto take_value = [&](std::string &out) -> bool {
      if (has_inline_value) {
        out = inline_value;
        return true;
      }
      if (i + 1 >= args.size()) {
        std::cerr << "error: " << arg << " requires a value\n";
        return false;
      }
      out = args[++i];
      return true;
    };

    if (arg == "--host") {
      if (!take_value(ip)) return 1;
      if (ip.empty()) {
        std::cerr << "error: --host requires a non-empty address\n";
        return 1;
      }
    } else if (arg == "--port") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_u64(arg, value, port)) return 1;
      if (port < 1 || port > 65535) {
        std::cerr << "error: --port must be in range 1..65535\n";
        return 1;
      }
    } else if (arg == "--web-root") {
      if (!take_value(web_root)) return 1;
      if (web_root.empty()) {
        std::cerr << "error: --web-root requires a non-empty directory\n";
        return 1;
      }
    } else if (arg == "--http-threads") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_u64(arg, value, num_threads)) return 1;
      if (num_threads < 1 || num_threads > 1024) {
        std::cerr << "error: --http-threads must be in range 1..1024\n";
        return 1;
      }
    } else if (arg == "--prefill-chunk-size") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_size(arg, value, config.prefill_chunk_size)) return 1;
      if (config.prefill_chunk_size == 0) {
        std::cerr << "error: --prefill-chunk-size must be greater than 0\n";
        return 1;
      }
    } else if (arg == "--max-batches") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_size(arg, value, config.max_batched_tokens_per_step))
        return 1;
      if (config.max_batched_tokens_per_step == 0) {
        std::cerr << "error: --max-batches must be greater than 0\n";
        return 1;
      }
    } else if (arg == "--max-ctx") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_size(arg, value, config.max_ctx)) return 1;
      if (config.max_ctx == 0) {
        std::cerr << "error: --max-ctx must be greater than 0\n";
        return 1;
      }
    } else if (arg == "--max-tokens") {
      std::string value;
      if (!take_value(value)) return 1;
      if (!parse_size(arg, value, config.max_tokens)) return 1;
      if (config.max_tokens == 0) {
        std::cerr << "error: --max-tokens must be greater than 0\n";
        return 1;
      }
    } else if (arg == "--mem-util") {
      std::string value;
      float parsed = 0.0f;
      if (!take_value(value)) return 1;
      if (!parse_float(arg, value, parsed)) return 1;
      if (parsed <= 0.0f || parsed > 1.0f) {
        std::cerr << "error: --mem-util must be in range (0, 1]\n";
        return 1;
      }
      config.mem_util = parsed;
    } else if (arg.rfind("-", 0) == 0) {
      std::cerr << "error: unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    } else if (model_path.empty()) {
      model_path = arg;
    } else {
      std::cerr << "error: unexpected argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (model_path.empty()) {
    std::cerr << "error: model path is required\n";
    print_usage(argv[0]);
    return 1;
  }

  zinferlm::ConfigManager::init(config);

  std::error_code web_root_ec;
  if (!std::filesystem::is_directory(web_root, web_root_ec)) {
    LOG_WRN("Web UI directory not found: %s\n", web_root.c_str());
  }

  LOG_INF("Loading model from file: %s\n", model_path.c_str());
  auto is_loaded = zinferlm::Model::load(model_path.c_str());
  if (!is_loaded) {
    LOG_ERR("Failed to load model: %s\n", model_path.c_str());
    return 1;
  }
  auto &model = zinferlm::Model::instance();
  zinferlm::model_info_t info = model.info();
  LOG_INF("Model Loaded: %s\n", info.name.c_str());

  zinferlm::Chat chat(model);

  if (num_threads < 1)
    num_threads = 1;

  Server server(ip, static_cast<unsigned short>(port),
                static_cast<int>(num_threads), web_root);
  server.run();

  chat.stop();
  if (!zinferlm::Model::unload()) {
    LOG_ERR("Model could not be unloaded: engine still running\n");
    return 1;
  }
  return 0;
}
