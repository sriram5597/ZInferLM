#include <cstdint>
#include <fstream>
#include <iostream>
#include <ostream>
#include <string>
#include <vector>
#include <zinferlm/chat.h>
#include <zinferlm/models.h>

#include "../log_flags.h"
#include "logging/log.h"
#include "zinferlm/config.hpp"
#include "zinferlm/tokenizer.h"

int main(int argc, char *argv[]) {
  std::string logits_out = "logits.bin";

  // Extract tool-specific flags, then let the shared parser handle logging
  // flags.
  std::vector<char *> filtered;
  filtered.push_back(argv[0]);
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--logits-out") {
      if (i + 1 >= argc) {
        LOG_ERR("Missing path after --logits-out\n");
        return 1;
      }
      logits_out = argv[++i];
    } else if (arg.rfind("--logits-out=", 0) == 0) {
      logits_out = arg.substr(std::string("--logits-out=").size());
    } else {
      filtered.push_back(argv[i]);
    }
  }

  auto args = zinferlm_tools::parse_log_flags(static_cast<int>(filtered.size()),
                                              filtered.data());
  if (args.empty() || logits_out.empty()) {
    LOG_ERR("Usage: %s <model_path> [prompt] [--logits-out PATH] %s\n", argv[0],
            zinferlm_tools::log_flags_usage());
    return 1;
  }

  std::string model_path = args[0];
  std::string prompt = (args.size() >= 2) ? args[1] : "";
  if (prompt.empty()) {
    prompt = "hi";
  }

  zinferlm::config_t cfg;
  cfg.max_batched_tokens_per_step = 1;
  cfg.logits_out_path = logits_out;
  cfg.debug_graph = true;
  zinferlm::ConfigManager::init(cfg);

  auto is_loaded = zinferlm::Model::load(model_path.c_str());
  if (!is_loaded) {
    LOG_ERR("Failed to load model: %s\n", model_path.c_str());
    return 1;
  }
  auto &model = zinferlm::Model::instance();

  zinferlm::Chat chat(model);
  std::vector<zinferlm::ChatMessage> messages = {zinferlm::UserMessage(prompt)};
  std::string output =
      chat.invoke(messages,
                  {.max_tokens = 5, .temperature = 0.0, .use_template = false})
          .get();
  std::cout << output << std::endl;

  size_t vocab_size = 0;
  for (const auto &t : model.tensor_info()) {
    if (t.name == "output.weight" && t.dimensions.size() >= 2) {
      vocab_size = static_cast<size_t>(t.dimensions[1]);
      break;
    }
  }

  std::vector<int32_t> tokens =
      zinferlm::Tokenizer::instance(model).tokenize(prompt);

  zinferlm::Chat::stop();
  zinferlm::Model::unload();

  std::cout << "Input tokens: " << std::endl;
  std::cout << "[ ";
  for (auto t : tokens) {
    std::cout << t << " ";
  }
  std::cout << "]" << std::endl;

  std::cout << "Output: " << std::endl;
  std::cout << output << std::endl;
  std::cout << "Out Tokens: " << std::endl;
  auto out_tokens = zinferlm::Tokenizer::instance(model).tokenize(output);
  std::cout << "[ ";
  for (auto t : out_tokens) {
    std::cout << t << " ";
  }
  std::cout << "]" << std::endl;

  std::cout << "=================\n";

  std::ifstream dump(logits_out, std::ios::binary | std::ios::ate);
  if (!dump.is_open()) {
    LOG_ERR("Logits output file was not created: %s\n", logits_out.c_str());
    return 1;
  }
  std::streamsize dump_size = dump.tellg();
  if (dump_size <= 0) {
    LOG_ERR("Logits output file is empty: %s\n", logits_out.c_str());
    return 1;
  }

  const size_t bytes = static_cast<size_t>(dump_size);
  if (vocab_size > 0 && bytes % (vocab_size * sizeof(float)) == 0) {
    std::cout << "last logits written to " << logits_out << ": "
              << bytes / (vocab_size * sizeof(float)) << " rows x "
              << vocab_size << " cols, " << bytes << " bytes" << std::endl;
  } else {
    std::cout << "last logits written to " << logits_out << ": " << bytes
              << " bytes" << std::endl;
  }
  return 0;
}
