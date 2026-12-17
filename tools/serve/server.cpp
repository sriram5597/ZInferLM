#include <boost/asio/bind_executor.hpp>
#include <boost/asio/buffer.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/signal_set.hpp>
#include <boost/asio/socket_base.hpp>
#include <boost/asio/strand.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/http/empty_body.hpp>
#include <boost/beast/http/field.hpp>
#include <boost/beast/http/impl/write.hpp>
#include <boost/beast/http/read.hpp>
#include <boost/beast/http/status.hpp>
#include <boost/beast/http/verb.hpp>
#include <boost/beast/version.hpp>
#include <boost/config.hpp>
#include <boost/core/ignore_unused.hpp>
#include <boost/json.hpp>
#include <boost/json/object.hpp>
#include <boost/json/parse.hpp>
#include <boost/json/serialize.hpp>
#include <boost/json/value.hpp>
#include <boost/system/detail/error_code.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "handlers.hpp"
#include "logging/log.h"
#include "openai_protocol.hpp"
#include "server.hpp"

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;
namespace json = boost::json;

// The React UI is built into tools/serve/web/dist by `npm run build`.
static constexpr const char *kWebRoot = "tools/serve/web/dist";

// Guidellm outputs live in the repository's benchmarks/ directory. The UI
// reads them straight from disk; nothing is copied into the bundle.
static constexpr const char *kBenchmarksRoot = "benchmarks";

static std::string read_file(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return {};
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

static std::string mime_type_for(const std::string &path) {
  const auto dot = path.find_last_of('.');
  if (dot == std::string::npos) {
    return "application/octet-stream";
  }
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

  if (ext == "html") return "text/html";
  if (ext == "js" || ext == "mjs") return "application/javascript";
  if (ext == "css") return "text/css";
  if (ext == "json" || ext == "map") return "application/json";
  if (ext == "svg") return "image/svg+xml";
  if (ext == "png") return "image/png";
  if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
  if (ext == "gif") return "image/gif";
  if (ext == "webp") return "image/webp";
  if (ext == "ico") return "image/x-icon";
  if (ext == "woff") return "font/woff";
  if (ext == "woff2") return "font/woff2";
  if (ext == "ttf") return "font/ttf";
  if (ext == "txt") return "text/plain";
  return "application/octet-stream";
}

Listener::Listener(net::io_context &ioc, tcp::endpoint endpoint)
    : ioc_(ioc), acceptor_(net::make_strand(ioc)) {
  beast::error_code ec;
  acceptor_.open(endpoint.protocol(), ec);
  if (ec) {
    LOG_ERR("Open error: %s\n", ec.message().c_str());
    return;
  }
  acceptor_.set_option(net::socket_base::reuse_address(true), ec);
  if (ec) {
    LOG_ERR("set option error: %s\n", ec.message().c_str());
    return;
  }
  acceptor_.bind(endpoint, ec);
  if (ec) {
    LOG_ERR("Unable to bind server: %s\n", ec.message().c_str());
    return;
  }
  acceptor_.listen(net::socket_base::max_listen_connections, ec);
  if (ec) {
    LOG_ERR("Listen error: %s\n", ec.message().c_str());
    return;
  }

  signals_ = std::make_shared<net::signal_set>(ioc, SIGINT, SIGTERM);
  signals_->async_wait([this](const boost::system::error_code &ec,
                              int signal_number) {
    if (!ec) {
      LOG_INF(
          "[Server] Interrupt Received: %d\nInitiating graceful shutdown....\n",
          signal_number);
      stop();
    } else {
      LOG_ERR("Error handling interrupts: %s\n", ec.message().c_str());
    }
  });
}

void Listener::do_accept() {
  acceptor_.async_accept([this](beast::error_code ec, tcp::socket socket) {
    if (ec) {
      return;
    }
    std::make_shared<Session>(std::move(socket))->run();
    do_accept();
  });
}

void Listener::run() { do_accept(); }

void Listener::stop() {
  boost::system::error_code ec;
  signals_->cancel(ec);
  acceptor_.close(ec);
  ioc_.stop();
}

void Session::run() {
  net::post(strand_, [self = shared_from_this()] { self->do_read_(); });
}

void Session::do_read_() {
  auto self = shared_from_this();
  req_ = {};

  // Reset per-request streaming state here, not in initiate_streaming(): this
  // runs on the strand before the handler, so chunks produced by the
  // scheduler thread while the handler is still executing are never dropped.
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    std::queue<stream_chunk_t> empty;
    streaming_queue_.swap(empty);
  }
  header_sent_ = false;
  is_writing_ = false;

  stream_.expires_after(std::chrono::seconds(30));
  http::async_read(
      stream_, buffer_, req_,
      net::bind_executor(
          strand_, [self](beast::error_code ec, std::size_t bytes_transferred) {
            boost::ignore_unused(bytes_transferred);
            if (ec == http::error::end_of_stream) {
              self->do_close_();
              return;
            }
            if (ec) {
              LOG_ERR("Read Error: %s\n", ec.message().c_str());
              return;
            }
            self->handle_request_();
          }));
}

void Session::handle_request_() {
  try {
    if (req_.method() == http::verb::get) {
      const std::string target(req_.target());
      if (target == "/" || target == "/index.html") {
        std::string html = read_file(std::string(kWebRoot) + "/index.html");
        if (html.empty()) {
          send_html_response_(
              http::status::service_unavailable,
              "<html><body><h1>UI not built</h1><p>Run "
              "<code>cd tools/serve/web &amp;&amp; npm install &amp;&amp; "
              "npm run build</code>, then restart the server.</p></body></html>");
        } else {
          send_html_response_(http::status::ok, std::move(html));
        }
        return;
      }
      if (target == "/health") {
        health_check(*this);
        return;
      }
      if (target == "/metrics") {
        scrape_metrics(*this);
        return;
      }
      if (target == "/benchmarks" || target == "/benchmarks/") {
        list_benchmark_files_();
        return;
      }
      if (target.rfind("/benchmarks/", 0) == 0) {
        serve_benchmark_file_(target);
        return;
      }
      if (target == "/v1/models") {
        list_models(*this);
        return;
      }
      if (target.rfind("/v1/models/", 0) == 0) {
        retrieve_model(*this, std::string_view(target).substr(11));
        return;
      }
      if (target.rfind("/assets/", 0) == 0) {
        serve_web_asset_(target);
        return;
      }
      send_json_response(
          http::status::not_found,
         zinferlm::serve::error_body("Unknown route: " + target,
                            "not_found_error"));
      return;
    }

    if (req_.method() != http::verb::post) {
      send_json_response(
          http::status::method_not_allowed,
         zinferlm::serve::error_body("Method not allowed for " +
                                std::string(req_.target()),
                            "invalid_request_error"));
      return;
    }

    const std::string target(req_.target());
    const bool is_chat_completion = target == "/v1/chat/completions";
    const bool is_text_completion = target == "/v1/completions";
    if (!is_chat_completion && !is_text_completion) {
      send_json_response(
          http::status::not_found,
         zinferlm::serve::error_body("Unknown route: " + target,
                            "not_found_error"));
      return;
    }

    auto content_type = req_[http::field::content_type];
    if (content_type.find("application/json") == content_type.npos) {
      send_json_response(
          http::status::unsupported_media_type,
         zinferlm::serve::error_body("Expected content type: application/json",
                            "invalid_request_error"));
      return;
    }

    boost::system::error_code ec;
    json::value body = json::parse(req_.body(), ec);
    if (ec) {
      send_json_response(
          http::status::bad_request,
         zinferlm::serve::error_body("Parse error: " + ec.message(),
                            "invalid_request_error"));
      return;
    }
    if (!body.is_object()) {
      send_json_response(
          http::status::bad_request,
         zinferlm::serve::error_body("Request body must be a JSON object",
                            "invalid_request_error"));
      return;
    }

    if (is_chat_completion) {
      chat_completion(*this, body.as_object());
    } else {
      text_completion(*this, body.as_object());
    }
  } catch (const std::exception &e) {
    // A handler must never let an exception escape into the io_context.
    LOG_ERR("Request handling failed: %s\n", e.what());
    send_json_response(
        http::status::internal_server_error,
       zinferlm::serve::error_body(std::string("Internal error: ") + e.what(),
                          "server_error"));
  } catch (...) {
    LOG_ERR("Request handling failed with an unknown error\n");
    send_json_response(http::status::internal_server_error,
                      zinferlm::serve::error_body("Internal error", "server_error"));
  }
}

void Session::send_json_response(http::status status, json::value payload) {
  auto res = std::make_shared<http::response<http::string_body>>(
      status, req_.version());
  res->set(http::field::server, "zinferlm-server");
  res->set(http::field::content_type, "application/json");
  res->keep_alive(req_.keep_alive());
  res->body() = json::serialize(payload);
  res->prepare_payload();
  send_response_(res);
}

void Session::send_text_response(http::status status, std::string payload) {
  auto res = std::make_shared<http::response<http::string_body>>(
      status, req_.version());
  res->set(http::field::server, "zinferlm-server");
  res->set(http::field::content_type, "text/plain");
  res->keep_alive(req_.keep_alive());
  res->body() = payload;
  res->prepare_payload();
  send_response_(res);
}

void Session::initiate_streaming() {
  // The SSE header is actually written inside flush_streaming_queue_ (gated by
  // header_sent_), so it is serialized with the data chunks on the strand.
  // Do not reset or clear anything here: producers may already have queued
  // chunks while the request handler was still running on this strand.
  net::post(strand_,
            [self = shared_from_this()] { self->flush_streaming_queue_(); });
}

void Session::send_html_response_(http::status status, std::string body) {
  auto res = std::make_shared<http::response<http::string_body>>(
      status, req_.version());
  res->set(http::field::server, "Boost.Beast Server");
  res->set(http::field::content_type, "text/html");
  res->keep_alive(req_.keep_alive());
  res->body() = std::move(body);
  res->prepare_payload();
  send_response_(res);
}

void Session::serve_web_asset_(const std::string &target) {
  // Only serve plain files from the build directory. Reject traversal.
  if (target.empty() || target.front() != '/' ||
      target.find("..") != std::string::npos) {
    send_json_response(http::status::not_found,
                       zinferlm::serve::error_body("Not found: " + target,
                                                   "not_found_error"));
    return;
  }

  std::string path = std::string(kWebRoot) + target;
  std::string body = read_file(path);
  if (body.empty()) {
    send_json_response(http::status::not_found,
                       zinferlm::serve::error_body("Not found: " + target,
                                                   "not_found_error"));
    return;
  }

  auto res = std::make_shared<http::response<http::string_body>>(
      http::status::ok, req_.version());
  res->set(http::field::server, "zinferlm-server");
  res->set(http::field::content_type, mime_type_for(path));
  res->keep_alive(req_.keep_alive());
  res->body() = std::move(body);
  res->prepare_payload();
  send_response_(res);
}

void Session::list_benchmark_files_() {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path directory(kBenchmarksRoot);
  if (!fs::is_directory(directory, ec) || ec) {
    send_json_response(
        http::status::not_found,
        zinferlm::serve::error_body(
            std::string("Benchmarks directory not found: ") + kBenchmarksRoot,
            "not_found_error"));
    return;
  }

  std::vector<std::string> names;
  for (const auto &entry : fs::directory_iterator(directory, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (entry.is_regular_file(file_ec) && !file_ec) {
      const std::string name = entry.path().filename().string();
      if (name.size() > 5 && name.ends_with(".json")) {
        names.push_back(name);
      }
      continue;
    }
    file_ec.clear();
    if (!entry.is_directory(file_ec) || file_ec) {
      continue;
    }
    const std::string scenario_name = entry.path().filename().string();
    if (scenario_name.empty() || scenario_name[0] == '.' ||
        scenario_name[0] == '_') {
      continue;
    }
    std::error_code nested_ec;
    const fs::path results_path = entry.path() / "results.json";
    if (fs::is_regular_file(results_path, nested_ec) && !nested_ec) {
      names.push_back(scenario_name + "/results.json");
    }
  }

  if (ec) {
    send_json_response(
        http::status::internal_server_error,
        zinferlm::serve::error_body("Could not list the benchmarks directory.",
                                    "server_error"));
    return;
  }

  std::sort(names.begin(), names.end());
  json::array files;
  for (const auto &name : names) {
    files.emplace_back(name);
  }
  json::object payload;
  payload["files"] = std::move(files);
  send_json_response(http::status::ok, std::move(payload));
}

void Session::serve_benchmark_file_(const std::string &target) {
  static constexpr std::string_view kPrefix = "/benchmarks/";
  const std::string name = target.substr(kPrefix.size());

  auto safe_segment = [](std::string_view segment) {
    if (segment.empty() || segment == "." || segment == "..") {
      return false;
    }
    for (unsigned char c : segment) {
      const bool ok = std::isalnum(c) || c == '.' || c == '_' || c == '-';
      if (!ok) {
        return false;
      }
    }
    return true;
  };

  // Allow either a plain JSON file directly inside benchmarks/ or a scenario
  // results file at benchmarks/<scenario>/<artifact>.json.
  std::vector<std::string> segments;
  size_t start = 0;
  while (start <= name.size()) {
    const size_t slash = name.find('/', start);
    const size_t end = slash == std::string::npos ? name.size() : slash;
    segments.emplace_back(name.substr(start, end - start));
    if (slash == std::string::npos) {
      break;
    }
    start = slash + 1;
  }
  bool valid = segments.size() >= 1 && segments.size() <= 2 &&
               name.ends_with(".json");
  if (valid) {
    for (const auto &segment : segments) {
      if (!safe_segment(segment)) {
        valid = false;
        break;
      }
    }
  }
  if (!valid) {
    send_json_response(http::status::not_found,
                       zinferlm::serve::error_body("Not found: " + target,
                                                   "not_found_error"));
    return;
  }

  const std::string path = std::string(kBenchmarksRoot) + "/" + name;
  std::string body = read_file(path);
  if (body.empty()) {
    send_json_response(http::status::not_found,
                       zinferlm::serve::error_body("Not found: " + target,
                                                   "not_found_error"));
    return;
  }

  auto res = std::make_shared<http::response<http::string_body>>(
      http::status::ok, req_.version());
  res->set(http::field::server, "zinferlm-server");
  res->set(http::field::content_type, "application/json");
  res->keep_alive(req_.keep_alive());
  res->body() = std::move(body);
  res->prepare_payload();
  send_response_(res);
}

void Session::send_response_(
    std::shared_ptr<http::response<http::string_body>> res) {
  net::post(strand_, [self = shared_from_this(), res] {
    self->stream_.expires_after(std::chrono::seconds(30));

    http::async_write(
        self->stream_, *res,
        net::bind_executor(
            self->strand_, [self, res](beast::error_code ec, std::size_t) {
              if (ec) {
                LOG_ERR("Write Error: %s\n", ec.message().c_str());
                return;
              }
              if (res->keep_alive()) {
                self->do_read_();
              } else {
                self->do_close_();
              }
            }));
  });
}

void Session::stream_json_message(json::value payload) {
  std::string raw_string = "data: " + json::serialize(payload) + "\n\n";

  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    streaming_queue_.push({std::move(raw_string), false});
  }

  // Wake the ASIO loop from any thread. The socket is never touched here.
  net::post(strand_,
            [self = shared_from_this()] { self->flush_streaming_queue_(); });
}

void Session::end_stream() {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    streaming_queue_.push({"data: [DONE]\n\n", true});
  }
  net::post(strand_,
            [self = shared_from_this()] { self->flush_streaming_queue_(); });
}

void Session::flush_streaming_queue_() {
  // Runs only on strand_: never concurrent with itself, never on the worker
  // thread. All socket I/O for streaming happens here.
  if (is_writing_) {
    return;
  }

  if (!header_sent_) {
    is_writing_ = true;
    auto res = std::make_shared<http::response<http::empty_body>>(
        http::status::ok, req_.version());
    res->set(http::field::server, "zinferlm-server");
    res->set(http::field::content_type, "text/event-stream");
    res->set(http::field::cache_control, "no-cache");
    res->keep_alive(req_.keep_alive());
    res->chunked(true);

    auto sr =
        std::make_shared<http::response_serializer<http::empty_body>>(*res);
    stream_.expires_after(std::chrono::seconds(60));
    http::async_write_header(
        stream_, *sr,
        net::bind_executor(strand_, [self = shared_from_this(), res,
                                     sr](beast::error_code ec, std::size_t) {
          if (ec) {
            LOG_ERR("Failed to write to server stream: %s\n",
                    ec.message().c_str());
            self->do_close_();
            return;
          }
          self->header_sent_ = true;
          self->is_writing_ = false;
          self->flush_streaming_queue_();
        }));
    return;
  }

  stream_chunk_t current;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (streaming_queue_.empty()) {
      return;
    }
    current = std::move(streaming_queue_.front());
    streaming_queue_.pop();
  }

  // Wrap the SSE payload in HTTP chunked-transfer framing:
  //   <hex-size>\r\n<payload>\r\n
  // The terminating message is followed by the zero-length chunk. The header
  // serializer only writes headers, so all body framing is done here.
  {
    std::ostringstream framed;
    framed << std::hex << current.bytes.size() << "\r\n" << current.bytes
           << "\r\n";
    if (current.final) {
      framed << "0\r\n\r\n";
    }
    current.bytes = framed.str();
  }

  // Keep the framed bytes alive for the duration of the async write.
  auto payload = std::make_shared<std::string>(std::move(current.bytes));
  const bool final = current.final;

  is_writing_ = true;
  stream_.expires_after(std::chrono::seconds(30));

  net::async_write(
      stream_, net::buffer(*payload),
      net::bind_executor(
          strand_,
          [self = shared_from_this(), payload, final](beast::error_code ec,
                                                      std::size_t) {
            if (ec) {
              LOG_DBG("Client disconnected midstream: %s\n",
                      ec.message().c_str());
              self->is_writing_ = false;
              self->do_close_();
              return;
            }
            self->is_writing_ = false;
            if (final) {
              if (self->req_.keep_alive()) {
                self->do_read_();
              } else {
                self->do_close_();
              }
              return;
            }
            self->flush_streaming_queue_();
          }));
}

void Session::do_close_() {
  beast::error_code ec;
  stream_.socket().shutdown(tcp::socket::shutdown_send, ec);
}

void Server::run() {
  try {
    auto const address = net::ip::make_address(ip_address_);
    net::io_context ioc{num_threads_};
    listener_ = std::make_shared<Listener>(ioc, tcp::endpoint{address, port_});
    listener_->run();
    std::vector<std::thread> threads;
    threads.reserve(num_threads_ - 1);
    for (int i = 0; i < num_threads_ - 1; i++) {
      threads.emplace_back([&ioc] { ioc.run(); });
    }
    LOG_INF("HTTP Server Listening on %s:%d\n", address.to_string().c_str(),
            (int)port_);
    ioc.run();
    for (auto &t : threads) {
      t.join();
    }
    LOG_INF("Server Stopped with graceful shutdown...\n");
    listener_.reset();
  } catch (const std::exception &e) {
    LOG_ERR("Fatal: %s\n", e.what());
  }
}
