#include <boost/asio/any_io_executor.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/signal_set.hpp>
#include <boost/asio/socket_base.hpp>
#include <boost/asio/strand.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/http/status.hpp>
#include <boost/beast/version.hpp>
#include <boost/config.hpp>
#include <boost/json.hpp>
#include <memory>
#include <mutex>
#include <queue>
#include <string>

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;
namespace json = boost::json;

struct stream_chunk_t {
  std::string bytes;
  // True only for the terminating chunk; the connection is handed back (or
  // closed) after it has been written.
  bool final;
};

class Session : public std::enable_shared_from_this<Session> {
private:
  beast::tcp_stream stream_;
  net::strand<net::any_io_executor> strand_;
  std::string web_root_;
  std::mutex queue_mutex_;
  bool is_writing_ = false;
  bool header_sent_ = false;
  http::request<http::string_body> req_;
  beast::flat_buffer buffer_;
  std::queue<stream_chunk_t> streaming_queue_;
  void do_read_();
  void do_close_();
  void handle_request_();
  void send_response_(std::shared_ptr<http::response<http::string_body>> res);
  void send_html_response_(http::status status, std::string body);
  void serve_web_asset_(const std::string &target);
  void flush_streaming_queue_();

public:
  Session(tcp::socket &&socket, std::string web_root)
      : stream_(std::move(socket)),
        strand_(net::make_strand(stream_.socket().get_executor())),
        web_root_(std::move(web_root)) {}
  void send_json_response(http::status status, json::value payload);
  void send_text_response(http::status statuc, std::string body);
  void initiate_streaming();
  void stream_json_message(json::value payload);
  void end_stream();
  void run();
};

class Listener : public std::enable_shared_from_this<Listener> {
private:
  net::io_context &ioc_;
  tcp::acceptor acceptor_;
  std::shared_ptr<net::signal_set> signals_;
  std::string web_root_;

  void do_accept();

public:
  Listener(net::io_context &ioc, tcp::endpoint endpoint, std::string web_root);
  void run();
  void stop();
};

class Server {
private:
  int num_threads_;
  std::string ip_address_;
  unsigned short port_;
  std::string web_root_;
  std::shared_ptr<Listener> listener_;

public:
  Server(std::string ip, unsigned short port, int num_threads,
         std::string web_root = "tools/serve/web/dist")
      : num_threads_(num_threads),
        ip_address_(std::move(ip)),
        port_(port),
        web_root_(std::move(web_root)) {}
  void run();
};
