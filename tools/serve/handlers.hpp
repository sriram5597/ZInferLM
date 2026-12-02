#include <boost/beast.hpp>
#include <boost/json.hpp>
#include <boost/json/object.hpp>
#include <string_view>

namespace json = boost::json;
namespace http = boost::beast::http;

class Session;

struct handler_response {
  http::status status;
  json::value payload;
};

void health_check(Session &session);
void list_models(Session &session);
void retrieve_model(Session &session, std::string_view model_id);
void chat_completion(Session &session, json::object payload);
void text_completion(Session &session, json::object payload);

void scrape_metrics(Session& session);
