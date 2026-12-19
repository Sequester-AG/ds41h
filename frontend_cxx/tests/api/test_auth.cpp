// Exercise the HTTP handler on loopback without a model, tokenizer or engine.
#include "api/app.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <stdexcept>
#include <string>

namespace {
void check_frontend(bool keyed) {
  fe::api::Config cfg;
  if (keyed) cfg.api_keys = {"test-key"};
  cfg.route_allow = {"/v1/", "/health", "/metrics", "/version"};
  fe::api::App app(std::move(cfg), {}, nullptr);
  fe::http::Server server({}, [&](auto req, auto resp) { app.handle(req, resp); });
  server.start();

  auto check = [&](const std::string& method_path, int status, const std::string& key = "") {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(server.port());
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0 || connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr))
      throw std::runtime_error("cannot connect to test server");
    std::string request = method_path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
    if (!key.empty()) request += "Authorization: Bearer " + key + "\r\n";
    request += "\r\n";
    if (send(fd, request.data(), request.size(), 0) != ssize_t(request.size()))
      throw std::runtime_error("cannot send test request");
    std::string reply;
    char buf[4096];
    ssize_t n;
    while ((n = recv(fd, buf, sizeof buf, 0)) > 0) reply.append(buf, n);
    close(fd);
    if (n < 0 || !reply.starts_with("HTTP/1.1 " + std::to_string(status) + " "))
      throw std::runtime_error(method_path + " expected " + std::to_string(status) + ", got " + reply.substr(0, reply.find("\r\n")));
    if (status == 401 && (!reply.ends_with("\r\n\r\n{\"error\":\"Unauthorized\"}") || reply.find("\r\nallow:") != std::string::npos))
      throw std::runtime_error(method_path + " disclosed route information");
  };

  check("GET /health", 200);
  check("GET /metrics", 200, keyed ? "test-key" : "");
  check("GET /unknown", 404, keyed ? "test-key" : "");
  if (keyed) {
    for (const auto* path : {"/metrics", "/metrics/", "/health", "/v1/models", "/v1/unknown", "/unknown"}) {
      check(std::string("OPTIONS ") + path, 401);
      check(std::string("OPTIONS ") + path, 401, "wrong-key");
    }
    check("GET /metrics", 401);
    check("OPTIONS /v1/models", 405, "test-key");
  }
}
}  // namespace

int main() {
  check_frontend(true);
  check_frontend(false);
}
