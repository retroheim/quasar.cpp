#pragma once

#include "common.h"
#include "file-lock.h"
#include "server-http.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// the service: a router that also listens on a UNIX socket for 'llama service' and 'llama serve'.
// the socket carries the whole router API without an API key, plus the routes below. the lock
// file next to it says which process runs the service and how to reach it; the mutex file is
// locked by the running service for its whole life, the OS releases it when the process dies

struct server_models_routes;

enum class server_service_mode { disabled, enabled, require_auth };

// under the user config directory
std::filesystem::path server_service_dir();
std::filesystem::path server_service_lock_path();
std::filesystem::path server_service_mutex_path();
std::filesystem::path server_service_default_sock();
std::filesystem::path server_service_log_path();

struct server_service_lock {
    int         pid  = 0;
    std::string host;
    int         port = 0;
    std::string sock;
    std::string sock_id;
    std::string build;
    std::string cwd;
    std::string id;    // one per service start, tells a service from the one that replaced it at the same pid
    bool        auth = false; // the TCP listener requires an API key
    // the service was started with these, for a restart; an inline --api-key is never kept
    std::vector<std::string> args;

    // nullopt when there is no lock file or it is unreadable
    static std::optional<server_service_lock> read();
    void write() const;
    // only when the lock names this process
    static void remove();
};

// true while a process holds the service mutex
bool server_service_running();

int  server_service_current_pid();
void server_service_pid_kill(int pid);

// a request over the service socket; throws when the socket is unreachable
struct server_service_response {
    int         status = 0;
    std::string body;
};
server_service_response server_service_request(const std::string & sock, const std::string & method, const std::string & path, const std::string & body = "");

// the socket listener of a router, see server_run_router()
struct server_service {
    using wrap_t = std::function<server_http_context::handler_t(server_http_context::handler_t)>;

    // register_routes puts the router API on the socket, wrap is the exception wrapper of the router;
    // false when another service runs or the socket cannot be set up
    bool init(const common_params & params,
              server_models_routes & models_routes,
              const std::function<void(server_http_context &)> & register_routes,
              const wrap_t & wrap,
              std::function<void()> stop_server);

    bool start();
    void stop(); // from the shutdown handler
    void write_lock(int port, int argc, char ** argv); // throws when the lock file cannot be written
    void shutdown(); // join, remove the socket file and the lock

private:
    common_params params_service; // the listener keeps a reference to it
    std::unique_ptr<common_file_lock> mutex; // held until the process exits
    std::string host; // of the TCP listener, for the lock file
    std::string sock;
    std::string sock_id;
    std::string id;   // of this start, in the lock file and the status
    bool        auth = false; // the TCP listener has an API key
    std::optional<server_http_context> ctx;

    server_http_context::handler_t get_status;
    server_http_context::handler_t post_spawn;
    server_http_context::handler_t post_stop;
    server_http_context::handler_t get_logs;
};
