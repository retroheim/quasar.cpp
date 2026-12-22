#include "server-common.h"
#include "server-service.h"

#include "common.h"
#include "preset.h"
#include "subproc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

int llama_server(int argc, char ** argv, server_service_mode service_mode);
int llama_service(int argc, char ** argv);

static void print_usage() {
    printf(
        "Usage: llama service <command> [server options]\n"
        "\n"
        "Commands:\n"
        "  start    Start the service in the background\n"
        "  stop     Stop the service and every model it runs\n"
        "  restart  Stop the service, then start it again with the same options\n"
        "  status   Show whether the service is running\n"
        "  run      Run the service in the foreground\n"
        "\n"
        "Server options such as --port, --host or --models-max are passed to the server.\n");
}

// -hf is left to the server, as a preset repo makes a router
static bool check_service_args(const std::vector<std::string> & args, const server_service_lock * previous = nullptr, const char * cwd = nullptr) {
    std::vector<std::string> argv_s = { "llama-server" };
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & a : argv_s) {
        argv.push_back(a.data());
    }
    try {
        common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
        const auto preset = ctx.load_from_args((int) argv.size(), argv.data());
        for (const char * key : { "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_DOCKER_REPO" }) {
            std::string val;
            if (preset.get_option(key, val)) {
                fprintf(stderr, "error: the service runs a router, remove the model options (-m, -mu, -dr) and spawn models through the service\n");
                return false;
            }
        }
        if (!previous) {
            return true;
        }

        // Run only side-effect-free checks here. The full parser can truncate the active log.
        for (const char * name : { "help", "version", "cache-list", "list-devices", "completion-bash" }) {
            if (preset.options.count(ctx.key_to_opt.at(name))) {
                fprintf(stderr, "error: --%s exits without starting a service\n", name);
                return false;
            }
        }
        for (const auto & [opt, value] : preset.options) {
            if (opt.handler_int) {
                try {
                    std::stoi(value);
                } catch (const std::exception &) {
                    fprintf(stderr, "error: expected an integer for %s\n", opt.args.front());
                    return false;
                }
            }
        }

        common_params params;
        for (const std::string key : { "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE" }) {
            const auto & opt = ctx.key_to_opt.at(key);
            auto apply = [&](std::string value) {
                if (cwd && key == "LLAMA_ARG_API_KEY_FILE") {
                    value = (std::filesystem::path(cwd) / value).string();
                }
                opt.handler_string(params, value);
            };
            std::string value;
            if (opt.get_value_from_env(value)) {
                apply(value);
            }
            if (preset.get_option(key, value)) {
                apply(value);
            }
        }
        if (previous->auth && params.api_keys.empty()) {
            fprintf(stderr, "error: the service uses an API key and the record does not keep it, pass --api-key-file (or set LLAMA_API_KEY) to restart\n");
            return false;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "invalid service options: %s\n", e.what());
        return false;
    }
    return true;
}

static void set_env(const char * key, const char * value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

static int service_run(std::vector<std::string> args, bool detached, bool require_auth) {
    if (detached) {
#if !defined(_WIN32)
        setsid(); // the terminal that started the service must not reach it
#endif
        std::error_code ec;
        common_create_directories(server_service_dir(), ec);
        const std::string log = server_service_log_path().string();
        // the pipes of the process that started the service go away with it
        if (freopen(log.c_str(), "a", stdout) == nullptr || freopen(log.c_str(), "a", stderr) == nullptr) {
            return 1;
        }
        // the log is read while the service runs, and MSVC has no line buffering
        setvbuf(stdout, nullptr, _IONBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
    }

    // the router re-invokes this binary as 'llama serve' for its children
    set_env("LLAMA_APP_CMD", "serve");

    std::vector<std::string> argv_s = { "llama-server" };
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & a : argv_s) {
        argv.push_back(a.data());
    }
    return llama_server((int) argv.size(), argv.data(), require_auth ? server_service_mode::require_auth : server_service_mode::enabled);
}

// expect_auth: the service had an API key on its TCP listener before, a restart must not drop it
static int service_start(const std::vector<std::string> & args, bool expect_auth = false, const char * cwd = nullptr) {
    auto lock = server_service_lock::read();
    if (lock.has_value() && server_service_running()) {
        printf("service is already running (pid %d) at http://%s:%d\n", lock->pid, lock->host.c_str(), lock->port);
        return 0;
    }

    std::string exe;
    try {
        exe = get_server_exec_path().string();
    } catch (const std::exception & e) {
        fprintf(stderr, "error: cannot find the llama binary: %s\n", e.what());
        return 1;
    }

    std::vector<std::string> cmd = { exe, "service", "run", expect_auth ? "--detached-auth" : "--detached" };
    cmd.insert(cmd.end(), args.begin(), args.end());

    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_no_window | subprocess_option_inherit_environment, {}, cwd)) {
        fprintf(stderr, "error: failed to start the service\n");
        return 1;
    }

    // wait until the service answers on its socket
    for (int i = 0; i < 300; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        lock = server_service_lock::read();
        if (lock.has_value() && server_service_running()) {
            try {
                auto res = server_service_request(lock->sock, "GET", "/service/status");
                if (res.status == 200) {
                    const auto status = json::parse(res.body);
                    if (json_value(status, "id", std::string()) != lock->id || (expect_auth && !lock->auth)) {
                        continue;
                    }
                    printf("service started (pid %d), listening on http://%s:%d\n", lock->pid, lock->host.c_str(), lock->port);
                    return 0;
                }
            } catch (const std::exception &) {
                // not listening yet
            }
        }
        if (!proc.alive()) {
            break;
        }
    }
    fprintf(stderr, "error: the service did not start, see %s\n", server_service_log_path().string().c_str());
    return 1;
}

static int service_stop(const std::optional<server_service_lock> & lock) {
    if (!lock.has_value() || !server_service_running()) {
        printf("service is not running\n");
        return 0;
    }

    // the record and the process holding the lock must be the same service
    auto is_same = [&lock]() {
        auto cur = server_service_lock::read();
        return cur.has_value() && cur->pid == lock->pid && cur->id == lock->id;
    };

    try {
        auto res = server_service_request(lock->sock, "GET", "/service/status");
        json status = json::parse(res.body);
        if (res.status != 200 || json_value(status, "pid", 0) != lock->pid || json_value(status, "id", std::string()) != lock->id) {
            fprintf(stderr, "error: the service at %s is not the one in the record, not stopping it\n", lock->sock.c_str());
            return 1;
        }
        const auto stopped = server_service_request(lock->sock, "POST", "/service/stop", json{{"id", lock->id}}.dump());
        if (stopped.status != 200) {
            fprintf(stderr, "error: the service rejected the stop request\n");
            return 1;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    // a successor that took over the lock is not ours to wait for
    for (int i = 0; i < 300 && server_service_running() && (is_same() || !server_service_lock::read().has_value()); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (server_service_running() && is_same()) {
        fprintf(stderr, "service did not stop in time, killing pid %d\n", lock->pid);
        server_service_pid_kill(lock->pid);
        for (int i = 0; i < 50 && server_service_running() && is_same(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (server_service_running() && is_same()) {
            fprintf(stderr, "error: could not confirm service exit\n");
            return 1;
        }
    }
    printf("service stopped\n");
    return 0;
}

static int service_status() {
    auto lock = server_service_lock::read();
    if (!lock.has_value() || !server_service_running()) {
        printf("service is not running\n");
        return 1;
    }
    try {
        auto res = server_service_request(lock->sock, "GET", "/service/status");
        if (res.status != 200) {
            throw std::runtime_error("status " + std::to_string(res.status));
        }
        json status = json::parse(res.body);
        printf("service is running (pid %d)\n", json_value(status, "pid", lock->pid));
        printf("  address: http://%s:%d\n", lock->host.c_str(), lock->port);
        printf("  socket:  %s\n", lock->sock.c_str());
        printf("  build:   %s\n", json_value(status, "build", std::string()).c_str());
        const auto running = json_value(status, "running", std::vector<std::string>());
        printf("  running: %s\n", running.empty() ? "none" : string_join(running, ", ").c_str());
    } catch (const std::exception & e) {
        printf("service (pid %d) is not responding: %s\n", lock->pid, e.what());
        return 1;
    }
    return 0;
}

int llama_service(int argc, char ** argv) {
    const std::string cmd = argc >= 2 ? argv[1] : "";
    std::vector<std::string> args;
    for (int i = 2; i < argc; i++) {
        args.push_back(argv[i]);
    }

    if (cmd == "start") {
        return check_service_args(args) ? service_start(args) : 1;
    }
    if (cmd == "stop") {
        return service_stop(server_service_lock::read());
    }
    if (cmd == "restart") {
        auto lock = server_service_lock::read();
        const bool expect_auth = lock.has_value() && lock->auth;
        const char * cwd = nullptr;
        if (args.empty() && lock.has_value()) {
            args = lock->args;
            if (!lock->cwd.empty()) {
                std::error_code ec;
                if (!std::filesystem::is_directory(lock->cwd, ec)) {
                    fprintf(stderr, "error: original service directory is unavailable: %s\n", lock->cwd.c_str());
                    return 1;
                }
                cwd = lock->cwd.c_str();
            }
        }
        if (!check_service_args(args, lock ? &*lock : nullptr, cwd)) {
            return 1;
        }
        // A different service may have taken over while we checked the restart arguments.
        if (service_stop(lock) != 0) {
            return 1;
        }
        return service_start(args, expect_auth, cwd);
    }
    if (cmd == "status") {
        return service_status();
    }
    if (cmd == "run") {
        const bool require_auth = !args.empty() && args.front() == "--detached-auth";
        const bool detached = require_auth || (!args.empty() && args.front() == "--detached");
        if (detached) {
            args.erase(args.begin());
        }
        if (!check_service_args(args)) {
            return 1;
        }
        return service_run(args, detached, require_auth);
    }

    print_usage();
    if (!cmd.empty() && cmd != "help" && cmd != "--help" && cmd != "-h") {
        fprintf(stderr, "error: unknown command '%s'\n", cmd.c_str());
        return 1;
    }
    return 0;
}
