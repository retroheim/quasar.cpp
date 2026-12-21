#include "server-service.h"
#include "server-common.h"
#include "server-models.h"

#include "build-info.h"
#include "common.h"
#include "log.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#include <aclapi.h>
#else
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

std::filesystem::path server_service_dir() {
    return fs_get_config_directory();
}

std::filesystem::path server_service_lock_path() {
    return server_service_dir() / "service.json";
}

std::filesystem::path server_service_mutex_path() {
    return server_service_dir() / "service.lock";
}

std::filesystem::path server_service_default_sock() {
    return server_service_dir() / "service.sock";
}

std::filesystem::path server_service_log_path() {
    return server_service_dir() / "service.log";
}

int server_service_current_pid() {
#if defined(_WIN32)
    return (int) GetCurrentProcessId();
#else
    return (int) getpid();
#endif
}

bool server_service_running() {
    common_file_lock probe(server_service_mutex_path().string());
    return !probe.acquire([]() { return false; });
}

void server_service_pid_kill(int pid) {
    if (pid <= 0) {
        return;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD) pid);
    if (h != nullptr) {
        TerminateProcess(h, 1);
        CloseHandle(h);
    }
#else
    kill((pid_t) pid, SIGKILL);
#endif
}

std::optional<server_service_lock> server_service_lock::read() {
    std::ifstream in(server_service_lock_path());
    if (!in) {
        return std::nullopt;
    }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        json data = json::parse(raw);
        server_service_lock lock;
        lock.pid   = json_value(data, "pid",   0);
        lock.host  = json_value(data, "host",  std::string());
        lock.port  = json_value(data, "port",  0);
        lock.sock  = json_value(data, "sock",  std::string());
        lock.sock_id = json_value(data, "sock_id", std::string());
        lock.build = json_value(data, "build", std::string());
        lock.id    = json_value(data, "id",    std::string());
        lock.auth  = json_value(data, "auth",  false);
        lock.cwd   = json_value(data, "cwd",   std::string());
        lock.args  = json_value(data, "args",  std::vector<std::string>());
        return lock;
    } catch (const std::exception & e) {
        LOG_WRN("failed to read the service lock file: %s\n", e.what());
        return std::nullopt;
    }
}

void server_service_lock::write() const {
    std::error_code ec;
    common_create_directories(server_service_dir(), ec);
    json data = {
        {"pid",   pid},
        {"host",  host},
        {"port",  port},
        {"sock",  sock},
        {"sock_id", sock_id},
        {"build", build},
        {"id",    id},
        {"auth",  auth},
        {"args",  args},
        {"cwd",   cwd},
    };
#if defined(_WIN32)
    fs_write_atomic(server_service_lock_path(), data.dump(2));
#else
    const auto path = server_service_lock_path();
    const auto contents = data.dump(2);
    std::string tmp = path.string() + ".XXXXXX";
    const int fd = mkstemp(tmp.data()); // mode 0600 before any arguments reach disk
    if (fd < 0) {
        throw std::runtime_error("failed to create service record");
    }
    const ssize_t written = ::write(fd, contents.data(), contents.size());
    if (close(fd) != 0 || written != (ssize_t) contents.size() || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        throw std::runtime_error("failed to publish service record");
    }
#endif
}

void server_service_lock::remove() {
    auto lock = read();
    if (!lock.has_value() || lock->pid != server_service_current_pid()) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(server_service_lock_path(), ec);
}

server_service_response server_service_request(const std::string & sock, const std::string & method, const std::string & path, const std::string & body) {
    httplib::Client cli(sock);
    cli.set_address_family(AF_UNIX);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);

    httplib::Result res;
    if (method == "GET") {
        res = cli.Get(path);
    } else if (method == "POST") {
        res = cli.Post(path, body, "application/json");
    } else if (method == "DELETE") {
        res = cli.Delete(path);
    } else {
        throw std::invalid_argument("unsupported method: " + method);
    }
    if (!res) {
        throw std::runtime_error("cannot reach the service at " + sock + ": " + httplib::to_string(res.error()));
    }
    return { res->status, res->body };
}

//
// routes
//

static void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data) {
    res->status = 200;
    res->data = safe_json_to_str(response_data);
}

static void res_err(std::unique_ptr<server_http_res> & res, const json & error_data) {
    res->status = json_value(error_data, "code", 500);
    res->data = safe_json_to_str({{ "error", error_data }});
}

// The service socket has no API key. Only the owner may access the directory.
static bool server_service_dir_private(const std::filesystem::path & dir, bool fix) {
#if defined(_WIN32)
    (void) fix;
    HANDLE token;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        return false;
    }
    alignas(TOKEN_USER) BYTE buf[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
    DWORD size;
    const BOOL ok = GetTokenInformation(token, TokenUser, buf, sizeof(buf), &size);
    CloseHandle(token);
    if (!ok) {
        return false;
    }
    PSID user = reinterpret_cast<TOKEN_USER *>(buf)->User.Sid;
    PSID owner = nullptr;
    PACL acl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetNamedSecurityInfoW(dir.c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                              &owner, nullptr, &acl, nullptr, &sd) != ERROR_SUCCESS) {
        return false;
    }
    bool safe = owner && EqualSid(owner, user) && acl;
    for (DWORD i = 0; safe && i < acl->AceCount; ++i) {
        void * raw = nullptr;
        if (!GetAce(acl, i, &raw)) {
            safe = false;
            break;
        }
        auto * ace = static_cast<ACCESS_ALLOWED_ACE *>(raw);
        if (ace->Header.AceType == ACCESS_DENIED_ACE_TYPE) {
            continue;
        }
        // Check inherited grants too. The socket and record inherit this DACL.
        PSID sid = &ace->SidStart;
        safe = ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE &&
               (EqualSid(sid, user) || IsWellKnownSid(sid, WinLocalSystemSid) || IsWellKnownSid(sid, WinBuiltinAdministratorsSid));
    }
    LocalFree(sd);
    return safe;
#else
    struct stat st;
    if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) {
        return false;
    }
    if ((st.st_mode & (S_IRWXG | S_IRWXO)) == 0) {
        return true;
    }
    return fix && chmod(dir.c_str(), st.st_mode & ~(S_IRWXG | S_IRWXO)) == 0;
#endif
}

// Only reclaim the socket published by this config directory, even if another router uses the same path.
static std::string service_socket_id(const std::filesystem::path & path) {
#if defined(_WIN32)
    HANDLE file = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return {};
    }
    FILE_ATTRIBUTE_TAG_INFO tag{};
    BY_HANDLE_FILE_INFORMATION info{};
    const bool ok = GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                    (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) && tag.ReparseTag == IO_REPARSE_TAG_AF_UNIX &&
                    GetFileInformationByHandle(file, &info);
    CloseHandle(file);
    if (!ok) {
        return {};
    }
    return std::to_string(info.dwVolumeSerialNumber) + ":" + std::to_string(info.nFileIndexHigh) + ":" + std::to_string(info.nFileIndexLow);
#else
    struct stat st;
    if (lstat(path.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode)) {
        return {};
    }
    return std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino);
#endif
}

bool server_service::init(const common_params & params,
                          server_models_routes & models_routes,
                          const std::function<void(server_http_context &)> & register_routes,
                          const wrap_t & wrap,
                          std::function<void()> stop_server) {
    sock = params.service_sock;
    host = params.hostnames.empty() ? "" : params.hostnames[0];

    // httplib reports a socket path that does not fit in sockaddr_un as a failed bind
    if (sock.size() >= sizeof(sockaddr_un::sun_path)) {
        SRV_ERR("service socket path is %zu bytes, the limit is %zu: %s\n", sock.size(), sizeof(sockaddr_un::sun_path), sock.c_str());
        return false;
    }

    {
        std::error_code ec_dir;
        common_create_directories(server_service_dir(), ec_dir);
        std::filesystem::path sock_dir = std::filesystem::u8path(sock).parent_path();
        if (sock_dir.empty()) {
            sock_dir = ".";
        }
        const bool own_dir = std::filesystem::equivalent(sock_dir, server_service_dir(), ec_dir);
        if (!server_service_dir_private(server_service_dir(), true) || (!own_dir && !server_service_dir_private(sock_dir, false))) {
            SRV_ERR("the service socket has no API key, its directory must be owned by this user and closed to others: %s\n", (own_dir ? server_service_dir() : sock_dir).string().c_str());
            return false;
        }
    }

    // the mutex makes this process the only service of the config directory before anything binds
    mutex = std::make_unique<common_file_lock>(server_service_mutex_path().string());
    if (!mutex->acquire([]() { return false; })) {
        auto lock = server_service_lock::read();
        SRV_ERR("a service is already running with pid %d\n", lock.has_value() ? lock->pid : 0);
        return false;
    }
    std::error_code ec;
    const auto socket_path = std::filesystem::u8path(sock);
    const auto status = std::filesystem::symlink_status(socket_path, ec);
    if (std::filesystem::exists(status)) {
        const auto previous = server_service_lock::read();
        if (!previous || previous->sock != sock || previous->sock_id.empty() ||
                previous->sock_id != service_socket_id(socket_path) || !std::filesystem::remove(socket_path, ec)) {
            SRV_ERR("refusing to replace service socket path: %s\n", sock.c_str());
            return false;
        }
    }

    auth = !params.api_keys.empty();
    {
        std::random_device rd;
        id = std::to_string(((uint64_t) rd() << 32) | rd());
    }
    params_service = params;
    params_service.hostnames = { sock };
    params_service.api_prefix.clear();
    params_service.api_keys.clear();
    params_service.ssl_file_key.clear();
    params_service.ssl_file_cert.clear();
    params_service.n_threads_http = 4;
    ctx.emplace();
    if (!ctx->init(params_service)) {
        SRV_ERR("%s", "failed to initialize the service socket\n");
        return false;
    }

    server_models & models = models_routes.models;

    this->get_status = [this, &models, &models_routes](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json running = json::array();
        for (const auto & meta : models.get_all_meta()) {
            if (meta.is_running()) {
                running.push_back(meta.name);
            }
        }
        res_ok(res, {
            {"pid",     server_service_current_pid()},
            {"id",      id},
            {"auth",    auth},
            {"host",    models_routes.params.hostnames[0]},
            {"port",    models_routes.params.port},
            {"sock",    models_routes.params.service_sock},
            {"build",   std::string(llama_build_info())},
            {"running", running},
        });
        return res;
    };

    this->post_spawn = [&models](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);

        server_models::spawn_options opts;
        opts.args    = json_value(body, "args",    std::vector<std::string>());
        opts.cwd     = json_value(body, "cwd",     std::string());
        opts.name    = json_value(body, "name",    std::string());
        opts.replace = json_value(body, "replace", false);
        if (body.contains("env")) {
            for (const auto & [key, value] : body.at("env").items()) {
                if (!value.is_string()) {
                    throw std::invalid_argument("env values must be strings");
                }
                opts.env[key] = value.get<std::string>();
            }
        }

        std::string name = models.spawn(opts);
        res_ok(res, {{"model", name}});
        return res;
    };

    this->post_stop = [this, stop_server](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        if (!req.body.empty() && json_value(json::parse(req.body), "id", id) != id) {
            res_err(res, format_error_response("service instance has changed", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        // the answer goes out before the listener stops
        std::thread([stop_server]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            stop_server();
        }).detach();
        res_ok(res, {{"success", true}});
        return res;
    };

    this->get_logs = [&models, &models_routes](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        std::string name = req.get_param("model");
        if (name.empty()) {
            res_err(res, format_error_response("model is missing from the request", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto meta = models.get_meta(name);
        if (!meta.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        auto ring = models.get_log_ring(meta->name);
        if (ring == nullptr) {
            res_err(res, format_error_response("model has not been started", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        const bool follow = req.get_param("follow") == "1" || req.get_param("follow") == "true";

        res->status       = 200;
        res->content_type = "text/plain; charset=utf-8";
        auto seq = std::make_shared<uint64_t>(0);
        res->next = [ring, seq, follow, &req, &models_routes](std::string & output) -> bool {
            output.clear();
            while (true) {
                std::vector<std::string> lines;
                const bool more = ring->read(*seq, lines, 200);
                for (const auto & line : lines) {
                    output += line;
                }
                if (!output.empty()) {
                    return true;
                }
                if (!more || !follow || req.should_stop() || models_routes.stopping.load(std::memory_order_relaxed)) {
                    return false;
                }
            }
        };
        return res;
    };

    register_routes(*ctx);
    ctx->get ("/service/status", wrap(get_status));
    ctx->post("/service/spawn",  wrap(post_spawn));
    ctx->post("/service/stop",   wrap(post_stop));
    ctx->get ("/service/logs",   wrap(get_logs));
    return true;
}

bool server_service::start() {
    if (!ctx->start()) {
        SRV_ERR("%s", "failed to start the service socket\n");
        return false;
    }
    sock_id = service_socket_id(std::filesystem::u8path(sock));
    if (sock_id.empty()) {
        SRV_ERR("failed to identify service socket: %s\n", sock.c_str());
        return false;
    }
#if !defined(_WIN32)
    if (chmod(sock.c_str(), S_IRUSR | S_IWUSR) != 0) {
        SRV_ERR("failed to restrict service socket permissions: %s\n", sock.c_str());
        return false;
    }
#endif
    ctx->is_ready.store(true);
    return true;
}

void server_service::stop() {
    ctx->stop();
}

void server_service::write_lock(int port, int argc, char ** argv) {
    server_service_lock lock;
    lock.pid   = server_service_current_pid();
    lock.host  = host;
    lock.port  = port;
    lock.sock  = sock;
    lock.sock_id = sock_id;
    lock.build = llama_build_info();
    lock.id    = id;
    lock.auth  = auth;
    lock.cwd   = std::filesystem::current_path().string();
    for (int i = 1; i < argc; i++) {
        std::string option = argv[i];
        std::replace(option.begin(), option.end(), '_', '-');
        if (option == "--api-key" || option == "--hf-token" || option == "-hft" || option == "--connect-code") {
            i++;
        } else {
            lock.args.emplace_back(argv[i]);
        }
    }
    lock.write();
    SRV_INF("service listening on unix://%s\n", sock.c_str());
}

void server_service::shutdown() {
    ctx->stop();
    ctx->join();
    std::error_code ec;
    const auto path = std::filesystem::u8path(sock);
    if (!sock_id.empty() && service_socket_id(path) == sock_id) {
        std::filesystem::remove(path, ec);
    }
    server_service_lock::remove();
}
