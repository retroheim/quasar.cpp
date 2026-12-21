import json
import os
import socket
import subprocess
import pytest
import time
from concurrent.futures import ThreadPoolExecutor
from utils import *

# the service: a router with a UNIX socket that 'llama serve' spawns models through

# the client side of these tests needs AF_UNIX, which Python does not offer on Windows
pytestmark = pytest.mark.skipif(os.name == "nt", reason="Python has no AF_UNIX socket on Windows")

server: ServerProcess

MODEL = "ggml-org-dev/test-model-stories260K:F32"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()
    port = server.server_port
    # the service refuses a socket in a directory that others can enter
    os.makedirs("tmp", exist_ok=True)
    os.chmod("tmp", 0o700)
    server.service_sock = f"tmp/service-{port}.sock"
    server.config_dir = f"tmp/config-{port}"


def _find(model_id: str) -> dict | None:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body["data"]:
        if item["id"] == model_id:
            return item
    return None


def _model(model_id: str) -> dict:
    item = _find(model_id)
    assert item is not None, f"model {model_id} is not listed"
    return item


def _wait_for_status(model_id: str, desired: set[str], timeout: int = 60) -> str:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        item = _find(model_id)
        last = item["status"]["value"] if item else "missing"
        if last in desired:
            return last
        time.sleep(0.2)
    raise AssertionError(f"model {model_id} stayed in {last}, wanted {desired}")


def _spawn(args: list[str], **kwargs) -> ServerResponse:
    return server.make_sock_request("POST", "/service/spawn", data={
        "args": args,
        "cwd": os.getcwd(),
        **kwargs,
    })


def _lock_path() -> str:
    return os.path.join(server.config_dir, "llama.cpp", "service.json")


def _wait_for_lock(timeout: int = 10) -> dict:
    # /health answers before the router writes service.json
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(_lock_path()) as f:
                lock = json.load(f)
            if lock.get("pid") == server.process.pid:
                return lock
        except (FileNotFoundError, ValueError):
            pass
        time.sleep(0.1)
    raise AssertionError("service.json was not written")


def test_service_status_and_lock():
    global server
    server.start()
    _wait_for_lock()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid
    assert res.body["port"] == server.server_port
    assert res.body["build"].startswith("b")
    assert res.body["running"] == []
    assert server.make_sock_request("POST", "/service/stop", data={"id": "stale"}).status_code == 400

    with open(_lock_path()) as f:
        lock = json.load(f)
    assert lock["pid"] == server.process.pid
    assert lock["port"] == server.server_port
    assert lock["sock"] == os.path.abspath(server.service_sock)
    assert "--service-sock" in lock["args"]
    assert lock["cwd"] == os.getcwd()
    assert os.stat(_lock_path()).st_mode & 0o777 == 0o600
    assert os.stat(server.service_sock).st_mode & 0o777 == 0o600

    # the service routes are not on the TCP port
    res = server.make_request("GET", "/service/status")
    assert res.status_code == 404


def test_service_redacts_inline_credentials():
    server.api_key = "test-api-secret"
    server.start()
    lock = _wait_for_lock()
    assert lock["auth"]
    assert "--api-key" not in lock["args"]
    assert server.api_key not in lock["args"]


def test_service_rejects_restart_before_stopping(tmp_path):
    server.api_key = "test-key"
    server.start()
    lock = _wait_for_lock()
    assert server.process is not None
    app = os.path.join(os.path.dirname(server.process.args[0]), "llama")
    if not os.path.isfile(app):
        raise pytest.skip.Exception("requires the llama-app target")

    env = dict(os.environ, XDG_CONFIG_HOME=os.path.abspath(server.config_dir))
    env.pop("LLAMA_API_KEY", None)
    env.pop("LLAMA_ARG_API_KEY_FILE", None)
    log = tmp_path / "active.log"
    log.write_text("keep this log")

    def reject(*args):
        result = subprocess.run([app, "service", "restart", "--log-file", str(log), *args], env=env, timeout=15)
        assert result.returncode == 1
        assert server.make_sock_request("GET", "/service/status").body["id"] == lock["id"]
        assert log.read_text() == "keep this log"

    for args in (["-m", "missing.gguf"], ["--port"], ["--port", "bad"], ["--invalid"], ["--help"], ["-cl"]):
        reject("--api-key", "replacement", *args)

    keys = tmp_path / "keys"
    reject("--api-key-file", str(keys))
    keys.write_text("# no usable keys\n")
    reject("--api-key-file", str(keys))


@pytest.mark.parametrize("same_config", [True, False])
def test_service_second_router_is_refused(same_config):
    global server
    server.start()
    # A second router must not take over a live socket before the first publishes its record.
    _wait_for_lock()
    os.remove(_lock_path())
    other = ServerPreset.router()
    other.server_port = server.server_port + 1
    other.service_sock = server.service_sock
    other.config_dir = server.config_dir if same_config else server.config_dir + "-other"
    with pytest.raises(RuntimeError):
        other.start()
    other.stop()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid


@pytest.mark.parametrize("replace_with_socket", [False, True])
def test_service_preserves_replacement_on_shutdown(replace_with_socket):
    server.start()
    _wait_for_lock()
    os.unlink(server.service_sock)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as replacement:
        if replace_with_socket:
            replacement.bind(server.service_sock)
            replacement.listen()
        else:
            with open(server.service_sock, "x") as f:
                f.write("replacement")
        try:
            before = os.lstat(server.service_sock)
            server.stop()
            assert os.path.samestat(before, os.lstat(server.service_sock))
        finally:
            if os.path.exists(server.service_sock):
                os.unlink(server.service_sock)


def test_service_recovers_own_socket_after_crash():
    server.start()
    before = _wait_for_lock()
    server.process.kill()
    server.stop()
    assert os.path.exists(server.service_sock)
    server.start()
    after = _wait_for_lock()
    assert before["id"] != after["id"]
    assert server.make_sock_request("GET", "/service/status").body["pid"] == after["pid"]


def test_service_starts_over_stale_lock():
    global server
    # a crashed service left its service.json, and its pid now belongs to another process
    os.makedirs(os.path.dirname(_lock_path()), exist_ok=True)
    with open(_lock_path(), "w") as f:
        json.dump({"pid": os.getpid(), "host": "127.0.0.1", "port": 1, "sock": server.service_sock, "build": "b0", "args": []}, f)
    server.start()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid


def test_service_socket_serves_router_api():
    global server
    server.start()
    res = server.make_sock_request("GET", "/models")
    assert res.status_code == 200
    assert any(item["id"] == MODEL for item in res.body["data"])


def test_service_spawn_with_args():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256", "--alias", "tiny", "-hft", "test-hf-secret"])
    assert res.status_code == 200
    assert res.body["model"] == MODEL
    assert _wait_for_status(MODEL, {"loaded"}) == "loaded"

    item = _model(MODEL)
    assert item["source"] == "spawned"
    assert "test-hf-secret" not in json.dumps(item)
    assert "tiny" in item["aliases"]
    conflict = _spawn(["-hf", MODEL], name="tiny")
    assert conflict.status_code == 400
    assert "alias" in conflict.body["error"]["message"]
    args = item["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "256"

    # a request without a model is refused, even with one model running
    res = server.make_request("POST", "/v1/chat/completions", data={
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 400

    # the alias routes to it
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": "tiny",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200

    res = server.make_sock_request("GET", "/service/status")
    assert res.body["running"] == [MODEL]


def test_service_spawn_reserved_args_are_stripped(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_ARG_SERVICE_SOCK", server.service_sock)
    monkeypatch.setenv("LLAMA_SERVER_CHILD_ROLE", "measure")
    server.start()
    res = _spawn(["-hf", MODEL, "--port", "1234", "--models-max", "99"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    args = _model(MODEL)["status"]["args"]
    assert args[args.index("--port") + 1] != "1234"
    assert "--models-max" not in args


def test_service_spawn_bad_args():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "--no-such-flag"])
    assert res.status_code == 400
    res = _spawn(["-c", "256"])
    assert res.status_code == 400
    assert "no model" in res.body["error"]["message"]
    assert _model(MODEL)["status"]["value"] == "unloaded"


def test_service_spawn_replace():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = _spawn(["-hf", MODEL, "-c", "512"])
    assert res.status_code == 400
    assert "already running" in res.body["error"]["message"]

    # A rejected replacement must leave the running worker alone.
    other = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    assert _find(other) is not None
    res = _spawn(["-hf", MODEL, "--alias", other], replace=True)
    assert res.status_code == 400
    assert "alias" in res.body["error"]["message"]
    assert _model(MODEL)["status"]["value"] == "loaded"

    res = _spawn(["-hf", MODEL, "-c", "512"], replace=True)
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    args = _model(MODEL)["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "512"


def test_service_spawned_model_restores_cache_entry_on_unload():
    global server
    server.start()
    before = _model(MODEL)
    assert before["source"] == "cache"

    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    assert _model(MODEL)["source"] == "spawned"

    res = server.make_request("POST", "/models/unload", data={"model": MODEL})
    assert res.status_code == 200
    _wait_for_status(MODEL, {"unloaded"})
    after = _model(MODEL)
    assert after["source"] == "cache"
    args = after["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "1024"  # the router's own -c, not the spawn's


def test_service_shadow_alias_and_failed_reload(tmp_path):
    preset = tmp_path / "models.ini"
    original = f"[original]\nhf-repo = {MODEL}\nalias = reserved\n"
    preset.write_text(original)
    server.models_preset = str(preset)
    server.start()
    assert "reserved" in _model("original")["aliases"]

    assert _spawn(["-hf", MODEL, "--alias", "active"], name="original").status_code == 200
    _wait_for_status("original", {"loaded"})
    assert _spawn(["-hf", MODEL], name="reserved").status_code == 400
    assert _spawn(["-hf", MODEL, "--alias", "reserved"], name="other").status_code == 400

    # A rejected preset must release requests waiting for reload to finish.
    preset.write_text(original + f"[active]\nhf-repo = {MODEL}\n")
    res = server.make_request("GET", "/models?reload=1")
    assert res.status_code >= 400
    assert "alias" in res.body["error"]["message"]
    res = server.make_sock_request("POST", "/service/spawn", data={"name": "other", "args": ["-hf", MODEL]}, timeout=10)
    assert res.status_code == 200


def test_service_spawn_hf_without_tag():
    global server
    server.start()
    res = _spawn(["-hf", MODEL.split(":")[0], "-c", "256"])
    assert res.status_code == 200
    assert res.body["model"] == MODEL
    _wait_for_status(MODEL, {"loaded"})
    assert _model(MODEL)["source"] == "spawned"
    assert _find(MODEL.split(":")[0]) is None


def test_service_with_model_is_refused():
    global server
    server.model_hf_repo = MODEL
    with pytest.raises(RuntimeError):
        server.start()


def test_service_spawned_model_is_evicted():
    global server
    server.models_max = 1
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    # another model takes the only slot
    other = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": other,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200

    # the evicted spawn keeps its entry, also across a reload
    item = _model(MODEL)
    assert item["status"]["value"] == "unloaded"
    assert item["source"] == "spawned"
    res = server.make_request("GET", "/models?reload=1")
    assert res.status_code == 200
    assert _model(MODEL)["source"] == "spawned"

    # and comes back with the args of the spawn
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": MODEL,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200
    item = _model(MODEL)
    assert item["source"] == "spawned"
    args = item["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "256"
    assert _model(other)["status"]["value"] == "unloaded"


def test_service_spawn_reserves_name_during_reload():
    server.start()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_spawn, ["-hf", MODEL, "-c", "256"], name="pending")
        _wait_for_status("pending", {"unloaded"}, timeout=10)
        assert server.make_request("GET", "/models?reload=1").status_code == 200
        conflict = _spawn(["-hf", MODEL, "-c", "512"], name="pending")
        assert conflict.status_code == 400
        assert "already being spawned" in conflict.body["error"]["message"]
        assert pending.result().status_code == 200

    _wait_for_status("pending", {"loaded"})
    args = _model("pending")["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "256"


def test_service_spawn_survives_reload():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = server.make_request("GET", "/models?reload=1")
    assert res.status_code == 200
    item = _model(MODEL)
    assert item["source"] == "spawned"
    assert item["status"]["value"] == "loaded"


def test_service_logs():
    global server
    server.start()
    res = server.make_sock_request("GET", f"/service/logs?model={MODEL}")
    assert res.status_code == 404

    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    # loaded does not mean the logger delivered the line yet
    deadline = time.time() + 10
    while True:
        res = server.make_sock_request("GET", f"/service/logs?model={MODEL}")
        assert res.status_code == 200
        if "model loaded" in res.body or time.time() > deadline:
            break
        time.sleep(0.2)
    assert "model loaded" in res.body

    res = server.make_sock_request("GET", "/service/logs")
    assert res.status_code == 400


def test_service_stop():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = server.make_sock_request("POST", "/service/stop", data={})
    assert res.status_code == 200
    server.process.wait(timeout=30)
    assert server.process.returncode == 0
    assert not os.path.exists(_lock_path())
    assert not os.path.exists(server.service_sock)
