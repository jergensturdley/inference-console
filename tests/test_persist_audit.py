"""Regression tests for the persistence/security audit fixes (W2).

Everything runs against a temp HOME with sudo, httpx and the clock stubbed; nothing
touches a real engine or the real account.
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

HOME_TMP = tempfile.mkdtemp(prefix="inference-console-persist-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.modules.pop("panel", None)

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import panel  # noqa: E402

HOME = Path(HOME_TMP)


def _mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


# ------------------------------------------------------------------ 1. _atomic_write
def test_atomic_write_creates_with_mode_and_no_tmp_left(tmp_path):
    p = tmp_path / "a" / "secret.json"
    panel._atomic_write(p, "hello", mode=0o600)
    assert p.read_text() == "hello"
    assert _mode(p) == 0o600
    assert [x.name for x in p.parent.iterdir()] == ["secret.json"]


def test_atomic_write_keeps_existing_mode_and_accepts_bytes(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("old")
    os.chmod(p, 0o640)
    panel._atomic_write(p, b"new")
    assert p.read_bytes() == b"new"
    assert _mode(p) == 0o640


def test_atomic_write_follows_symlink_and_backs_up(tmp_path):
    real = tmp_path / "dotfiles" / "settings.json"
    real.parent.mkdir()
    real.write_text("original")
    link = tmp_path / "settings.json"
    link.symlink_to(real)
    panel._atomic_write(link, "updated", backup=True)
    assert link.is_symlink(), "the user's symlink must survive"
    assert real.read_text() == "updated"
    assert (real.parent / "settings.json.bak").read_text() == "original"


def test_atomic_write_no_backup_for_new_file(tmp_path):
    p = tmp_path / "new.yml"
    panel._atomic_write(p, "x: 1\n", backup=True)
    assert not (tmp_path / "new.yml.bak").exists()


def test_atomic_write_failure_leaves_original(tmp_path, monkeypatch):
    p = tmp_path / "keep.json"
    p.write_text("intact")

    def boom(fd):
        raise OSError("disk full")
    monkeypatch.setattr(panel.os, "fsync", boom)
    with pytest.raises(OSError):
        panel._atomic_write(p, "half")
    assert p.read_text() == "intact"
    assert [x.name for x in tmp_path.iterdir()] == ["keep.json"]


def test_write_json_is_atomic(tmp_path):
    p = tmp_path / "s.json"
    panel._write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------ 2. config.json
def test_save_config_secure_is_0600_and_valid(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    panel._save_config_secure()
    assert _mode(cfg) == 0o600
    assert json.loads(cfg.read_text())["ctx"] == panel.CFG["ctx"]


def test_save_config_secure_concurrent_writers(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    monkeypatch.setattr(panel, "CFG", dict(panel.CFG))
    errors = []

    def worker(i):
        try:
            for j in range(20):
                panel.CFG[f"k{i}"] = j
                panel._save_config_secure()
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    data = json.loads(cfg.read_text())
    assert all(data[f"k{i}"] == 19 for i in range(4))


def test_load_config_survives_corrupt_file(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"ctx": 4096,')        # torn write
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    out = panel.load_config()
    assert out["ctx"] == panel.DEFAULT_CONFIG["ctx"]
    parked = list(tmp_path.glob("config.json.corrupt-*"))
    assert len(parked) == 1 and parked[0].read_text() == '{"ctx": 4096,'
    assert json.loads(cfg.read_text())["ctx"] == panel.DEFAULT_CONFIG["ctx"]
    assert _mode(cfg) == 0o600


def test_load_config_creates_defaults_0600(monkeypatch, tmp_path):
    cfg = tmp_path / "sub" / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    panel.load_config()
    assert _mode(cfg) == 0o600


# ------------------------------------------------------------------ 3. coding-agent writers
def test_json_merge_plain_json_backs_up(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text('{"theme": "dark"}')
    panel._json_merge(p, lambda c: c.setdefault("env", {}).update(X="1"))
    assert json.loads(p.read_text()) == {"theme": "dark", "env": {"X": "1"}}
    assert (tmp_path / "settings.json.bak").read_text() == '{"theme": "dark"}'


ZED = """// Zed settings
{
  // my font
  "buffer_font_size": 15,
  /* models */
  "language_models": {
    "openai": {"api_url": "http://old/v1", "available_models": []}
  },
  "theme": "One Dark", // trailing note
}
"""


def test_json_merge_jsonc_keeps_comments_on_targeted_edit(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text(ZED)
    panel._json_merge(p, lambda c: c["language_models"]["openai"].update(api_url="http://new/v1"))
    out = p.read_text()
    for frag in ("// Zed settings", "// my font", "/* models */", "// trailing note"):
        assert frag in out, frag
    cfg = panel._jsonc_load(out)
    assert cfg["language_models"]["openai"]["api_url"] == "http://new/v1"
    assert cfg["buffer_font_size"] == 15 and cfg["theme"] == "One Dark"
    assert (tmp_path / "settings.json.bak").read_text() == ZED


def test_json_merge_jsonc_adds_new_key(tmp_path):
    p = tmp_path / "opencode.json"
    p.write_text('{\n  // keep me\n  "model": "x"\n}\n')
    panel._json_merge(p, lambda c: c.setdefault("provider", {}).update(ic={"a": 1}))
    out = p.read_text()
    assert "// keep me" in out
    assert panel._jsonc_load(out) == {"model": "x", "provider": {"ic": {"a": 1}}}


def test_json_merge_jsonc_adds_key_to_empty_object(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("// header\n{}\n")
    panel._json_merge(p, lambda c: c.update(a=1))
    assert "// header" in p.read_text()
    assert panel._jsonc_load(p.read_text()) == {"a": 1}


def test_json_merge_jsonc_refuses_when_comment_inside_changed_key(tmp_path):
    p = tmp_path / "settings.json"
    txt = '{\n  "env": {\n    // do not lose me\n    "A": "1"\n  }\n}\n'
    p.write_text(txt)
    with pytest.raises(HTTPException) as ei:
        panel._json_merge(p, lambda c: c["env"].update(B="2"))
    assert ei.value.status_code == 409 and "comments" in ei.value.detail
    assert p.read_text() == txt, "a refused edit must not touch the file"


def test_agents_sync_reports_jsonc_refusal(monkeypatch):
    p = HOME / ".config/zed/settings.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    txt = '{\n  "language_models": {\n    // mine\n    "openai": {}\n  }\n}\n'
    p.write_text(txt)
    monkeypatch.setattr(panel, "_current_llm", lambda prefer=None: ("m", 8830, 8192, "", "panel"))
    monkeypatch.setattr(panel, "_save_agents_state", lambda st: None)
    r = panel.api_agents_sync(panel.AgentSyncBody(agents=["zed"]))
    assert r["results"]["zed"]["ok"] is False
    assert "comments" in r["results"]["zed"]["detail"]
    assert p.read_text() == txt


def test_yaml_merge_preserves_comments(tmp_path):
    p = tmp_path / ".aider.conf.yml"
    txt = "# aider config\nmodel: gpt-4o  # old model\n\n# keys\nopenai-api-key: sk-x\ndark-mode: true\n"
    p.write_text(txt)

    def apply(c):
        c["openai-api-base"] = "http://127.0.0.1:8830/v1"
        c["openai-api-key"] = "panel"
        c["model"] = "openai/m"
    res = panel._yaml_merge(p, apply)
    out = p.read_text()
    assert "warning" not in res
    for frag in ("# aider config", "# old model", "# keys"):
        assert frag in out, frag
    import yaml
    assert yaml.safe_load(out) == {"model": "openai/m", "openai-api-key": "panel", "dark-mode": True,
                                   "openai-api-base": "http://127.0.0.1:8830/v1"}
    assert (tmp_path / ".aider.conf.yml.bak").read_text() == txt


def test_yaml_merge_replaces_block_list_keeping_following_comment(tmp_path):
    p = tmp_path / "config.yaml"
    txt = "name: mine\nmodels:\n  - name: a\n    provider: x\n\n# context providers below\ncontext:\n  - provider: code\n"
    p.write_text(txt)

    def apply(c):
        c["models"] = c["models"] + [{"name": "ic", "provider": "openai"}]
    panel._yaml_merge(p, apply)
    out = p.read_text()
    assert "# context providers below" in out
    import yaml
    d = yaml.safe_load(out)
    assert [m["name"] for m in d["models"]] == ["a", "ic"]
    assert d["context"] == [{"provider": "code"}]


def test_yaml_merge_flow_root_falls_back_with_warning(tmp_path):
    p = tmp_path / "f.yml"
    p.write_text("# c\n{a: 1}\n")
    res = panel._yaml_merge(p, lambda c: c.update(b=2))
    assert "warning" in res and ".bak" in res
    import yaml
    assert yaml.safe_load(p.read_text()) == {"a": 1, "b": 2}
    assert (tmp_path / "f.yml.bak").exists()


def test_yaml_upsert_and_toml_writers_back_up(monkeypatch):
    h = HOME / ".hermes/config.yaml"
    h.parent.mkdir(parents=True, exist_ok=True)
    h.write_text("# hermes\nproviders: {}\n")
    panel._w_hermes("m", "http://127.0.0.1:8830", 8192, "")
    assert (h.parent / "config.yaml.bak").read_text() == "# hermes\nproviders: {}\n"
    c = HOME / ".codex/config.toml"
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_text('model = "o3"\n')
    panel._w_codex("m", "http://127.0.0.1:8830", 8192)
    assert (c.parent / "config.toml.bak").read_text() == 'model = "o3"\n'
    assert "[profiles.inference-console]" in c.read_text()


def test_pi_writer_uses_merge_with_default_schema():
    p = HOME / ".pi/agent/models.json"
    if p.exists():
        p.unlink()
    panel._w_pi("m", "http://127.0.0.1:8830", 8192, "")
    d = json.loads(p.read_text())
    assert d["$schema"].startswith("https://pi.dev/")
    assert "inference-console" in d["providers"]


# ------------------------------------------------------------------ 4. chats + state files
def test_chat_writes_are_atomic(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "CHATS_DIR", tmp_path / "chats")
    calls = []
    real = panel._atomic_write
    monkeypatch.setattr(panel, "_atomic_write", lambda p, d, **kw: calls.append(Path(p).name) or real(p, d, **kw))
    r = panel.api_chat_append(panel.AppendBody(role="user", content="hi"))
    cid = r["id"]
    panel.api_chat_rename(cid, panel.RenameChatBody(title="t"))
    panel.api_chat_truncate(cid, panel.TruncateChatBody(keep=0))
    assert calls == [f"{cid}.json"] * 3
    assert json.loads((tmp_path / "chats" / f"{cid}.json").read_text())["title"] == "t"
    assert not list((tmp_path / "chats").glob("*.tmp"))


def _server_sources() -> str:
    """panel.py plus the inference_console package it loads: the whole server's source."""
    root = Path(panel.__file__).resolve().parent
    files = [root / "panel.py", *sorted((root / "inference_console").rglob("*.py"))]
    return "\n".join(f.read_text() for f in files)


def test_no_bare_write_text_left_for_state_or_chats():
    src = _server_sources()
    for needle in ("STATE_PATH.write_text(", "f.write_text(json.dumps(c))", ".json\").write_text("):
        assert needle not in src, needle


# ------------------------------------------------------------------ 5/6. sessions + login limiter
class _Req:
    def __init__(self, ip="10.0.0.5", cookies=None):
        self.client = type("C", (), {"host": ip})()
        self.cookies = cookies or {}


@pytest.fixture
def login_env(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(panel, "_fails", {})
    monkeypatch.setattr(panel, "_global_fails", panel.deque())
    monkeypatch.setattr(panel, "_sessions", {})
    return tmp_path


def test_save_sessions_prunes_expired_in_memory_and_is_0600(login_env):
    panel._sessions.update(live=time.time() + 60, dead=time.time() - 1)
    panel._save_sessions()
    assert "dead" not in panel._sessions
    assert json.loads((login_env / "sessions.json").read_text()).keys() == {"live"}
    assert _mode(login_env / "sessions.json") == 0o600


def test_save_sessions_never_raises(login_env, monkeypatch):
    def boom(*a, **k):
        raise ValueError("weird")
    monkeypatch.setattr(panel, "_atomic_write", boom)
    panel._sessions["x"] = time.time() + 60
    panel._save_sessions()  # must swallow non-OSError too


def test_save_sessions_concurrent_with_logins(login_env):
    stop = threading.Event()
    errs = []

    def writer():
        i = 0
        while not stop.is_set():
            with panel._sess_lock:
                panel._sessions[f"t{i % 200}"] = time.time() + (60 if i % 3 else -1)
            i += 1
            time.sleep(0)

    def saver():
        try:
            for _ in range(50):
                panel._save_sessions()
        except Exception as e:  # pragma: no cover
            errs.append(e)
    tw = threading.Thread(target=writer)
    tw.start()
    saver()
    stop.set()
    tw.join()
    assert not errs


def test_login_reserves_attempts_before_sudo(login_env, monkeypatch):
    """Concurrent wrong passwords from one IP must not all reach sudo."""
    calls = []
    gate = threading.Event()

    def slow_sudo(pw):
        calls.append(pw)
        gate.wait(0.05)
        return False
    monkeypatch.setattr(panel, "_sudo_ok", slow_sudo)
    codes = []

    def attempt():
        try:
            panel.api_login(panel.LoginBody(password="bad"), _Req())
        except HTTPException as e:
            codes.append(e.status_code)
    ts = [threading.Thread(target=attempt) for _ in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == panel.LOGIN_MAX_PER_IP
    assert codes.count(401) == panel.LOGIN_MAX_PER_IP
    assert codes.count(429) == 20 - panel.LOGIN_MAX_PER_IP


def test_login_global_cap_across_ips(login_env, monkeypatch):
    monkeypatch.setattr(panel, "_sudo_ok", lambda pw: False)
    codes = []
    for i in range(12):
        try:
            panel.api_login(panel.LoginBody(password="bad"), _Req(ip=f"10.0.0.{i}"))
        except HTTPException as e:
            codes.append(e.status_code)
    assert codes.count(401) == panel.LOGIN_MAX_GLOBAL < 10   # below PAM faillock deny=10
    assert codes.count(429) == 12 - panel.LOGIN_MAX_GLOBAL


def test_login_one_sudo_in_flight(login_env, monkeypatch):
    active, peak = [0], [0]
    lock = threading.Lock()

    def sudo(pw):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        return False
    monkeypatch.setattr(panel, "_sudo_ok", sudo)
    ts = [threading.Thread(target=lambda i=i: pytest.raises(HTTPException, panel.api_login,
                                                              panel.LoginBody(password="x"), _Req(ip=f"1.1.1.{i}")))
          for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak[0] == 1


def test_login_success_releases_reservation(login_env, monkeypatch):
    monkeypatch.setattr(panel, "_sudo_ok", lambda pw: pw == "good")
    for _ in range(3):
        with pytest.raises(HTTPException):
            panel.api_login(panel.LoginBody(password="bad"), _Req())
    r = panel.api_login(panel.LoginBody(password="good"), _Req())
    assert r.status_code == 200
    assert len(panel._fails["10.0.0.5"]) == 0
    assert len(panel._global_fails) == 3     # earlier real failures still count globally
    assert len(panel._sessions) == 1


# ------------------------------------------------------------------ 7. CSRF guard
@pytest.fixture
def authed(monkeypatch):
    from fastapi.testclient import TestClient
    tok = "csrf-test-token"
    panel._sessions[tok] = time.time() + 3600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: tok})
    yield c
    panel._sessions.pop(tok, None)


def test_conftest_gives_testclient_the_ic_header(authed):
    assert authed.headers.get("x-ic") == "1"


def test_csrf_blocks_post_without_header_or_origin(authed):
    authed.headers.pop("x-ic")
    r = authed.post("/api/logout")
    assert r.status_code == 403


def test_csrf_blocks_foreign_origin_even_same_host_other_port(authed):
    authed.headers.pop("x-ic")
    for origin in ("http://testserver:8830", "http://evil.example", "null"):
        r = authed.post("/api/chats/append", json={"role": "user", "content": "x"},
                        headers={"Origin": origin})
        assert r.status_code == 403, origin


def test_csrf_allows_same_origin_and_x_ic(authed, monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "CHATS_DIR", tmp_path / "chats")
    authed.headers.pop("x-ic")
    for origin in ("http://testserver", "https://testserver"):
        r = authed.post("/api/chats/append", json={"role": "user", "content": "x"},
                        headers={"Origin": origin})
        assert r.status_code == 200, (origin, r.text)
    r = authed.post("/api/chats/append", json={"role": "user", "content": "y"}, headers={"X-IC": "1"})
    assert r.status_code == 200


def test_csrf_get_is_untouched(authed):
    authed.headers.pop("x-ic")
    assert authed.get("/api/chats").status_code == 200


def test_csrf_login_post_from_login_page_works(monkeypatch, login_env):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(panel, "_sudo_ok", lambda pw: pw == "good")
    c = TestClient(panel.app)
    c.headers.pop("x-ic")
    r = c.post("/api/login", json={"password": "good"}, headers={"Origin": "http://testserver"})
    assert r.status_code == 200
    r = c.post("/api/login", json={"password": "good"}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


# ------------------------------------------------------------------ 8. download resume
class _Resp:
    def __init__(self, status, headers, body=b""):
        self.status_code, self.headers, self.body = status, headers, body
        self.history = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=None, response=None)

    def iter_bytes(self, n):
        for i in range(0, len(self.body), 7):
            yield self.body[i:i + 7]


class _Server:
    """Plays an HF-like file server: honours Range and If-Range against its ETag."""

    def __init__(self, data, etag='"v1"', start_override=None, ignore_range=False):
        self.data, self.etag, self.start_override, self.ignore_range = data, etag, start_override, ignore_range
        self.requests = []

    def __call__(self, method, url, headers=None, **kw):
        h = dict(headers or {})
        self.requests.append(h)
        rng = h.get("Range")
        if rng and not self.ignore_range and (h.get("If-Range") in (None, self.etag)):
            start = int(rng.split("=")[1].rstrip("-"))
            if start >= len(self.data):
                return _Resp(416, {"content-range": f"bytes */{len(self.data)}"})
            s = self.start_override if self.start_override is not None else start
            body = self.data[s:]
            return _Resp(206, {"etag": self.etag, "content-length": str(len(body)),
                               "content-range": f"bytes {s}-{len(self.data) - 1}/{len(self.data)}"}, body)
        return _Resp(200, {"etag": self.etag, "content-length": str(len(self.data))}, self.data)


@pytest.fixture
def dl(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_avalon_target_invalidate", lambda: None)
    monkeypatch.setattr(panel.MGR, "log", lambda *a, **k: None)

    def make(server, total=0, part=None, meta=None):
        dest = tmp_path / "m.gguf"
        tmp = tmp_path / "m.gguf.part"
        if part is not None:
            tmp.write_bytes(part)
        if meta is not None:
            (tmp_path / "m.gguf.part.meta").write_text(json.dumps(meta))
        monkeypatch.setattr(httpx, "stream", server)
        did = f"r:{tmp_path.name}"
        job = {"id": did, "url": "https://hf/x", "dest": str(dest), "done": 0, "total": total,
               "status": "queued", "cancel": False, "delete_part": False, "error": ""}
        panel.DOWNLOADS[did] = job
        panel._download_worker(did)
        panel.DOWNLOADS.pop(did, None)
        return job, dest, tmp
    return make


DATA = bytes(range(256)) * 40


def test_fresh_download_writes_meta_then_cleans_up(dl):
    srv = _Server(DATA)
    job, dest, tmp = dl(srv)
    assert job["status"] == "done", job
    assert dest.read_bytes() == DATA
    assert not tmp.exists() and not Path(str(tmp) + ".meta").exists()


def test_resume_sends_if_range_and_appends(dl):
    srv = _Server(DATA)
    job, dest, _ = dl(srv, total=len(DATA), part=DATA[:1000], meta={"etag": '"v1"', "total": len(DATA)})
    assert job["status"] == "done", job
    assert srv.requests[0]["Range"] == "bytes=1000-"
    assert srv.requests[0]["If-Range"] == '"v1"'
    assert dest.read_bytes() == DATA


def test_resume_after_upstream_change_restarts_from_zero(dl):
    new = b"N" * len(DATA)
    srv = _Server(new, etag='"v2"')     # If-Range mismatch -> server sends 200 full body
    job, dest, _ = dl(srv, part=DATA[:1000], meta={"etag": '"v1"', "total": len(DATA)})
    assert job["status"] == "done", job
    assert dest.read_bytes() == new, "old bytes must not be stitched to the new file"


def test_wrong_content_range_start_restarts(dl):
    srv = _Server(DATA, start_override=0)   # server ignores our offset but says 206
    job, dest, _ = dl(srv, part=DATA[:1000], meta={"etag": '"v1"', "total": len(DATA)})
    assert job["status"] == "done", job
    assert dest.read_bytes() == DATA
    assert "Range" not in srv.requests[-1], "second pass must start from byte 0"


def test_416_with_complete_part_publishes(dl):
    srv = _Server(DATA)
    job, dest, _ = dl(srv, part=DATA, meta={"etag": '"v1"', "total": len(DATA)})
    assert job["status"] == "done"
    assert dest.read_bytes() == DATA


def test_416_with_oversized_part_does_not_blindly_rename(dl):
    srv = _Server(DATA)
    job, dest, _ = dl(srv, part=DATA + b"junk", meta={"etag": '"v1"', "total": len(DATA) + 4})
    # 416 says the object is len(DATA) bytes: part is wrong, so it is refetched from 0
    assert job["status"] == "done", job
    assert dest.read_bytes() == DATA


def test_final_size_mismatch_is_not_published(dl):
    class Short(_Server):
        def __call__(self, method, url, headers=None, **kw):
            r = super().__call__(method, url, headers=headers, **kw)
            r.body = r.body[:-10]          # connection closed early without an error
            return r
    job, dest, tmp = dl(Short(DATA))
    assert job["status"] == "error" and "size mismatch" in job["error"]
    assert not dest.exists()
    assert tmp.exists(), "a short .part is kept so it can resume"


def test_cancel_delete_part_also_drops_meta(tmp_path):
    dest = tmp_path / "c.gguf"
    part = tmp_path / "c.gguf.part"
    meta = tmp_path / "c.gguf.part.meta"
    part.write_bytes(b"x")
    meta.write_text("{}")
    did = "r:cancel-meta"
    panel.DOWNLOADS[did] = {"id": did, "dest": str(dest), "cancel": False, "delete_part": False}
    panel.api_cancel(panel.CancelBody(id=did, delete_part=True))
    assert not part.exists() and not meta.exists()


def test_content_range_parser():
    assert panel._content_range("bytes 5-9/10") == (5, 10)
    assert panel._content_range("bytes */10") == (None, 10)
    assert panel._content_range("bytes 0-9/*") == (0, None)
    assert panel._content_range("") == (None, None)


# ------------------------------------------------------------------ 9. agent_memory
def test_agent_memory_parks_corrupt_file(tmp_path, capsys):
    import agent_memory
    p = tmp_path / "memory.json"
    p.write_text('{"half": ')
    assert agent_memory._read_json(p, {"d": 1}) == {"d": 1}
    assert not p.exists()
    parked = list(tmp_path.glob("memory.json.corrupt-*"))
    assert len(parked) == 1 and parked[0].read_text() == '{"half": '
    assert "not valid JSON" in capsys.readouterr().err


def test_agent_memory_missing_file_is_quiet(tmp_path, capsys):
    import agent_memory
    assert agent_memory._read_json(tmp_path / "nope.json", []) == []
    assert capsys.readouterr().err == ""
    assert not list(tmp_path.iterdir())


def test_agent_memory_write_fsyncs(tmp_path, monkeypatch):
    import agent_memory
    synced = []
    real = os.fsync
    monkeypatch.setattr(agent_memory.os, "fsync", lambda fd: synced.append(fd) or real(fd))
    agent_memory._write_json(tmp_path / "x" / "m.json", {"a": 1})
    assert synced
    assert json.loads((tmp_path / "x" / "m.json").read_text()) == {"a": 1}
