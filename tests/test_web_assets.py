#!/usr/bin/env python3
"""The UI ships as files under web/: page shells plus CSS/JS in web/static/.

Checks that every JS file parses (node --check), that the served pages link the same
assets panel.HTML / panel.LOGIN_HTML inline, that /static honours the auth gate, and that
content-hash URLs get long-lived cache headers.

    python3 -m pytest tests/test_web_assets.py
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-web-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP      # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

STATIC = REPO / "web" / "static"
JS_FILES = sorted(STATIC.glob("*.js"))
NODE = shutil.which("node") or ""
TOKEN = "web-assets-tok"


def _ver(name):
    return hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:12]


@pytest.fixture()
def authed():
    panel._sessions[TOKEN] = time.time() + 600
    try:
        yield TestClient(panel.app, follow_redirects=False, cookies={panel.SESSION_COOKIE: TOKEN})
    finally:
        panel._sessions.pop(TOKEN, None)


def test_web_dir_resolves_from_module_not_cwd():
    assert panel.WEB_DIR == Path(panel.__file__).resolve().parent / "web"
    assert {p.name for p in JS_FILES} == {"app.js", "login.js"}


@pytest.mark.skipif(not NODE, reason="node not on PATH")
@pytest.mark.parametrize("js", JS_FILES, ids=lambda p: p.name)
def test_js_parses(js):
    r = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("inlined,served,assets", [
    ("HTML", "INDEX_PAGE", ("app.css", "app.js")),
    ("LOGIN_HTML", "LOGIN_PAGE", ("login.css", "login.js")),
])
def test_served_page_is_inlined_page_with_linked_assets(inlined, served, assets):
    page = getattr(panel, served)
    assert "{{asset:" not in page
    css, js = assets
    link = f'<link rel="stylesheet" href="/static/{css}?v={_ver(css)}">'
    script = f'<script src="/static/{js}?v={_ver(js)}"></script>'
    assert page.count(link) == 1 and page.count(script) == 1
    css_text = (STATIC / css).read_text(encoding="utf-8")
    js_text = (STATIC / js).read_text(encoding="utf-8")
    rebuilt = page.replace(link, f"<style>\n{css_text}</style>").replace(script, f"<script>\n{js_text}</script>")
    assert rebuilt == getattr(panel, inlined)


def test_index_serves_linked_shell(authed):
    r = authed.get("/")
    assert r.status_code == 200 and r.text == panel.INDEX_PAGE
    assert r.headers["cache-control"] == "no-cache, no-store, must-revalidate"
    assert f'/static/app.js?v={_ver("app.js")}' in r.text


def test_logged_out_gate():
    c = TestClient(panel.app, follow_redirects=False)
    assert c.get("/").headers["location"] == "/login"
    r = c.get("/login")
    assert r.status_code == 200 and r.text == panel.LOGIN_PAGE
    assert r.headers["cache-control"] == "no-store"
    for name in ("login.css", "login.js"):
        r = c.get(f"/static/{name}?v={_ver(name)}")
        assert r.status_code == 200 and r.content == (STATIC / name).read_bytes()
    for name in ("app.css", "app.js"):
        r = c.get(f"/static/{name}?v={_ver(name)}")
        assert r.status_code == 302 and r.headers["location"].startswith("/login?next=%2Fstatic%2F")
    # a public asset path is matched exactly; it opens nothing else
    assert c.get("/static/login.js/").status_code == 302
    assert c.get("/api/status").status_code == 401
    assert c.get("/static/login.css/../../api/status").status_code in (302, 401, 404)


def test_unknown_or_traversal_asset_is_404(authed):
    for path in ("/static/nope.js", "/static/..%2Fpanel.py", "/static/index.html", "/static/"):
        assert authed.get(path).status_code in (404, 405), path


def test_asset_cache_headers(authed):
    for name, ctype in (("app.js", "text/javascript"), ("app.css", "text/css")):
        r = authed.get(f"/static/{name}?v={_ver(name)}")
        assert r.status_code == 200 and r.headers["content-type"].startswith(ctype)
        assert r.headers["cache-control"] == "private, max-age=31536000, immutable"
        assert r.headers["etag"] == f'"{_ver(name)}"'
        assert r.headers["x-content-type-options"] == "nosniff"
        stale = authed.get(f"/static/{name}?v=old")
        assert stale.status_code == 200 and stale.headers["cache-control"] == "no-cache"
        again = authed.get(f"/static/{name}", headers={"If-None-Match": r.headers["etag"]})
        assert again.status_code == 304 and not again.content


def test_public_assets_hold_no_secrets():
    text = "".join((STATIC / n).read_text(encoding="utf-8") for n in ("login.css", "login.js"))
    assert not re.search(r"(?i)(api_key|token|password)\s*[:=]\s*['\"][^'\"]+['\"]", text)
