"""Sessions, login rate limiting, sudo/PAM password check, CSRF guard and the auth gate
middleware (registered on the app by panel.py).

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, secrets, subprocess, sys, threading, time
from collections import deque

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from .routing import RouteTable
from .config import _atomic_write, _read_json, APP_DIR

router = RouteTable()

# ---------------------------------------------------------------- auth (sudo password)
# Password is validated live against sudo (same credential as terminal sudo).
# Every failed check counts toward PAM faillock (deny=10, unlock=120s), so the
# web limiter below must trip first: 5 failures / 5 min per IP.
SESSION_COOKIE = "ic_sid"
SESSION_TTL = 7 * 24 * 3600
_sessions: dict = {}   # token -> expiry (unix time)
_fails: dict = {}      # ip -> deque(attempt unix times; reserved before sudo runs)
_sess_lock = threading.Lock()
# Login limiter. Attempts are reserved under _login_lock *before* sudo runs, so a burst of
# concurrent requests cannot all pass the check. On top of the per-IP cap, a global cap
# keeps every client together below PAM faillock's deny=10, and only one sudo check runs
# at a time.
_login_lock = threading.Lock()
_sudo_sem = threading.BoundedSemaphore(1)
_global_fails: deque = deque()
LOGIN_WINDOW = 900   # matches pam_faillock's default fail_interval
LOGIN_MAX_PER_IP = 5
LOGIN_MAX_GLOBAL = 8

SESSIONS_PATH = APP_DIR / "sessions.json"

def _load_sessions():
    """Sessions are memory-only, so an in-place restart would sign the operator out.
    Mirror them to a 0600 file and reload on boot; expired tokens are dropped."""
    now = time.time()
    raw = _read_json(SESSIONS_PATH, {})
    if not isinstance(raw, dict):
        return {}
    out = {}
    for tok, exp in raw.items():
        try:
            if float(exp) > now:
                out[str(tok)] = float(exp)
        except (TypeError, ValueError):
            continue
    return out

def _save_sessions():
    try:
        with _sess_lock:
            now = time.time()
            for k in [k for k, v in _sessions.items() if v <= now]:
                _sessions.pop(k, None)
            snap = dict(_sessions)
            _atomic_write(SESSIONS_PATH, json.dumps(snap), mode=0o600)
    except Exception as e:
        # a session mirror that cannot be written must not break sign-in
        print(f"sessions: could not persist ({e!r})", flush=True)

_sessions.update(_load_sessions())

def _sudo_ok(pw: str) -> bool:
    if not pw:
        # Under NOPASSWD sudo, `sudo -S -k -v` never reads stdin and exits 0 for any input,
        # so an empty password must never open the panel.
        return False
    if sys.platform == "darwin":
        # macOS sudo tries Touch ID first (pam_tid) and blocks until timeout instead of
        # reading stdin, so check the account password through PAM's chkpasswd service.
        try:
            import pam_check
            ok = pam_check.pam_authenticate(pw)
            if not ok:
                print("password auth failed (pam chkpasswd)", flush=True)
            return ok
        except Exception as e:
            print(f"pam auth error: {e!r}", flush=True)
            return False
    try:
        r = subprocess.run(["sudo", "-S", "-k", "-v"], input=pw + "\n",
                           capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            detail = (r.stderr or "").strip().splitlines()
            print(f"sudo auth failed rc={r.returncode}: {detail[-1][:200] if detail else '(no output)'}",
                  flush=True)
        return r.returncode == 0
    except Exception as e:
        print(f"sudo auth error: {e!r}", flush=True)
        return False

class LoginBody(BaseModel):
    password: str

def _safe_next(n) -> str:
    """Only same-origin relative paths survive a ?next= round trip: no scheme, no host,
    no protocol-relative `//` or `/\\` tricks, no control characters."""
    n = str(n or "")
    if (not n.startswith("/") or n.startswith("//") or n.startswith("/\\")
            or any(ord(c) < 32 for c in n) or n.startswith("/login")):
        return "/"
    return n

# The sign-in page's own CSS/JS must load while signed out; every other asset stays behind
# the session like the page that uses it.
PUBLIC_ASSETS = frozenset({"/static/login.css", "/static/login.js"})

@router.post("/api/login")
def api_login(b: LoginBody, request: Request):
    ip = request.client.host if request.client else "?"
    now = time.time()
    with _login_lock:
        q = _fails.setdefault(ip, deque())
        for dq in (q, _global_fails):
            while dq and now - dq[0] > LOGIN_WINDOW:
                dq.popleft()
        if len(q) >= LOGIN_MAX_PER_IP or len(_global_fails) >= LOGIN_MAX_GLOBAL:
            raise HTTPException(429, "too many attempts; wait 5 minutes")
        q.append(now)              # reserve the slot before sudo can count a failure
        _global_fails.append(now)

    def release():
        with _login_lock:
            for dq in (q, _global_fails):
                try:
                    dq.remove(now)
                except ValueError:
                    pass

    if not _sudo_sem.acquire(timeout=30):
        release()
        raise HTTPException(429, "another sign-in is being checked; try again")
    try:
        ok = _sudo_ok(b.password)
    finally:
        _sudo_sem.release()
    if not ok:
        raise HTTPException(401, "wrong password")  # reservation stays as the failure
    release()
    with _login_lock:
        q.clear()
    tok = secrets.token_urlsafe(32)
    with _sess_lock:
        _sessions[tok] = now + SESSION_TTL
    _save_sessions()
    resp = JSONResponse({"ok": True})
    resp.set_cookie(SESSION_COOKIE, tok, max_age=SESSION_TTL, httponly=True,
                    samesite="lax", path="/")
    return resp

@router.post("/api/logout")
def api_logout(request: Request):
    with _sess_lock:
        _sessions.pop(request.cookies.get(SESSION_COOKIE, ""), None)
    _save_sessions()
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp

_CSRF_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")

def _csrf_ok(request: Request) -> bool:
    """State-changing /api/* calls must come from the console itself: either the UI's
    `X-IC: 1` header (a cross-site form or no-cors fetch cannot set it) or an Origin equal
    to the host the request was sent to. Host:port is compared rather than the scheme so a
    TLS-terminating reverse proxy in front of the panel keeps working; a different port on
    the same host (e.g. llama-server's web UI) is a different origin and is refused."""
    if request.method in _CSRF_SAFE_METHODS or not request.url.path.startswith("/api/"):
        return True
    if request.headers.get("x-ic") == "1":
        return True
    origin = (request.headers.get("origin") or "").strip()
    host = (request.headers.get("host") or "").strip().lower()
    if not origin or origin == "null" or not host:
        return False
    from urllib.parse import urlsplit
    try:
        o = urlsplit(origin)
    except ValueError:
        return False
    if o.scheme not in ("http", "https") or not o.netloc:
        return False
    netloc = o.netloc.lower()
    default = {"http": ":80", "https": ":443"}[o.scheme]
    return netloc == host or netloc + default == host or netloc == host + default

async def _auth_gate(request: Request, call_next):
    if not _csrf_ok(request):
        return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
    tok = request.cookies.get(SESSION_COOKIE)
    ok = tok is not None and _sessions.get(tok, 0) > time.time()
    if ok or request.url.path in ("/login", "/api/login") or request.url.path in PUBLIC_ASSETS:
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "unauthorized"}, status_code=401)
    nxt = _safe_next(request.url.path + (("?" + request.url.query) if request.url.query else ""))
    if nxt == "/":
        return RedirectResponse("/login", status_code=302)
    from urllib.parse import quote
    return RedirectResponse("/login?next=" + quote(nxt, safe=""), status_code=302)
