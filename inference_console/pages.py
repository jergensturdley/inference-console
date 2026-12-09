"""HTML pages and /static assets: the login page, the index page and asset hashing.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import hashlib, re, time
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from .routing import RouteTable
from .auth import _safe_next, _sessions, SESSION_COOKIE

router = RouteTable()
index_router = RouteTable()

# The UI lives in web/ next to this file: page shells in web/*.html, CSS and JS in
# web/static/. A shell names its assets as {{asset:NAME}} placeholders. HTML and LOGIN_HTML
# keep the old single-document form (assets inlined) for tests and tooling; INDEX_PAGE and
# LOGIN_PAGE are what the browser gets, with /static/NAME?v=<content hash> links.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
STATIC_DIR = WEB_DIR / "static"
STATIC_ASSETS: dict = {}   # name -> (bytes, version), read once at import
_ASSET_TAG = re.compile(r'<link rel="stylesheet" href="\{\{asset:([\w.-]+\.css)\}\}">'
                        r'|<script src="\{\{asset:([\w.-]+\.js)\}\}"></script>')

def _static_asset(name: str):
    if name not in STATIC_ASSETS:
        data = (STATIC_DIR / name).read_bytes()
        STATIC_ASSETS[name] = (data, hashlib.sha256(data).hexdigest()[:12])
    return STATIC_ASSETS[name]

def _web_page(name: str):
    """(inlined document, served document) for the page shell web/<name>."""
    shell = (WEB_DIR / name).read_text(encoding="utf-8")
    def inline(m):
        text = _static_asset(m.group(1) or m.group(2))[0].decode("utf-8")
        return f"<style>\n{text}</style>" if m.group(1) else f"<script>\n{text}</script>"
    def link(m):
        a = m.group(1) or m.group(2)
        url = f"/static/{a}?v={_static_asset(a)[1]}"
        return f'<link rel="stylesheet" href="{url}">' if m.group(1) else f'<script src="{url}"></script>'
    return _ASSET_TAG.sub(inline, shell), _ASSET_TAG.sub(link, shell)

LOGIN_HTML, LOGIN_PAGE = _web_page("login.html")

@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    tok = request.cookies.get(SESSION_COOKIE)
    if tok and _sessions.get(tok, 0) > time.time():
        return RedirectResponse(_safe_next(request.query_params.get("next")), status_code=302)
    return HTMLResponse(content=LOGIN_PAGE, headers={"Cache-Control": "no-store"})
_ASSET_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}

@router.get("/static/{name}")
def static_asset(name: str, request: Request):
    if name not in STATIC_ASSETS:   # only files a page shell links; no directory lookups
        raise HTTPException(404, "not found")
    data, ver = STATIC_ASSETS[name]
    etag = f'"{ver}"'
    # A ?v= that matches the content hash never changes, so it can be cached for good;
    # anything else revalidates against the ETag.
    cache = ("private, max-age=31536000, immutable" if request.query_params.get("v") == ver
             else "no-cache")
    headers = {"Cache-Control": cache, "ETag": etag, "X-Content-Type-Options": "nosniff"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type=_ASSET_TYPES[Path(name).suffix], headers=headers)

@index_router.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=INDEX_PAGE, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

HTML, INDEX_PAGE = _web_page("index.html")
