"""Shared test setup.

The panel's auth gate refuses state-changing /api/* requests that carry neither the
UI's `X-IC: 1` header nor a same-origin Origin (CSRF guard). Starlette's TestClient
sends neither, so every TestClient built in these tests gets `X-IC: 1` by default.
Tests that exercise the guard itself drop it with `client.headers.pop("x-ic")`.
"""
from starlette.testclient import TestClient

_orig_init = TestClient.__init__


def _init_with_ic_header(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.headers.setdefault("X-IC", "1")


if not getattr(TestClient.__init__, "_ic_default", False):
    _init_with_ic_header._ic_default = True
    TestClient.__init__ = _init_with_ic_header
