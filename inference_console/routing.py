"""Route tables for the route modules.

A module decorates its endpoints with `@router.get(...)` exactly as panel.py used to with
`@app.get(...)`. The table only records each decorator call; panel.py then replays them on the
app with register(app), in the original order. Replaying the same `app.get(path, **kwargs)`
calls (rather than APIRouter + include_router, which this FastAPI wraps in a lazily matched
_IncludedRouter) keeps app.routes flat and every route identical to the single-file app.
"""


class RouteTable:
    def __init__(self):
        self.entries: list = []    # (method, path, kwargs, endpoint) in decoration order

    def _record(self, method: str, path: str, **kwargs):
        def decorator(endpoint):
            self.entries.append((method, path, kwargs, endpoint))
            return endpoint
        return decorator

    def get(self, path: str, **kwargs):
        return self._record("get", path, **kwargs)

    def post(self, path: str, **kwargs):
        return self._record("post", path, **kwargs)

    def delete(self, path: str, **kwargs):
        return self._record("delete", path, **kwargs)

    def register(self, app) -> None:
        """Apply the recorded decorators to `app` (FastAPI), in order."""
        for method, path, kwargs, endpoint in self.entries:
            getattr(app, method)(path, **kwargs)(endpoint)
