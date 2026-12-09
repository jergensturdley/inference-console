"""panel.py is a facade over the inference_console package. These checks pin the contract
that keeps the split invisible to callers: one namespace, patches through panel.X reach the
package, forward references are bound, and the app's route table stays flat."""
import ast
import os
import sys
import tempfile
from pathlib import Path

HOME_TMP = tempfile.mkdtemp(prefix="ic-facade-")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
import panel  # noqa: E402

PKG_DIR = REPO / "inference_console"


def _mod(name):
    """This panel's own module (a later re-import of panel puts new ones in sys.modules)."""
    return next(m for m in panel._PKG_MODULES if m.__name__ == "inference_console." + name)


def _skip(mod, name):
    return (name.startswith("__") or name == "_LATE" or name == "router" or name.endswith("_router")
            or name in panel._LIVE)


def test_every_module_shares_panels_namespace():
    """A name bound in a package module is the very object panel.X holds: same as one file."""
    diverged = []
    for mod in panel._PKG_MODULES:
        for name, value in vars(mod).items():
            if _skip(mod, name):
                continue
            if name not in panel.__dict__:
                diverged.append(f"{mod.__name__}.{name} missing from panel")
            elif panel.__dict__[name] is not value:
                diverged.append(f"{mod.__name__}.{name} differs from panel.{name}")
    assert not diverged, diverged[:20]


def test_forward_references_are_bound():
    for mod in panel._PKG_MODULES:
        for name in getattr(mod, "_LATE", ()):
            assert getattr(mod, name) is not None, f"{mod.__name__}.{name} never bound"
            assert getattr(mod, name) is panel.__dict__[name]


def test_patching_panel_reaches_every_module_and_undoes(monkeypatch):
    lib = _mod("library")
    models = _mod("routes.models")
    real = panel.scan_models
    assert lib.scan_models is real and models.scan_models is real

    def fake(*a, **k):
        return {"models": [], "dirs": []}
    monkeypatch.setattr(panel, "scan_models", fake)
    assert lib.scan_models is fake and models.scan_models is fake
    monkeypatch.undo()
    assert lib.scan_models is real and models.scan_models is real


def test_live_globals_cover_every_global_statement():
    """Names a module rebinds at runtime (`global x`) must be read and written on the owner."""
    found = {}
    for f in PKG_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Global):
                mod = ".".join(f.relative_to(PKG_DIR).with_suffix("").parts)
                for n in node.names:
                    found[n] = mod
    assert found == panel._LIVE


def test_live_global_reads_and_writes_go_to_the_owner():
    hw = _mod("hardware")
    old = hw._prev_cpu
    try:
        panel._prev_cpu = ("sentinel",)
        assert hw._prev_cpu == ("sentinel",) and panel._prev_cpu == ("sentinel",)
        hw._prev_cpu = None
        assert panel._prev_cpu is None
    finally:
        hw._prev_cpu = old


def test_app_routes_stay_flat():
    """Route modules replay their decorators on the app: no lazily included routers for them."""
    from fastapi.routing import APIRoute
    ours = [r for r in panel.app.routes if isinstance(r, APIRoute)
            and r.endpoint.__module__.startswith("inference_console.")]
    assert len(ours) > 100
    assert panel.app.routes.index(ours[0]) < panel.app.routes.index(ours[-1])


def test_package_imports_from_any_cwd(tmp_path):
    import subprocess
    env = dict(os.environ, HOME=str(tmp_path))
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); "
                        "import panel; print(panel.WEB_DIR, len(panel.app.routes))"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert str(REPO / "web") in r.stdout
