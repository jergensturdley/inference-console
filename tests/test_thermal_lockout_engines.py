
import types, pytest
from fastapi import HTTPException

def test_thermal_lockout_blocks_avalon_maya_strata(monkeypatch):
    import panel
    monkeypatch.setattr(panel, "OPT_AGENT", types.SimpleNamespace(thermal_lockout=True), raising=False)
    for call in (lambda: panel.SMGR.start(next(iter(panel.AVALON_PROFILES))),
                 lambda: panel.MAYA.start("anything"),
                 lambda: panel._strata_launch(types.SimpleNamespace(plan=False))):
        monkeypatch.setattr(panel, "strata_bin", lambda: "/bin/strata")
        with pytest.raises(HTTPException) as e:
            call()
        assert e.value.status_code == 409 and "thermal lockout" in e.value.detail
