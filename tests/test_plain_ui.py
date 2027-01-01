#!/usr/bin/env python3
"""The simplified UI: Home, per-setting help, grouped actions, and nothing lost on the way."""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HTML = (REPO / "web" / "index.html").read_text()
JS = (REPO / "web" / "static" / "app.js").read_text()


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def test_home_is_the_first_page_and_shifts_no_shortcut():
    assert 'id="t-home"' in HTML and 'data-t="home"' in HTML
    assert "localStorage.getItem('ic.tab')||'home'" in JS
    assert "'home'" not in re.search(r"const TABS=\[(.*?)\];", JS).group(1)


def test_every_setting_says_what_it_does():
    helps = set(re.findall(r"^  '([^']+)':'", _between(JS, "const HELP={", "function addHelp"), re.M))
    pages = "".join(_between(HTML, f'<section id="t-{t}"', "</section>")
                    for t in ("server", "strata", "avalon", "keyhole", "maya", "agent", "settings", "requests", "remote"))
    pages += _between(HTML, '<dialog id="launchdlg"', "</dialog>")
    # switches and status rows whose own text is already the explanation
    plain = {"ag-route-sync", "ag-prov-fallback", "ld-rpc", "setup-llama-detail", "setup-strata-detail", "setup-avalon-detail",
             "setup-keyhole-detail", "setup-maya-detail"}
    missing = []
    for m in re.finditer(r'<div class="field[^"]*"', pages):
        c = re.search(r'<(?:input|select|textarea|div)[^>]*\bid="([^"]+)"', pages[m.end():m.end() + 900])
        if c and c.group(1) not in helps | plain:
            missing.append(c.group(1))
    assert not missing
    assert all(f'id="{h}"' in HTML for h in helps)


def test_no_setting_text_describes_one_particular_machine():
    for word in ("780M", "7900 XT", "on this box", "61 GB machine", "eGPU"):
        assert word not in HTML and word not in JS, word


def test_grouped_actions_are_all_still_there():
    for eng in ("llama", "strata", "avalon", "maya"):
        assert f'data-agent-quick="{eng}:tune"' in HTML and f'data-agent-quick="{eng}:diagnose"' in HTML
    for act in ("max_fans", "throttle_power", "restore_hw", "downshift", "killswitch"):
        assert f'data-tg-act="{act}"' in HTML
    for i in ("srvtune", "stratadoctor", "strataupdate", "avalontunebtn", "rt-suggest", "rt-preview", "rt-copy", "rt-write",
              "ag-diagnose", "ag-cp-now", "tg-eval-now", "ag-prov-poll", "ag-prov-test"):
        assert f'id="{i}"' in HTML, i
    for fmt in ("sh", "systemd", "docker", "ini"):
        assert f'<option value="{fmt}">' in _between(HTML, 'id="lk-exportpick"', "</select>")


def test_every_id_the_script_looks_up_exists():
    ids = set(re.findall(r'id="([^"]+)"', HTML)) | set(re.findall(r'id="([a-z0-9-]+)"', JS))
    used = set(re.findall(r"\$\('#([a-zA-Z0-9_-]+)'\)", JS))
    assert not used - ids


def test_load_uses_the_advisor_when_nothing_is_saved():
    assert "if(body.auto)body=await resolveAuto(body);" in JS
    assert "post('/api/models/optimize',{path:body.model,target:'balanced'})" in JS
