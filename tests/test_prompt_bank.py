"""Prompt bank (/api/prompts) and recalling a render's prompt (/api/images/<id>/jobs/<pid>/prompt)."""
import json
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import prompt_bank as PBK

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def c(tmp_path, monkeypatch):
    monkeypatch.setattr(PBK.DEPS, "path", tmp_path / "image_prompts.json")
    monkeypatch.setattr(PBK.DEPS, "atomic_write", None)
    app = FastAPI()
    app.include_router(PBK.router)
    cl = TestClient(app)
    cl.file = tmp_path / "image_prompts.json"
    return cl


def _new(c, **kw):
    body = {"name": "Night market", "body": "a night market, neon, steam", "tags": ["Night", "street", "night"]}
    body.update(kw)
    r = c.post("/api/prompts", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_create_list_update_delete(c):
    e = _new(c, negative="blurry")
    assert e["tags"] == ["night", "street"] and e["uses"] == 0 and len(e["id"]) == 12
    assert json.loads(c.file.read_text())["entries"][0]["name"] == "Night market"
    r = c.get("/api/prompts").json()
    assert [x["id"] for x in r["entries"]] == [e["id"]] and ["night", 1] in [list(t) for t in r["tags"]]
    u = c.put(f"/api/prompts/{e['id']}", json={"starred": True, "tags": ["film"],
                                               "thumb": {"host": "h1", "filename": "a.png"}}).json()
    assert u["starred"] and u["tags"] == ["film"] and u["body"] == e["body"] and u["thumb"]["filename"] == "a.png"
    u = c.put(f"/api/prompts/{e['id']}", json={"clear_thumb": True}).json()
    assert u["thumb"] is None
    assert c.post(f"/api/prompts/{e['id']}/use", json={"workflow": "user:x.json"}).json()["uses"] == 1
    assert c.delete(f"/api/prompts/{e['id']}").json() == {"ok": True}
    assert c.get("/api/prompts").json()["entries"] == []
    assert c.delete(f"/api/prompts/{e['id']}").status_code == 404


def test_validation(c):
    for bad, code in (({"name": "", "body": "x"}, 400), ({"name": "x", "body": "  "}, 400),
                      ({"name": "x", "body": "y", "kind": "macro"}, 400),
                      ({"name": "has space", "body": "a", "kind": "wildcard"}, 400),
                      ({"name": "w", "body": "# only a comment", "kind": "wildcard"}, 400),
                      ({"name": "x", "body": "y" * (PBK.MAX_BODY + 1)}, 413)):
        assert c.post("/api/prompts", json=bad).status_code == code, bad
    _new(c, name="lighting", body="golden hour\nneon", kind="wildcard")
    assert c.post("/api/prompts", json={"name": "Lighting", "body": "x", "kind": "wildcard"}).status_code == 409
    # prompts may share names; wildcards may not (they are referenced by name)
    _new(c, name="lighting", body="a prompt called lighting")


def test_bulk(c):
    a, b, w = _new(c), _new(c, name="B"), _new(c, name="mood", body="calm\nwild", kind="wildcard")
    assert c.post("/api/prompts/bulk", json={"ids": [a["id"], b["id"]], "action": "star"}).json()["count"] == 2
    c.post("/api/prompts/bulk", json={"ids": [a["id"], w["id"]], "action": "tag", "tag": "Fav"})
    ents = {e["id"]: e for e in c.get("/api/prompts").json()["entries"]}
    assert ents[a["id"]]["starred"] and "fav" in ents[a["id"]]["tags"] and "fav" in ents[w["id"]]["tags"]
    c.post("/api/prompts/bulk", json={"ids": [a["id"]], "action": "untag", "tag": "fav"})
    assert "fav" not in {e["id"]: e for e in c.get("/api/prompts").json()["entries"]}[a["id"]]["tags"]
    assert c.post("/api/prompts/bulk", json={"ids": [a["id"]], "action": "tag"}).status_code == 400
    assert c.post("/api/prompts/bulk", json={"ids": [], "action": "delete"}).status_code == 400
    assert c.post("/api/prompts/bulk", json={"ids": [a["id"]], "action": "nuke"}).status_code == 400
    c.post("/api/prompts/bulk", json={"ids": [a["id"], b["id"]], "action": "delete"})
    assert [e["id"] for e in c.get("/api/prompts").json()["entries"]] == [w["id"]]


def test_recent_dedupes_and_caps(c, monkeypatch):
    monkeypatch.setattr(PBK, "RECENT_MAX", 3)
    for p in ("a", "b", "a", "c", "d"):
        c.post("/api/prompts/recent", json={"body": p, "workflow": "w"})
    assert [r["body"] for r in c.get("/api/prompts").json()["recent"]] == ["d", "c", "a"]
    assert c.post("/api/prompts/recent", json={"body": "   "}).json() == {"ok": False}
    c.delete("/api/prompts/recent/all")
    assert c.get("/api/prompts").json()["recent"] == []


def test_import_merges_and_accepts_foreign_shapes(c):
    e = _new(c, tags=["night"])
    r = c.post("/api/prompts/import", json={"entries": [
        {"kind": "prompt", "name": "night market", "body": e["body"], "tags": ["film"], "starred": True},  # merge
        {"title": "Portrait", "prompt": "a portrait, 85mm", "tags": "people, Film"},                     # foreign
        {"content": "first line becomes the name\nmore"},                                                # name from body
        {"kind": "wildcard", "name": "palette", "body": "teal\norange"},
        {"name": "broken"},                                                                               # no body
        "not an object"]}).json()
    assert r == {"added": 3, "merged": 1, "skipped": 2}
    ents = c.get("/api/prompts").json()["entries"]
    m = next(x for x in ents if x["id"] == e["id"])
    assert m["tags"] == ["night", "film"] and m["starred"]
    names = {x["name"] for x in ents}
    assert {"Portrait", "first line becomes the name", "palette"} <= names
    assert next(x for x in ents if x["name"] == "Portrait")["tags"] == ["people", "film"]
    # re-importing an export changes nothing
    exp = c.get("/api/prompts/export")
    assert exp.headers["content-disposition"].startswith("attachment; filename=prompt-bank-")
    again = c.post("/api/prompts/import", json=exp.json()).json()
    assert again["added"] == 0 and again["merged"] == len(ents)


def test_corrupt_file_is_kept_aside(c):
    c.file.write_text("{not json")
    assert c.get("/api/prompts").json()["entries"] == []
    assert list(c.file.parent.glob("image_prompts.corrupt-*.json"))
    _new(c)
    assert len(c.get("/api/prompts").json()["entries"]) == 1


def test_job_prompt_recall(monkeypatch):
    import httpx
    import image_gen as IG
    api = {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "a lighthouse at dusk"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "blurry, text"}},
        "8": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0], "seed": 1}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}},
    }
    edit = {   # an edit model's encoder: input named prompt, plus a system prompt that is not the prompt
        "16": {"class_type": "Krea2EditGroundedEncode", "inputs": {"clip": ["3", 0], "prompt": "the woman, on a beach", "system_prompt": "sys"}},
        "17": {"class_type": "Krea2EditGroundedEncode", "inputs": {"clip": ["3", 0], "prompt": ""}},
        "19": {"class_type": "KSampler", "inputs": {"positive": ["16", 0], "negative": ["17", 0]}},
    }
    hist = {"pid-1": {"prompt": [0, "pid-1", api, {}, ["9"]], "outputs": {}, "status": {}},
            "pid-3": {"prompt": [0, "pid-3", edit, {}, []], "outputs": {}, "status": {}}}

    def comfy(req):
        pid = req.url.path.rsplit("/", 1)[-1]
        if req.url.path.startswith("/history/") and pid in hist:
            return httpx.Response(200, json={pid: hist[pid]})
        return httpx.Response(200, json={})
    monkeypatch.setattr(IG, "_transport", httpx.MockTransport(comfy))
    h = {"id": "h1", "name": "box", "base_url": "http://comfy.test:8188", "kind": "comfyui"}
    monkeypatch.setattr(IG, "_host_or_404", lambda hid: h)
    app = FastAPI()
    app.include_router(IG.router)
    cl = TestClient(app)
    r = cl.get("/api/images/h1/jobs/pid-1/prompt").json()
    assert r["positive"] == "a lighthouse at dusk" and r["negative"] == "blurry, text"
    r = cl.get("/api/images/h1/jobs/pid-3/prompt").json()
    assert r["positive"] == "the woman, on a beach" and r["negative"] == ""
    assert cl.get("/api/images/h1/jobs/pid-2/prompt").status_code == 404
    assert cl.get("/api/images/h1/jobs/bad$id/prompt").status_code == 400


def test_ui_wiring():
    js = (REPO / "web" / "static" / "app.js").read_text()
    html = (REPO / "web" / "index.html").read_text()
    for frag in ("function pbExpand", "pbFieldTools(id)", "pbHasTokens(vals[k])", "pbRecord(", "data-igact=\"recall\"",
                 "data-igact=\"pbsave\"", "'/import'", "/api/prompts", "confirmDlg('Delete "):
        assert frag in js, frag
    assert "prompt(" not in re.sub(r"(pb|_)prompt\(|\.prompt\(|Prompt\(", "", js.split("// ==================== prompt bank")[1])
    for frag in ('id="pbdlg"', 'id="pb-list"', 'id="pb-pop"', 'id="pb-tip"', 'data-pbtab="wildcard"', 'id="ig-pbopen"'):
        assert frag in html, frag


def test_recent_bulk_delete(c, monkeypatch):
    import prompt_bank as PBK
    t = iter(range(1000, 2000))
    monkeypatch.setattr(PBK.time, "time", lambda: next(t))
    for s in ("a cat", "a dog", "a fox"):
        c.post("/api/prompts/recent", json={"body": s})
    rec = c.get("/api/prompts").json()["recent"]
    ts = {r["body"]: r["ts"] for r in rec}
    r = c.post("/api/prompts/recent/delete", json={"ts": [ts["a cat"], ts["a fox"], 1]})
    assert r.json()["count"] == 2
    assert [x["body"] for x in c.get("/api/prompts").json()["recent"]] == ["a dog"]
    assert c.post("/api/prompts/recent/delete", json={"ts": []}).status_code == 400


def test_bulk_select_ui():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    js = (root / "web" / "static" / "app.js").read_text()
    html = (root / "web" / "index.html").read_text()
    assert 'id="pb-selall"' in html and "pb-entonly" in html
    assert "'/recent/delete'" in js and "PB.anchor" in js and "pbSelKey" in js
