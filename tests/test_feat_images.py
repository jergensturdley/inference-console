#!/usr/bin/env python3
"""Images tab (image_gen.py): ComfyUI host CRUD, UI -> API workflow conversion, form fields,
generate/poll/view, upload, cancel, free, import, and the UI glue. No network: every ComfyUI
request goes through an httpx.MockTransport.

Fixtures in tests/golden/ come from a real ComfyUI 0.46 server (node schemas trimmed, model
names and prompt neutralised).

    python -m pytest tests/test_feat_images.py
"""
import copy
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-images-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import image_gen as IG  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

GOLD = REPO / "tests" / "golden"
INFO = json.loads((GOLD / "comfy_object_info.json").read_text())
UI_WF = json.loads((GOLD / "comfy_ui_workflow.json").read_text())
TOK = "images-test-tok"
BASE = "http://comfy.test:8188"

# What the live server accepted for UI_WF (checked against ComfyUI 0.46 on a real box).
EXPECTED_API = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "demo-turbo.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "demo_te.safetensors", "type": "krea2", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "demo_vae.safetensors"}},
    "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 4.0, "sampling": "flow"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a lighthouse on a cliff at dusk", "clip": ["2", 0]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": 777, "steps": 8, "cfg": 1.0,
                                               "sampler_name": "euler", "scheduler": "beta",
                                               "positive": ["5", 0], "negative": ["6", 0],
                                               "latent_image": ["7", 0], "denoise": 1.0}},
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "draft"}},
}

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
       b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class FakeComfy:
    """A ComfyUI double for the endpoints image_gen uses."""

    def __init__(self):
        self.down = False
        self.prompts = {}          # prompt_id -> submitted prompt
        self.history = {}          # prompt_id -> history entry
        self.pending = []
        self.running = []
        self.calls = []
        self.uploads = []
        self.reject = None         # dict body for a 400 on /prompt
        self.userdata = {"workflows/02_Fast_Draft_8step.json": UI_WF}

    def finish(self, pid, ok=True, err=None):
        msgs = [["execution_start", {"prompt_id": pid, "timestamp": 1000}]]
        if ok:
            msgs.append(["execution_success", {"prompt_id": pid, "timestamp": 13500}])
            outputs = {"10": {"images": [{"filename": f"draft_{pid[:4]}_00001_.png", "subfolder": "", "type": "output"}]}}
        else:
            msgs.append(["execution_error", {"prompt_id": pid, "timestamp": 2000, "node_id": "8",
                                             "node_type": "KSampler", "exception_message": err or "boom"}])
            outputs = {}
        self.history[pid] = {"prompt": [0, pid, self.prompts.get(pid), {}, ["10"]], "outputs": outputs,
                             "status": {"status_str": "success" if ok else "error", "completed": ok, "messages": msgs}}
        self.pending = [p for p in self.pending if p[1] != pid]
        self.running = [p for p in self.running if p[1] != pid]

    def __call__(self, req: httpx.Request):
        self.calls.append((req.method, req.url.path))
        if self.down:
            raise httpx.ConnectError("connection refused", request=req)
        p, m = req.url.path, req.method
        if p == "/system_stats":
            return httpx.Response(200, json={
                "system": {"comfyui_version": "0.46.0", "python_version": "3.12.14 (main)", "pytorch_version": "2.14.1+rocm7.2",
                           "ram_total": 64 << 30, "ram_free": 40 << 30},
                "devices": [{"name": "cuda:0 AMD Radeon RX 7900 XT : native", "vram_total": 20 << 30, "vram_free": 12 << 30}]})
        if p == "/queue" and m == "GET":
            return httpx.Response(200, json={"queue_running": self.running, "queue_pending": self.pending})
        if p == "/queue" and m == "POST":
            body = json.loads(req.content)
            self.pending = [x for x in self.pending if x[1] not in body.get("delete", [])]
            return httpx.Response(200)
        if p == "/object_info":
            return httpx.Response(200, json=INFO)
        if p == "/models":
            return httpx.Response(200, json=["checkpoints", "loras", "vae", "text_encoders", "diffusion_models", "custom_nodes"])
        if p.startswith("/models/"):
            return httpx.Response(200, json={"diffusion_models": ["demo-turbo.safetensors"], "loras": ["demo_lora.safetensors"]}
                                  .get(p.split("/")[-1], []))
        if p == "/api/userdata" and req.url.params.get("dir") == "workflows":
            return httpx.Response(200, json=[k.split("/", 1)[1] for k in self.userdata])
        if p.startswith("/api/userdata/"):
            key = httpx.URL(str(req.url)).raw_path.decode().split("/api/userdata/", 1)[1]
            from urllib.parse import unquote
            key = unquote(key)
            if key in self.userdata:
                return httpx.Response(200, json=self.userdata[key])
            return httpx.Response(404)
        if p == "/prompt" and m == "POST":
            if self.reject:
                return httpx.Response(400, json=self.reject)
            body = json.loads(req.content)
            pid = f"{len(self.prompts) + 1:04d}abcd-0000-0000-0000-000000000000"
            self.prompts[pid] = body["prompt"]
            self.pending.append([len(self.prompts), pid, body["prompt"], {}, []])
            return httpx.Response(200, json={"prompt_id": pid, "number": len(self.prompts), "node_errors": {}})
        if p.startswith("/history/"):
            pid = p.split("/")[-1]
            return httpx.Response(200, json={pid: self.history[pid]} if pid in self.history else {})
        if p == "/history":
            return httpx.Response(200, json=self.history)
        if p == "/view":
            if req.url.params.get("filename", "").endswith(".png"):
                return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
            return httpx.Response(404)
        if p == "/upload/image":
            self.uploads.append(req.content)
            return httpx.Response(200, json={"name": "cat.png", "subfolder": "", "type": "input"})
        if p in ("/interrupt", "/free"):
            return httpx.Response(200)
        return httpx.Response(404)


@pytest.fixture()
def env(monkeypatch, tmp_path):
    fake = FakeComfy()
    monkeypatch.setattr(IG, "_transport", httpx.MockTransport(fake))
    monkeypatch.setattr(IG.DEPS, "data_dir", tmp_path)
    IG._info_cache.clear()
    # Other test modules re-import panel (fresh HOME), which re-runs image_gen.setup(); pin the
    # config hooks here so this module's requests and assertions see one config dict.
    cfg = {IG.CFG_KEY: {"hosts": []}}
    monkeypatch.setattr(IG.DEPS, "get_cfg", lambda: cfg)
    monkeypatch.setattr(IG.DEPS, "save_cfg", lambda: None)
    panel._sessions[TOK] = time.time() + 600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOK})
    c.cfg = cfg
    try:
        yield c, fake
    finally:
        panel._sessions.pop(TOK, None)


def _add(c, url=BASE, name="omarchy"):
    r = c.post("/api/images", json={"name": name, "base_url": url})
    assert r.status_code == 200, r.text
    return r.json()["id"]


# ----------------------------------------------------------------- conversion
def test_ui_to_api_matches_what_comfyui_accepted():
    assert IG.ui_to_api(UI_WF, INFO) == {k: {**v, "_meta": {"title": n["title"]}} for k, v in EXPECTED_API.items()
                                         for n in UI_WF["nodes"] if str(n["id"]) == k}


def test_api_format_detection():
    assert IG.is_api_format(EXPECTED_API)
    assert not IG.is_api_format(UI_WF)
    assert not IG.is_api_format({})


def _wf(nodes, links):
    return {"nodes": nodes, "links": links}


def test_bypassed_node_passes_its_input_through():
    wf = copy.deepcopy(UI_WF)
    # insert a bypassed LoRA between the model loader (1) and the shift node (4)
    wf["nodes"].append({"id": 20, "type": "LoraLoaderModelOnly", "mode": 4,
                        "inputs": [{"name": "model", "type": "MODEL", "link": 100}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [101]}],
                        "widgets_values": ["demo_lora.safetensors", 1.0]})
    wf["links"] = [l for l in wf["links"] if l[0] != 1] + [[100, 1, 0, 20, 0, "MODEL"], [101, 20, 0, 4, 0, "MODEL"]]
    for n in wf["nodes"]:
        if n["id"] == 4:
            n["inputs"][0]["link"] = 101
    api = IG.ui_to_api(wf, INFO)
    assert "20" not in api and api["4"]["inputs"]["model"] == ["1", 0]


def test_muted_node_dropped_and_notes_reroutes_primitives_handled():
    wf = copy.deepcopy(UI_WF)
    wf["nodes"] += [
        {"id": 30, "type": "MarkdownNote", "widgets_values": ["hello"]},
        {"id": 31, "type": "PreviewImage", "mode": 2, "inputs": [{"name": "images", "type": "IMAGE", "link": None}]},
        {"id": 32, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": 200}],
         "outputs": [{"name": "", "type": "VAE", "links": [201]}]},
        {"id": 33, "type": "PrimitiveNode", "outputs": [{"name": "INT", "type": "INT", "links": [202]}], "widgets_values": [55]},
    ]
    wf["links"] = [l for l in wf["links"] if l[0] != 9] + [[200, 3, 0, 32, 0, "VAE"], [201, 32, 0, 9, 1, "VAE"],
                                                           [202, 33, 0, 8, 1, "INT"]]
    for n in wf["nodes"]:
        if n["id"] == 9:
            n["inputs"][1]["link"] = 201
        if n["id"] == 8:   # seed widget converted to an input fed by a PrimitiveNode
            n["inputs"].append({"name": "seed", "type": "INT", "link": 202, "widget": {"name": "seed"}})
    api = IG.ui_to_api(wf, INFO)
    assert not {"30", "31", "32", "33"} & set(api)
    assert api["9"]["inputs"]["vae"] == ["3", 0]          # reroute followed back to the loader
    assert api["8"]["inputs"]["seed"] == 777              # primitive value lives in the target widget


def test_subgraphs_and_missing_nodes_are_refused_clearly():
    wf = copy.deepcopy(UI_WF)
    wf["definitions"] = {"subgraphs": [{"id": "uuid-1", "name": "Text to Image"}]}
    wf["nodes"].append({"id": 40, "type": "uuid-1"})
    with pytest.raises(IG.ConvertError, match="Export \\(API\\)"):
        IG.ui_to_api(wf, INFO)
    wf = copy.deepcopy(UI_WF)
    wf["nodes"].append({"id": 41, "type": "SomeCustomNode"})
    with pytest.raises(IG.ConvertError, match="not installed"):
        IG.ui_to_api(wf, INFO)


# ----------------------------------------------------------------- form fields
def test_fields_grouping_roles_and_choices():
    api = IG.ui_to_api(UI_WF, INFO)
    fs = {f["key"]: f for f in IG.fields(api, INFO)}
    assert fs["5.text"]["group"] == "prompt" and fs["5.text"]["role"] == "positive"
    assert fs["6.text"]["role"] == "negative"
    assert fs["8.seed"]["role"] == "seed" and fs["8.seed"]["group"] == "main"
    assert {fs[k]["group"] for k in ("8.steps", "7.width", "7.height", "7.batch_size")} == {"main"}
    assert fs["1.unet_name"]["group"] == "model" and fs["1.unet_name"]["type"] == "combo"
    assert "demo-turbo.safetensors" in fs["1.unet_name"]["choices"]
    assert fs["8.sampler_name"]["group"] == "advanced" and "euler" in fs["8.sampler_name"]["choices"]
    assert fs["10.filename_prefix"]["group"] == "other"
    assert fs["7.width"]["min"] == 16 and fs["7.width"]["step"] == 8


def test_repeated_main_fields_get_qualified_labels():
    api = IG.ui_to_api(UI_WF, INFO)
    api["11"] = copy.deepcopy(api["8"])
    api["11"]["_meta"] = {"title": "Pass 2"}
    labels = [f["label"] for f in IG.fields(api, INFO) if f["group"] == "main" and f["input"] == "seed"]
    assert len(labels) == 2 and len(set(labels)) == 2 and any("Pass 2" in x for x in labels)


def test_apply_values_validates():
    api = IG.ui_to_api(UI_WF, INFO)
    fs = IG.fields(api, INFO)
    out = IG.apply_values(api, {"5.text": "a red bicycle", "8.steps": "6", "7.width": 768}, fs)
    assert out["5"]["inputs"]["text"] == "a red bicycle" and out["8"]["inputs"]["steps"] == 6
    assert api["5"]["inputs"]["text"] != "a red bicycle"            # original untouched
    for bad in ({"9.nope": 1}, {"1.unet_name": "missing.safetensors"}, {"7.width": 1}, {"8.steps": "x"}):
        with pytest.raises(IG.HTTPException):
            IG.apply_values(api, bad, fs)


# ----------------------------------------------------------------- HTTP surface
def test_host_crud_and_probe(env):
    c, fake = env
    assert c.get("/api/images").json() == {"hosts": []}
    hid = _add(c)
    assert c.post("/api/images", json={"base_url": BASE + "/"}).status_code == 409
    assert c.post("/api/images", json={"base_url": "ftp://x"}).status_code == 400
    assert c.post("/api/images", json={"base_url": "http://u:p@h:1"}).status_code == 400
    h = c.get("/api/images").json()["hosts"][0]
    assert h["id"] == hid and h["status"]["reachable"] and h["status"]["version"] == "0.46.0"
    assert h["status"]["devices"][0]["vram_free"] == 12 << 30 and h["status"]["queue_pending"] == 0
    assert c.put(f"/api/images/{hid}", json={"name": "renamed", "enabled": False}).json()["name"] == "renamed"
    assert c.get("/api/images").json()["hosts"][0]["status"]["disabled"] is True
    fake.down = True
    t = c.post("/api/images/test", json={"base_url": "comfy.test:8188"}).json()
    assert t["reachable"] is False and "refused" in t["error"]
    assert c.delete(f"/api/images/{hid}").json() == {"ok": True}
    assert c.delete(f"/api/images/{hid}").status_code == 404
    assert c.cfg[IG.CFG_KEY]["hosts"] == []


def test_workflows_form_generate_poll_view(env):
    c, fake = env
    hid = _add(c)
    wl = c.get(f"/api/images/{hid}/workflows").json()
    assert wl["user"] == [{"id": "user:02_Fast_Draft_8step.json", "name": "02_Fast_Draft_8step"}] and wl["panel"] == []
    form = c.get(f"/api/images/{hid}/form", params={"workflow": "user:02_Fast_Draft_8step.json"}).json()
    assert form["outputs"] == ["10"] and any(f["key"] == "5.text" for f in form["fields"])
    r = c.post(f"/api/images/{hid}/generate", json={
        "workflow": "user:02_Fast_Draft_8step.json", "values": {"5.text": "a red bicycle", "8.seed": 5}, "runs": 3})
    assert r.status_code == 200, r.text
    jobs = r.json()["jobs"]
    assert [j["seeds"]["8.seed"] for j in jobs] == [5, 6, 7]
    sent = fake.prompts[jobs[0]["prompt_id"]]
    assert sent["5"]["inputs"]["text"] == "a red bicycle" and "_meta" not in sent["5"]
    assert {k: v for k, v in sent.items() if k not in ("5", "8")} == {k: v for k, v in EXPECTED_API.items() if k not in ("5", "8")}
    pid = jobs[2]["prompt_id"]
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json() == {"state": "queued", "position": 3, "outputs": []}
    fake.finish(pid)
    st = c.get(f"/api/images/{hid}/jobs/{pid}").json()
    assert st["state"] == "done" and st["secs"] == 12.5 and st["outputs"][0]["filename"].endswith(".png")
    o = st["outputs"][0]
    v = c.get(f"/api/images/{hid}/view", params={"filename": o["filename"], "subfolder": "", "type": "output"})
    assert v.status_code == 200 and v.content == PNG and v.headers["content-type"] == "image/png"
    assert v.headers["x-content-type-options"] == "nosniff"
    hist = c.get(f"/api/images/{hid}/history").json()["items"]
    assert hist[0]["prompt_id"] == pid
    fake.finish(jobs[0]["prompt_id"], ok=False, err="HIP out of memory")
    st = c.get(f"/api/images/{hid}/jobs/{jobs[0]['prompt_id']}").json()
    assert st["state"] == "error" and "HIP out of memory" in st["error"] and "KSampler #8" in st["error"]


def test_randomized_seeds_stay_linked(env):
    c, fake = env
    hid = _add(c)
    wf = copy.deepcopy(EXPECTED_API)
    wf["11"] = copy.deepcopy(wf["8"])          # second pass sharing the seed value
    r = c.post(f"/api/images/{hid}/generate", json={"api": wf, "runs": 2, "randomize_seed": True}).json()
    for j in r["jobs"]:
        assert j["seeds"]["8.seed"] == j["seeds"]["11.seed"]
    assert r["jobs"][0]["seeds"]["8.seed"] != 777 or r["jobs"][1]["seeds"]["8.seed"] != 777


def test_generate_errors_surface_node_errors(env):
    c, fake = env
    hid = _add(c)
    fake.reject = {"error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
                   "node_errors": {"1": {"class_type": "UNETLoader", "errors": [
                       {"message": "Value not in list", "details": "unet_name: 'gone.safetensors' not in [...]"}]}}}
    r = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API})
    assert r.status_code == 422 and "#1 UNETLoader: Value not in list" in r.json()["detail"]
    no_out = {k: v for k, v in EXPECTED_API.items() if k != "10"}
    assert "no output node" in c.post(f"/api/images/{hid}/generate", json={"api": no_out}).json()["detail"]
    bad = copy.deepcopy(EXPECTED_API)
    bad["12"] = {"class_type": "NotInstalled", "inputs": {}}
    assert "NotInstalled" in c.post(f"/api/images/{hid}/generate", json={"api": bad}).json()["detail"]
    assert c.post(f"/api/images/{hid}/generate", json={}).status_code == 400
    assert c.post("/api/images/nope/generate", json={"api": EXPECTED_API}).status_code == 404
    fake.down = True
    r = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API})
    assert r.status_code == 502


def test_view_and_paths_are_validated(env):
    c, fake = env
    hid = _add(c)
    for params in ({"filename": "../x.png"}, {"filename": "a/b.png"}, {"filename": "x.png", "type": "secret"},
                   {"filename": "x.png", "subfolder": "../../etc"}, {"filename": "x.png", "subfolder": "/abs"}):
        assert c.get(f"/api/images/{hid}/view", params=params).status_code == 400, params
    assert c.get(f"/api/images/{hid}/view", params={"filename": "x.txt"}).status_code == 404
    assert c.get(f"/api/images/{hid}/form", params={"workflow": "user:../../secrets.json"}).status_code == 400
    assert c.get(f"/api/images/{hid}/form", params={"workflow": "panel:../x"}).status_code == 400
    assert c.get(f"/api/images/{hid}/form", params={"workflow": "disk:/etc/passwd"}).status_code == 400
    assert c.get(f"/api/images/{hid}/jobs/bad%20id").status_code == 400


def test_import_list_delete_panel_workflows(env):
    c, fake = env
    hid = _add(c)
    r = c.post(f"/api/images/{hid}/import", json={"name": "Lighthouse v2", "workflow": UI_WF})
    assert r.status_code == 200 and r.json()["id"] == "panel:Lighthouse v2"
    r = c.post(f"/api/images/{hid}/import", json={"name": "api-export", "workflow": EXPECTED_API})
    assert r.status_code == 200
    assert [w["id"] for w in c.get(f"/api/images/{hid}/workflows").json()["panel"]] == ["panel:Lighthouse v2", "panel:api-export"]
    form = c.get(f"/api/images/{hid}/form", params={"workflow": "panel:api-export"}).json()
    assert any(f["key"] == "8.seed" for f in form["fields"])
    assert c.post(f"/api/images/{hid}/import", json={"name": "../evil", "workflow": UI_WF}).status_code == 400
    assert c.post(f"/api/images/{hid}/import", json={"name": "x", "workflow": {"nodes": [{"id": 1, "type": "Nope"}]}}).status_code == 422
    assert c.delete(f"/api/images/{hid}/workflows/api-export").json() == {"ok": True}
    assert c.delete(f"/api/images/{hid}/workflows/api-export").status_code == 404


def test_upload_interrupt_free_models(env):
    c, fake = env
    hid = _add(c)
    r = c.post(f"/api/images/{hid}/upload", params={"filename": "cat.png"}, content=PNG, headers={"Content-Type": "image/png"})
    assert r.json() == {"name": "cat.png"} and PNG in fake.uploads[0]
    assert c.post(f"/api/images/{hid}/upload", params={"filename": "cat.exe"}, content=PNG).status_code == 400
    assert c.post(f"/api/images/{hid}/upload", params={"filename": "cat.png"}, content=b"").status_code == 400
    pid = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    assert c.post(f"/api/images/{hid}/interrupt", params={"prompt_id": pid}).json() == {"ok": True}
    assert fake.pending == [] and ("POST", "/interrupt") in fake.calls
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json()["state"] == "unknown"     # deleted while pending
    pid2 = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    fake.finish(pid2, ok=False)
    fake.history[pid2]["status"]["messages"][-1] = ["execution_interrupted", {"prompt_id": pid2}]
    st = c.get(f"/api/images/{hid}/jobs/{pid2}").json()
    assert st["state"] == "cancelled" and "error" not in st
    assert c.post(f"/api/images/{hid}/free", json={}).json() == {"ok": True}
    m = c.get(f"/api/images/{hid}/models").json()
    assert m["diffusion_models"] == ["demo-turbo.safetensors"] and "custom_nodes" not in m


def test_object_info_is_cached(env):
    c, fake = env
    hid = _add(c)
    for _ in range(3):
        c.get(f"/api/images/{hid}/form", params={"workflow": "user:02_Fast_Draft_8step.json"})
    assert fake.calls.count(("GET", "/object_info")) == 1
    c.get(f"/api/images/{hid}/form", params={"workflow": "user:02_Fast_Draft_8step.json", "refresh": 1})
    assert fake.calls.count(("GET", "/object_info")) == 2


def test_requires_auth_and_csrf_header(env):
    c, fake = env
    anon = TestClient(panel.app)
    assert anon.get("/api/images").status_code == 401
    c.headers.pop("x-ic")
    assert c.post("/api/images", json={"base_url": BASE}).status_code == 403


# ----------------------------------------------------------------- UI glue
def _main_js():
    return (REPO / "web" / "static" / "app.js").read_text()


def test_ui_tab_wired():
    html, js = panel.HTML, _main_js()
    assert '<section id="t-images" class="hide">' in html and 'data-t="images"' in html
    tabs = re.findall(r"'(\w+)'", re.search(r"const TABS=\[(.*?)\];", js).group(1))
    assert tabs.index("images") == tabs.index("remote") + 1      # no digit shortcut shifts
    assert js.count("/* ==== feature:images ==== */") == 1
    assert js.index("/* ==== end feature:images ==== */") < js.index("/* ============================== boot")
    assert "if(t==='images')igOnTab();" in js and "\nigLoadHosts();\n" in js
    assert 'id="ig-open"' in html and 'rel="noopener"' in html
    for el in ("ig-host", "ig-wf", "ig-form", "ig-go", "ig-cancel", "ig-free", "ig-results", "ig-import", "igdlg"):
        assert f'id="{el}"' in html, el
    for sel in re.findall(r"\$\('#(ig-[\w-]+)'\)", js):
        assert f'id="{sel}"' in html, sel
