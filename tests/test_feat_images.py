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
import image_a1111 as A1  # noqa: E402
import image_gen as IG  # noqa: E402
import image_progress as IP  # noqa: E402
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
    """A ComfyUI double for the endpoints image_gen uses (plus an A1111 double on host forge.test)."""

    def __init__(self):
        self.a1_auth = None
        self.a1_payloads = []
        self.a1_block = None          # threading.Event: hold txt2img until set
        self.a1_interrupts = 0
        self.down = False
        self.prompts = {}          # prompt_id -> submitted prompt
        self.history = {}          # prompt_id -> history entry
        self.pending = []
        self.running = []
        self.calls = []
        self.uploads = []
        self.reject = None         # dict body for a 400 on /prompt
        self.userdata = {"workflows/02_Fast_Draft_8step.json": UI_WF}

    def a1111(self, req: httpx.Request):
        import base64
        if self.a1_auth and req.headers.get("authorization") != "Basic " + base64.b64encode(self.a1_auth.encode()).decode():
            return httpx.Response(401, json={"detail": "Not authenticated"})
        p, m = req.url.path, req.method
        if p == "/sdapi/v1/options":
            return httpx.Response(200, json={"sd_model_checkpoint": "sdxl_base.safetensors [31e35c80fc]"})
        if p == "/sdapi/v1/memory":
            return httpx.Response(200, json={"ram": {"total": 64 << 30, "free": 40 << 30},
                                             "cuda": {"system": {"total": 20 << 30, "free": 15 << 30}}})
        if p == "/sdapi/v1/progress":
            running = self.a1_block is not None and not self.a1_block.is_set()
            return httpx.Response(200, json={"progress": 0.5 if running else 0, "eta_relative": 3.2,
                                             "state": {"job_count": 1 if running else 0, "sampling_step": 5, "sampling_steps": 10},
                                             "current_image": base64.b64encode(PNG).decode() if running else None})
        if p == "/sdapi/v1/sd-models":
            return httpx.Response(200, json=[{"title": "sdxl_base.safetensors [31e35c80fc]"}, {"title": "juggernaut.safetensors [aa]"}])
        if p == "/sdapi/v1/samplers":
            return httpx.Response(200, json=[{"name": "Euler a"}, {"name": "DPM++ 2M"}])
        if p == "/sdapi/v1/schedulers":
            return httpx.Response(200, json=[{"name": "automatic", "label": "Automatic"}, {"name": "karras"}])
        if p == "/sdapi/v1/upscalers":
            return httpx.Response(200, json=[{"name": "Latent"}, {"name": "R-ESRGAN 4x+"}])
        if p == "/sdapi/v1/txt2img" and m == "POST":
            self.a1_payloads.append(json.loads(req.content))
            if self.a1_block is not None:
                self.a1_block.wait(10)
            n = self.a1_payloads[-1].get("batch_size", 1)
            return httpx.Response(200, json={"images": [base64.b64encode(PNG).decode()] * n,
                                             "info": json.dumps({"seed": self.a1_payloads[-1]["seed"]})})
        if p == "/sdapi/v1/interrupt":
            self.a1_interrupts += 1
            if self.a1_block is not None:
                self.a1_block.set()
            return httpx.Response(200, json={})
        if p == "/sdapi/v1/unload-checkpoint":
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"detail": "Not Found"})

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
        if req.url.host == "forge.test":
            return self.a1111(req)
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
            return httpx.Response(200, json={
                "diffusion_models": ["demo-turbo.safetensors", "krea2_turbo_bf16.safetensors", "flux-2-klein-base-4b.safetensors"],
                "loras": ["demo_lora.safetensors"], "text_encoders": ["qwen3vl_4b_fp8_scaled.safetensors", "qwen_3_4b.safetensors"],
                "vae": ["flux2-vae.safetensors"]}.get(p.split("/")[-1], []))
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
        if p == "/history" and m == "POST":
            for pid in json.loads(req.content).get("delete", []):
                self.history.pop(pid, None)
            return httpx.Response(200)
        if p == "/history":
            return httpx.Response(200, json=self.history)
        if p == "/templates/index.json":
            return httpx.Response(200, json=json.loads((GOLD / "comfy_templates_index.json").read_text()))
        if p.startswith("/templates/") and p.endswith(".json"):
            name = p[len("/templates/"):-5]
            src = {"image_krea2_turbo_t2i": KREA, "image_flux2_klein_text_to_image": KLEIN}.get(name)
            return httpx.Response(200, json=src) if src else httpx.Response(404)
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
    IG._tpl_cache.clear()
    IG._models_cache.clear()
    IG._watchers.clear()
    monkeypatch.setattr(IP, "_ws_connect", None)          # no websocket unless a test supplies one
    monkeypatch.setattr(A1, "_transport", httpx.MockTransport(fake))
    monkeypatch.setattr(A1, "_data_dir", tmp_path)
    A1._runners.clear()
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


def _add(c, url=BASE, name="gpu-box"):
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


def test_missing_nodes_are_refused_clearly():
    wf = copy.deepcopy(UI_WF)
    wf["nodes"].append({"id": 41, "type": "SomeCustomNode"})
    with pytest.raises(IG.ConvertError, match="not installed"):
        IG.ui_to_api(wf, INFO)


# ----------------------------------------------------------------- subgraphs (official templates)
KREA = json.loads((GOLD / "comfy_template_krea2.json").read_text())
KLEIN = json.loads((GOLD / "comfy_template_klein.json").read_text())


def test_flatten_krea2_template_instance_values_and_links():
    api = IG.ui_to_api(KREA, INFO)
    assert not any(k == "30" for k in api) and "30:3" in api and "49" in api and "29" in api
    ks = api["30:3"]["inputs"]
    assert ks["seed"] == 594361197674106                      # value set on the instance, not the inner default
    assert ks["positive"] == ["30:6", 0] and ks["negative"] == ["30:13", 0]
    assert api["30:5"]["inputs"]["width"] == ["49", 0] and api["30:5"]["inputs"]["height"] == ["49", 1]
    assert api["29"]["inputs"]["images"] == ["30:8", 0]       # parent link rewired to the inner output node
    assert api["30:24"]["inputs"]["value"] is True and api["30:23"]["inputs"]["value"] is False
    assert api["30:16"]["inputs"]["thinking"] is False and api["30:16"]["inputs"]["max_length"] == 512
    # V3 dynamic combo: children sent as 'parent.child', in option order
    tg = api["30:16"]["inputs"]
    assert tg["sampling_mode"] == "on" and tg["sampling_mode.temperature"] == 0.7 and tg["sampling_mode.top_k"] == 64
    assert tg["sampling_mode.seed"] == 0 and tg["use_default_template"] is True
    assert "system_prompt" not in tg                           # forceInput: socket only, no widget slot
    assert all(v["class_type"] not in ("MarkdownNote",) for v in api.values())


def test_flatten_klein_template_proxy_widgets_and_bypassed_instance():
    api = IG.ui_to_api(KLEIN, INFO)
    assert {k.split(":")[0] for k in api} == {"9", "75", "76"}          # bypassed instance 77 and its SaveImage dropped
    assert api["75:74"]["inputs"]["text"] == ["76", 0]                  # instance input linked from the parent
    assert api["75:66"]["inputs"]["width"] == ["75:68", 0]
    assert api["75:68"]["inputs"]["value"] == 1024                     # unlinked subgraph input: inner widget value


def test_subgraph_fields_expose_what_the_author_exposed():
    api = IG.ui_to_api(KREA, INFO)
    fs = {f["key"]: f for f in IG.fields(api, INFO)}
    assert fs["30:19.value"]["group"] == "prompt" and fs["30:19.value"]["label"] == "Text String (User Prompt)"
    assert fs["30:18.value"]["group"] == "internal"                     # system prompt stays tucked away
    assert fs["30:3.seed"]["role"] == "seed" and fs["30:3.steps"]["group"] == "internal"
    assert fs["30:24.value"]["group"] == "options" and fs["30:24.value"]["label"] == "Prompt enhance"
    assert fs["49.aspect_ratio"]["group"] == "main"
    assert "30:16.sampling_mode" not in fs and fs["30:16.sampling_mode.temperature"]["group"] == "internal"
    kfs = {f["key"]: f for f in IG.fields(IG.ui_to_api(KLEIN, INFO), INFO)}
    assert kfs["75:68.value"]["label"] == "Width" and kfs["75:69.value"]["label"] == "Height"   # primitives named by use
    assert kfs["76.value"]["role"] == "positive" and kfs["75:73.noise_seed"]["role"] == "seed"


def test_nested_and_muted_subgraphs():
    inner = {"id": "inner-sg", "name": "Inner", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [2]}],
             "nodes": [{"id": 1, "type": "LoadImage", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                        "widgets_values": ["example.png", "image"]}],
             "links": [{"id": 2, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"}]}
    outer = {"id": "outer-sg", "name": "Outer", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [5]}],
             "nodes": [{"id": 3, "type": "inner-sg", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [5]}]}],
             "links": [{"id": 5, "origin_id": 3, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"}]}
    ui = {"nodes": [{"id": 7, "type": "outer-sg", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [9]}]},
                    {"id": 8, "type": "SaveImage", "inputs": [{"name": "images", "type": "IMAGE", "link": 9}], "widgets_values": ["x"]},
                    {"id": 10, "type": "outer-sg", "mode": 2, "inputs": [], "outputs": []}],
          "links": [[9, 7, 0, 8, 0, "IMAGE"]], "definitions": {"subgraphs": [inner, outer]}}
    api = IG.ui_to_api(ui, INFO)
    assert set(api) == {"7:3:1", "8"} and api["8"]["inputs"]["images"] == ["7:3:1", 0]
    loop = {"id": "loop", "name": "Loop", "inputs": [], "outputs": [],
            "nodes": [{"id": 1, "type": "loop", "inputs": [], "outputs": []}], "links": []}
    with pytest.raises(IG.ConvertError, match="nested too deeply"):
        IG.ui_to_api({"nodes": [{"id": 1, "type": "loop"}], "links": [], "definitions": {"subgraphs": [loop]}}, INFO)


def test_model_family_and_alternatives():
    assert IG.model_family("krea2_turbo_fp8_scaled.safetensors") == ("krea2", "turbo")
    assert IG.model_family("flux-2-klein-4b.safetensors") == ("flux", "2", "klein", "4b")
    have = ["krea2_turbo_bf16.safetensors", "krea2_other.safetensors", "wan_2.1_vae.safetensors"]
    assert IG.model_alternative("krea2_turbo_fp8_scaled.safetensors", have) == "krea2_turbo_bf16.safetensors"
    assert IG.model_alternative("qwen_image_vae.safetensors", have) is None
    assert IG.model_alternative("vae.safetensors", have) is None         # one-token families are too vague
    req = IG.required_models(KREA)
    assert {m["name"] for m in req} == {"krea2_turbo_fp8_scaled.safetensors", "qwen3vl_4b_fp8_scaled.safetensors",
                                        "qwen_image_vae.safetensors", "krea2_darkbrush.safetensors"}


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
    assert c.get("/api/images").json()["hosts"] == []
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
    assert t["reachable"] is False and "refused" in t["error"] and "default port" not in t["error"]
    t = c.post("/api/images/test", json={"base_url": "https://comfy.test:8818"}).json()
    assert t["reachable"] is False and "plain http" in t["error"] and "default port is 8188" in t["error"]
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
    fr = c.post(f"/api/images/{hid}/free", json={}).json()
    assert fr["ok"] is True and fr["unit"] is None and fr["vram_used"] == 8 << 30 and fr["freed"] == 0
    m = c.get(f"/api/images/{hid}/models").json()
    assert m["diffusion_models"][0] == "demo-turbo.safetensors" and "custom_nodes" not in m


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
    assert "images" in tabs[:tabs.index("settings")]               # a rail entry with its own digit
    assert js.count("/* ==== feature:images ==== */") == 1
    assert js.index("/* ==== end feature:images ==== */") < js.index("/* ============================== boot")
    assert "if(t==='images')igOnTab();" in js and "\nigLoadHosts();\n" in js
    assert 'id="ig-open"' in html and 'rel="noopener"' in html
    for el in ("ig-host", "ig-wf", "ig-form", "ig-go", "ig-cancel", "ig-free", "ig-results", "ig-import", "igdlg"):
        assert f'id="{el}"' in html, el
    for sel in re.findall(r"\$\('#(ig-[\w-]+)'\)", js):
        assert f'id="{sel}"' in html, sel


# ----------------------------------------------------------------- templates
def _wait(fn, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_templates_listed_with_readiness_and_substitutes(env):
    c, fake = env
    hid = _add(c)
    first = c.get(f"/api/images/{hid}/workflows").json()
    assert first["templates_state"] in ("scanning", "done")
    wl = _wait(lambda: (lambda r: r if r["templates_state"] == "done" else None)(c.get(f"/api/images/{hid}/workflows").json()))
    t = {x["id"]: x for x in wl["templates"]}
    assert set(t) == {"template:image_krea2_turbo_t2i", "template:image_flux2_klein_text_to_image"}   # api_ and video skipped
    krea = t["template:image_krea2_turbo_t2i"]
    assert krea["status"] == "download" and "qwen_image_vae.safetensors" in krea["missing_models"]
    assert krea["substitutes"] == {"krea2_turbo_fp8_scaled.safetensors": "krea2_turbo_bf16.safetensors"}
    assert t["template:image_flux2_klein_text_to_image"]["status"] == "ready"
    form = c.get(f"/api/images/{hid}/form", params={"workflow": "template:image_krea2_turbo_t2i"}).json()
    unet = next(f for f in form["fields"] if f["key"] == "30:10.unet_name")
    assert unet["suggested"] == "krea2_turbo_bf16.safetensors"
    miss = {m["name"]: m for m in form["missing_models"]}
    assert miss["qwen_image_vae.safetensors"]["alternative"] is None and miss["qwen_image_vae.safetensors"]["url"].startswith("https://")
    assert c.get(f"/api/images/{hid}/form", params={"workflow": "template:../x"}).status_code == 400
    r = c.post(f"/api/images/{hid}/generate", json={"workflow": "template:image_flux2_klein_text_to_image",
                                                   "values": {"76.value": "a fox", "75:68.value": 768}})
    sent = fake.prompts[r.json()["jobs"][0]["prompt_id"]]
    assert sent["76"]["inputs"]["value"] == "a fox" and sent["75:68"]["inputs"]["value"] == 768
    assert "_ic" not in sent["75:68"]


# ----------------------------------------------------------------- websocket progress
def _preview_frame(pid, img=b"\xff\xd8\xff\xe0jpeg"):
    import struct
    meta = json.dumps({"prompt_id": pid, "image_type": "image/jpeg", "node_id": "8"}).encode()
    return struct.pack(">I", 4) + struct.pack(">I", len(meta)) + meta + img


def test_watcher_messages():
    import struct
    w = IP.Watcher("http://comfy.test:8188", connect=lambda *a, **k: None)
    w.track("p1", EXPECTED_API)
    w.handle(json.dumps({"type": "execution_start", "data": {"prompt_id": "p1"}}))
    w.handle(json.dumps({"type": "execution_cached", "data": {"prompt_id": "p1", "nodes": ["1", "3"]}}))
    w.handle(json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": "8", "display_node": "8"}}))
    w.handle(json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 3, "max": 8, "node": "8"}}))
    w.handle(_preview_frame("p1"))
    w.handle(struct.pack(">I", 1) + struct.pack(">I", 2) + b"\x89PNGlegacy")      # legacy frame -> current prompt
    w.handle(_preview_frame("someone-else"))
    w.handle(b"\x00")
    w.handle("not json")
    snap = w.snapshot("p1")
    assert snap["step"] == 3 and snap["steps"] == 8 and snap["node_class"] == "KSampler"
    assert snap["nodes_done"] == 2 and snap["nodes_total"] == len(EXPECTED_API) and snap["preview_seq"] == 2
    assert w.preview("p1") == (b"\x89PNGlegacy", "image/png")
    w.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": "p1"}}))
    w.handle(_preview_frame("p1"))                                           # late frames are ignored
    assert w.snapshot("p1")["preview_seq"] == 2 and w.snapshot("nope") is None
    assert IP.ws_url("https://h:1/sub", "c1") == "wss://h:1/sub/ws?clientId=c1"


class FakeWS:
    """websockets.sync.client.connect double: replays frames queued by the test."""

    def __init__(self, frames):
        import queue
        self.frames, self.sent, self.url = frames, [], None
        self.q = queue.Queue()

    def __call__(self, url, **kw):
        self.url = url
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def send(self, m):
        self.sent.append(m)

    def recv(self, timeout=None):
        import queue
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None


def test_generate_streams_progress_and_preview(env, monkeypatch):
    c, fake = env
    hid = _add(c)
    ws = FakeWS([])
    monkeypatch.setattr(IP, "_ws_connect", ws)
    r = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()
    job = r["jobs"][0]
    pid = job["prompt_id"]
    assert job["live"] is True and "clientId=inference-console-" in ws.url
    assert json.loads(ws.sent[0])["data"]["supports_preview_metadata"] is True
    body_client = IG._watchers[next(iter(IG._watchers))].client_id
    assert body_client in ws.url
    ws.q.put(json.dumps({"type": "progress", "data": {"prompt_id": pid, "value": 4, "max": 8, "node": "8"}}))
    ws.q.put(_preview_frame(pid))
    st = _wait(lambda: (lambda s: s if (s.get("progress") or {}).get("preview_seq") else None)(
        c.get(f"/api/images/{hid}/jobs/{pid}").json()))
    assert st["state"] == "queued" and st["progress"]["step"] == 4 and st["progress"]["node_class"] == "KSampler"
    pv = c.get(f"/api/images/{hid}/jobs/{pid}/preview")
    assert pv.status_code == 200 and pv.content.startswith(b"\xff\xd8") and pv.headers["cache-control"] == "no-store"
    assert c.get(f"/api/images/{hid}/jobs/other/preview").status_code == 404
    ws.q.put(json.dumps({"type": "execution_start", "data": {"prompt_id": pid}}))
    _wait(lambda: IG._watchers[next(iter(IG._watchers))].snapshot(pid)["started"])
    fake.pending = []          # left the queue, history not written yet
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json()["state"] == "running"
    c.put(f"/api/images/{hid}", json={"previews": False})
    r2 = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()
    assert r2["jobs"][0]["live"] is False
    for w in IG._watchers.values():
        w.stop()


# ----------------------------------------------------------------- A1111 / Forge / SD.Next
def _add_a1(c, auth=None):
    body = {"name": "forge", "base_url": "http://forge.test:7860", "kind": "a1111"}
    if auth:
        body["auth"] = auth
    r = c.post("/api/images", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_a1111_host_probe_and_auth_masking(env):
    c, fake = env
    fake.a1_auth = "joe:secret"
    h = _add_a1(c, auth="joe:secret")
    assert h["kind"] == "a1111" and h["has_auth"] is True and "auth" not in h
    listed = c.get("/api/images").json()["hosts"][0]
    assert "auth" not in listed and listed["status"]["reachable"] and listed["status"]["checkpoint"].startswith("sdxl_base")
    assert listed["status"]["devices"][0]["vram_free"] == 15 << 30
    t = c.post("/api/images/test", json={"base_url": "http://forge.test:7860", "kind": "a1111", "id": h["id"]}).json()
    assert t["reachable"]
    t = c.post("/api/images/test", json={"base_url": "http://forge.test:7860", "kind": "a1111", "auth": "joe:wrong"}).json()
    assert not t["reachable"] and "unauthorized" in t["error"]
    assert c.post("/api/images", json={"base_url": "http://x:1", "kind": "nope"}).status_code == 400
    assert c.put(f"/api/images/{h['id']}", json={"auth": "no-colon"}).status_code == 400
    assert c.put(f"/api/images/{h['id']}", json={"auth": ""}).json()["has_auth"] is False


def test_a1111_form_generate_poll_view_history(env):
    c, fake = env
    hid = _add_a1(c)["id"]
    wl = c.get(f"/api/images/{hid}/workflows").json()
    assert wl["builtin"] == [{"id": "builtin:txt2img", "name": "Text to image"}] and wl["templates"] == []
    form = c.get(f"/api/images/{hid}/form", params={"workflow": "builtin:txt2img"}).json()
    fs = {f["key"]: f for f in form["fields"]}
    assert fs["p.checkpoint"]["value"].startswith("sdxl_base") and "juggernaut.safetensors [aa]" in fs["p.checkpoint"]["choices"]
    assert fs["p.sampler_name"]["value"] == "Euler a" and fs["p.scheduler"]["value"] == "automatic"
    assert fs["p.seed"]["role"] == "seed" and fs["p.prompt"]["role"] == "positive"
    r = c.post(f"/api/images/{hid}/generate", json={"workflow": "builtin:txt2img", "runs": 2, "values": {
        "p.prompt": "a lighthouse", "p.seed": 7, "p.batch_size": 2, "p.checkpoint": "juggernaut.safetensors [aa]"}})
    assert r.status_code == 200, r.text
    jobs = r.json()["jobs"]
    assert [j["seeds"]["p.seed"] for j in jobs] == [7, 8]
    st = _wait(lambda: (lambda s: s if s["state"] == "done" else None)(c.get(f"/api/images/{hid}/jobs/{jobs[1]['prompt_id']}").json()))
    assert len(st["outputs"]) == 2 and st["outputs"][0]["type"] == "local"
    sent = fake.a1_payloads[0]
    assert sent["prompt"] == "a lighthouse" and sent["seed"] == 7 and sent["batch_size"] == 2
    assert sent["override_settings"] == {"sd_model_checkpoint": "juggernaut.safetensors [aa]"}
    assert "checkpoint" not in sent and "hr_scale" not in sent and sent["send_images"] is True
    o = st["outputs"][0]
    v = c.get(f"/api/images/{hid}/view", params={"filename": o["filename"], "type": "local"})
    assert v.status_code == 200 and v.content == PNG
    for bad in ({"filename": "../config.json", "type": "local"}, {"filename": o["filename"], "type": "output"}):
        assert c.get(f"/api/images/{hid}/view", params=bad).status_code == 400
    hist = c.get(f"/api/images/{hid}/history").json()["items"]
    assert {i["prompt_id"] for i in hist} == {j["prompt_id"] for j in jobs}
    assert c.post(f"/api/images/{hid}/generate", json={"workflow": "user:x.json"}).status_code == 400
    assert c.post(f"/api/images/{hid}/import", json={"name": "x", "workflow": UI_WF}).status_code == 400
    assert c.post(f"/api/images/{hid}/upload", params={"filename": "a.png"}, content=PNG).status_code == 400
    assert c.post(f"/api/images/{hid}/free", json={}).json() == {"ok": True}
    assert c.get(f"/api/images/{hid}/models").json()["checkpoints"][0].startswith("sdxl_base")


def test_a1111_progress_preview_and_cancel(env, monkeypatch):
    import threading
    c, fake = env
    monkeypatch.setattr(A1, "PROGRESS_EVERY", 0.05)
    hid = _add_a1(c)["id"]
    fake.a1_block = threading.Event()
    jobs = c.post(f"/api/images/{hid}/generate", json={"workflow": "builtin:txt2img", "runs": 2,
                                                      "values": {"p.prompt": "x"}}).json()["jobs"]
    first, second = jobs[0]["prompt_id"], jobs[1]["prompt_id"]
    assert jobs[0]["seeds"]["p.seed"] >= 0                    # -1 ("random") resolved panel-side
    st = _wait(lambda: (lambda s: s if (s.get("progress") or {}).get("preview_seq") else None)(
        c.get(f"/api/images/{hid}/jobs/{first}").json()))
    assert st["state"] == "running" and st["progress"]["step"] == 5 and st["progress"]["steps"] == 10 and st["progress"]["eta"] == 3.2
    assert c.get(f"/api/images/{hid}/jobs/{first}/preview").content == PNG
    q = c.get(f"/api/images/{hid}/jobs/{second}").json()
    assert q["state"] == "queued" and q["position"] == 2
    assert c.post(f"/api/images/{hid}/interrupt", params={"prompt_id": second}).json() == {"ok": True}
    assert c.get(f"/api/images/{hid}/jobs/{second}").json()["state"] == "cancelled"
    c.post(f"/api/images/{hid}/interrupt", params={"prompt_id": first})
    st = _wait(lambda: (lambda s: s if s["state"] in ("done", "cancelled", "error") else None)(
        c.get(f"/api/images/{hid}/jobs/{first}").json()))
    assert st["state"] == "cancelled" and fake.a1_interrupts == 1 and len(fake.a1_payloads) == 1


# ----------------------------------------------------------------- reference images, save, delete
def test_sniff_image_and_ref_name():
    assert IG.sniff_image(PNG) == ("png", "image/png")
    assert IG.sniff_image(b"\xff\xd8\xff\xe0rest") == ("jpg", "image/jpeg")
    assert IG.sniff_image(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ("webp", "image/webp")
    assert IG.sniff_image(b"<html>nope</html>") is None
    assert IG._ref_name("photo.JPG", "png") == "photo.png"
    assert IG._ref_name("../../etc/passwd", "png") == "etc_passwd.png"
    assert IG._ref_name("", "webp") == "ref.webp"


def test_ref_from_output_and_url(env, monkeypatch):
    c, fake = env
    hid = _add(c)
    r = c.post(f"/api/images/{hid}/ref", json={"output": {"filename": "draft_00001_.png", "subfolder": "", "type": "output"}})
    assert r.status_code == 200 and r.json() == {"name": "cat.png"} and PNG in fake.uploads[-1]
    # an input image is already loadable: no copy
    n = len(fake.uploads)
    assert c.post(f"/api/images/{hid}/ref", json={"output": {"filename": "a.png", "subfolder": "refs", "type": "input"}}).json() == {"name": "refs/a.png"}
    assert len(fake.uploads) == n
    for bad in ({"output": {"filename": "../x.png"}}, {"output": {"filename": "x.png", "type": "secret"}}, {},
                {"url": "http://x/a.png", "output": {"filename": "a.png"}}):
        assert c.post(f"/api/images/{hid}/ref", json=bad).status_code == 400, bad
    assert c.post(f"/api/images/{hid}/ref", json={"url": "file:///etc/passwd"}).status_code == 400

    served = {"https://img.test/pics/cat%20photo.webp": (b"RIFF\x00\x00\x00\x00WEBPVP8 data", "image/webp"),
              "https://img.test/page.html": (b"<html></html>", "text/html")}

    def web(req):
        body = served.get(str(req.url))
        return httpx.Response(200, content=body[0], headers={"content-type": body[1]}) if body else httpx.Response(404)
    monkeypatch.setattr(IG, "_url_transport", httpx.MockTransport(web))
    r = c.post(f"/api/images/{hid}/ref", json={"url": "https://img.test/pics/cat%20photo.webp"})
    assert r.status_code == 200, r.text
    assert c.post(f"/api/images/{hid}/ref", json={"url": "https://img.test/page.html"}).status_code == 415
    assert c.post(f"/api/images/{hid}/ref", json={"url": "https://img.test/missing.png"}).status_code == 502


def test_view_download_sets_attachment(env):
    c, fake = env
    hid = _add(c)
    v = c.get(f"/api/images/{hid}/view", params={"filename": "a b.png", "download": "1"})
    assert v.status_code == 200 and v.headers["content-disposition"] == "attachment; filename*=UTF-8''a%20b.png"
    assert c.get(f"/api/images/{hid}/view", params={"filename": "a.png"}).headers["content-disposition"].startswith("inline")


def test_output_dir_from_argv(tmp_path):
    assert IG._output_dir_from_argv(["/opt/ComfyUI/main.py", "--listen", "0.0.0.0"]) == Path("/opt/ComfyUI/output").resolve()
    assert IG._output_dir_from_argv(["main.py", "--output-directory", "/data/out"]) == Path("/data/out")
    assert IG._output_dir_from_argv(["main.py", "--base-directory=/srv/comfy"]) == Path("/srv/comfy/output")
    assert IG._output_dir_from_argv([]) is None
    assert IG._is_local_address("127.0.0.1") and not IG._is_local_address("192.0.2.123")


def test_delete_outputs_local_and_remote(env, monkeypatch, tmp_path):
    c, fake = env
    hid = _add(c)
    pid = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    fake.finish(pid)
    fn = fake.history[pid]["outputs"]["10"]["images"][0]["filename"]
    out = tmp_path / "comfy-output"
    out.mkdir()
    (out / fn).write_bytes(PNG)
    (tmp_path / "secret.png").write_bytes(PNG)
    IG._OUTDIR_CACHE.clear()
    monkeypatch.setattr(IG, "local_output_dir", lambda h: out)
    assert c.get(f"/api/images/{hid}/outputs/capabilities").json() == {"delete_files": True}
    for bad in ({"filename": "../secret.png"}, {"filename": "x.png", "subfolder": "../.."}, {"filename": "x.png", "type": "input"}):
        assert c.post(f"/api/images/{hid}/outputs/delete", json={"items": [bad]}).status_code == 400, bad
    assert c.post(f"/api/images/{hid}/outputs/delete", json={"items": []}).status_code == 400
    r = c.post(f"/api/images/{hid}/outputs/delete", json={"items": [{"filename": fn, "type": "output", "prompt_id": pid}]}).json()
    assert r["deleted"] == [fn] and r["history_removed"] == [pid] and not (out / fn).exists()
    assert pid not in fake.history and (tmp_path / "secret.png").exists()
    # remote ComfyUI: the file cannot be removed, only the run's history entry
    pid2 = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    fake.finish(pid2)
    monkeypatch.setattr(IG, "local_output_dir", lambda h: None)
    fn2 = fake.history[pid2]["outputs"]["10"]["images"][0]["filename"]
    r = c.post(f"/api/images/{hid}/outputs/delete", json={"items": [{"filename": fn2, "prompt_id": pid2}]}).json()
    assert r == {"deleted": [], "not_deleted": [fn2], "history_removed": [pid2], "files_deletable": False}


def test_delete_outputs_a1111(env, tmp_path):
    c, fake = env
    r = c.post("/api/images", json={"name": "forge", "base_url": "http://forge.test:7860", "kind": "a1111"})
    hid = r.json()["id"]
    d = A1._out_dir({"id": hid})
    (d / "a1-x_0.png").write_bytes(PNG)
    r = c.post(f"/api/images/{hid}/outputs/delete", json={"items": [{"filename": "a1-x_0.png", "type": "local"}]}).json()
    assert r["deleted"] == ["a1-x_0.png"] and not (d / "a1-x_0.png").exists()
    assert c.post(f"/api/images/{hid}/outputs/delete", json={"items": [{"filename": "a.png", "type": "output"}]}).status_code == 400
    assert c.post(f"/api/images/{hid}/ref", json={"url": "https://x/a.png"}).status_code == 400


def test_images_ui_has_ref_save_delete():
    js = (REPO / "web" / "static" / "app.js").read_text()
    html = (REPO / "web" / "index.html").read_text()
    for frag in ("data-igact=\"save\"", "data-igact=\"del\"", "data-igact=\"ref\"", "showSaveFilePicker",
                 "'/outputs/delete'", "igU('/ref')", "addEventListener('paste'", "addEventListener('drop'",
                 "data-igrecent", "confirmDlg('Delete image'"):
        assert frag in js, frag
    assert 'id="ig-pickdlg"' in html and 'id="ig-pickgrid"' in html


def test_free_reports_stuck_vram_and_restart(env, monkeypatch):
    c, fake = env
    hid = _add(c)
    monkeypatch.setattr(IG, "FREE_SETTLE_S", 0.6)
    monkeypatch.setattr(IG, "comfy_unit", lambda h: None)
    assert c.post(f"/api/images/{hid}/restart", json={}).status_code == 409        # not a local unit
    monkeypatch.setattr(IG, "comfy_unit", lambda h: "comfyui.service")
    calls = []
    monkeypatch.setattr(IG, "_systemctl", lambda *a, timeout=30: calls.append(a) or
                        __import__("types").SimpleNamespace(returncode=0, stdout="", stderr=""))
    fr = c.post(f"/api/images/{hid}/free", json={}).json()
    assert fr["unit"] == "comfyui.service" and fr["busy"] == 0
    fake.pending.append([1, "busy-job", {}, {}, []])
    r = c.post(f"/api/images/{hid}/restart", json={})
    assert r.status_code == 409 and "1 job" in r.json()["detail"] and not calls
    r = c.post(f"/api/images/{hid}/restart", json={"force": True})
    assert r.status_code == 200, r.text
    assert calls == [("restart", "comfyui.service")] and r.json()["vram_used"] == 8 << 30


def test_comfy_unit_matches_port(monkeypatch, tmp_path):
    IG._UNIT_CACHE.clear()
    monkeypatch.setattr(IG, "_is_local_address", lambda host: True)
    ns = __import__("types").SimpleNamespace
    def fake_ctl(*a, timeout=30):
        if a[0] == "list-units":
            return ns(returncode=0, stdout="other.service loaded active running x\ncomfyui.service loaded active running y\n", stderr="")
        return ns(returncode=0, stdout={"other.service": "11", "comfyui.service": "22"}[a[1]] + "\n", stderr="")
    monkeypatch.setattr(IG, "_systemctl", fake_ctl)
    real = Path.read_bytes
    cmd = {"/proc/11/cmdline": b"python\0/srv/other/main.py\0--port\08188\0",
           "/proc/22/cmdline": b"python\0/srv/ComfyUI/main.py\0--listen\0--port\08189\0"}
    monkeypatch.setattr(Path, "read_bytes", lambda self: cmd[str(self)] if str(self) in cmd else real(self))
    assert IG.comfy_unit({"id": "a", "base_url": "http://127.0.0.1:8189", "kind": "comfyui"}) == "comfyui.service"
    IG._UNIT_CACHE.clear()
    assert IG.comfy_unit({"id": "b", "base_url": "http://127.0.0.1:8188", "kind": "comfyui"}) == "other.service"
    IG._UNIT_CACHE.clear()
    assert IG.comfy_unit({"id": "c", "base_url": "http://127.0.0.1:9999", "kind": "comfyui"}) is None


def test_lost_job_is_not_running_forever(env, monkeypatch):
    """A job ComfyUI lost (restart) started on the websocket and never finished: it reads as
    running only for a short grace, then unknown, so the UI can mark it lost."""
    c, fake = env
    hid = _add(c)
    pid = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    w = IP.Watcher("http://comfy.test:8188", connect=lambda *a, **k: None)
    w.track(pid, EXPECTED_API)
    w.handle(json.dumps({"type": "execution_start", "data": {"prompt_id": pid}}))
    monkeypatch.setattr(IG, "watcher", lambda h, create=True: w)
    fake.pending.clear()                           # ComfyUI restarted: queue and history gone
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json()["state"] == "running"    # within the grace
    monkeypatch.setattr(IG, "LOST_GRACE_S", 0.0)
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json()["state"] == "unknown"
    w.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": pid}}))
    assert c.get(f"/api/images/{hid}/jobs/{pid}").json()["state"] == "running"    # finished, history pending


def test_history_and_job_hide_deleted_files(env, monkeypatch, tmp_path):
    c, fake = env
    hid = _add(c)
    pid = c.post(f"/api/images/{hid}/generate", json={"api": EXPECTED_API}).json()["jobs"][0]["prompt_id"]
    fake.finish(pid)
    imgs = fake.history[pid]["outputs"]["10"]["images"]
    imgs.append(dict(imgs[0], filename="second_00002_.png"))     # a run with two images
    out = tmp_path / "out"
    out.mkdir()
    (out / imgs[1]["filename"]).write_bytes(PNG)                 # the first one was deleted
    monkeypatch.setattr(IG, "local_output_dir", lambda h: out)
    items = c.get(f"/api/images/{hid}/history").json()["items"]
    assert [o["filename"] for o in items[0]["outputs"]] == ["second_00002_.png"]
    job = c.get(f"/api/images/{hid}/jobs/{pid}").json()
    assert [o["filename"] for o in job["outputs"]] == ["second_00002_.png"]
    monkeypatch.setattr(IG, "local_output_dir", lambda h: None)  # remote: nothing to check against
    assert len(c.get(f"/api/images/{hid}/history").json()["items"][0]["outputs"]) == 2


def test_restart_when_idle_keeps_the_queue(env, monkeypatch):
    c, fake = env
    hid = _add(c)
    monkeypatch.setattr(IG, "comfy_unit", lambda h: "comfyui.service")
    monkeypatch.setattr(IG, "RESTART_POLL_S", 0.05)
    calls = []
    monkeypatch.setattr(IG, "_systemctl", lambda *a, timeout=30: calls.append(a) or
                        __import__("types").SimpleNamespace(returncode=0, stdout="", stderr=""))
    fake.pending.append([1, "queued-job", {}, {}, []])
    r = c.post(f"/api/images/{hid}/restart", json={"when_idle": True}).json()
    assert r["scheduled"] and r["busy"] == 1
    assert c.post(f"/api/images/{hid}/restart", json={"when_idle": True}).json()["scheduled"]   # no duplicate
    time.sleep(0.4)
    assert not calls, "restarted with a job still queued"
    fake.pending.clear()
    for _ in range(60):
        if calls:
            break
        time.sleep(0.05)
    assert calls == [("restart", "comfyui.service")]
    js = (REPO / "web" / "static" / "app.js").read_text()
    assert "when_idle:true" in js and "data-igcancel" in js and "'Cancel all jobs'" in js
    assert "force:!!r.busy" not in js


VIDEO_API = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "start.png"}},
    "2": {"class_type": "LoadVideo", "inputs": {"file": "clip.mp4"}},
    "3": {"class_type": "WanImageToVideo", "inputs": {"width": 512, "height": 640, "length": 81, "batch_size": 1}},
    "4": {"class_type": "CreateVideo", "inputs": {"images": ["3", 0], "fps": 24.0}},
    "5": {"class_type": "SaveVideo", "inputs": {"video": ["4", 0], "filename_prefix": "video/x", "format": "auto", "codec": "auto"}},
}
VIDEO_INFO = {
    "LoadImage": {"input": {"required": {"image": [["start.png"], {"image_upload": True}]}}},
    "LoadVideo": {"input": {"required": {"file": [["clip.mp4"], {"video_upload": True}]}}},
    "WanImageToVideo": {"input": {"required": {"width": ["INT", {"min": 16, "max": 4096}], "height": ["INT", {"min": 16, "max": 4096}],
                                                "length": ["INT", {"min": 1, "max": 1000}], "batch_size": ["INT", {"min": 1}]}}},
    "CreateVideo": {"input": {"required": {"images": ["IMAGE"], "fps": ["FLOAT", {"min": 1.0, "max": 120.0}]}}},
    "SaveVideo": {"input": {"required": {"video": ["VIDEO"], "filename_prefix": ["STRING", {}],
                                         "format": [["auto", "mp4"]], "codec": [["auto", "h264"]]}}},
}


def test_video_fields_outputs_and_upload(env):
    flds = {f["key"]: f for f in IG.fields(VIDEO_API, VIDEO_INFO)}
    assert flds["1.image"]["type"] == "image" and flds["2.file"]["type"] == "video" and flds["2.file"]["group"] == "image"
    assert flds["3.length"]["group"] == "main" and flds["3.length"]["label"] == "Frames"
    assert flds["4.fps"]["group"] == "main" and flds["4.fps"]["label"] == "FPS"
    api = IG.apply_values(VIDEO_API, {"2.file": "upload-1.mp4", "3.length": 49}, list(flds.values()))
    assert api["2"]["inputs"]["file"] == "upload-1.mp4" and api["3"]["inputs"]["length"] == 49
    # SaveVideo reports its file under "images" with animated; VHS under "gifs"
    e = {"outputs": {"5": {"images": [{"filename": "x_00001_.mp4", "subfolder": "video", "type": "output"}], "animated": [True]},
                     "6": {"gifs": [{"filename": "v_00001.webm", "subfolder": "", "type": "output"}]},
                     "7": {"images": [{"filename": "a.webp", "subfolder": "", "type": "output"}]}}}
    media = {o["filename"]: o["media"] for o in IG._outputs(e)}
    assert media == {"x_00001_.mp4": "video", "v_00001.webm": "video", "a.webp": "image"}
    assert IG.sniff_video(b"\x00\x00\x00\x20ftypisom" + b"\0" * 20) == ("mp4", "video/mp4")
    assert IG.sniff_video(b"\x00\x00\x00\x14ftypqt  " + b"\0" * 8)[0] == "mov"
    assert IG.sniff_video(b"\x1a\x45\xdf\xa3" + b"\0" * 20 + b"webm")[0] == "webm"
    assert IG.sniff_video(PNG) is None
    c, fake = env
    hid = _add(c)
    mp4 = b"\x00\x00\x00\x20ftypisom" + b"\0" * 64
    r = c.post(f"/api/images/{hid}/upload?filename=clip.mp4", content=mp4, headers={"Content-Type": "video/mp4"})
    assert r.status_code == 200, r.text
    assert c.post(f"/api/images/{hid}/upload?filename=fake.mp4", content=PNG).status_code == 415
    assert c.post(f"/api/images/{hid}/upload?filename=x.exe", content=mp4).status_code == 400


def test_video_templates_and_ui():
    idx = [{"type": "video", "title": "Video", "templates": [{"name": "video_wan_t2v", "mediaType": "image"}]},
           {"type": "audio", "title": "Audio", "templates": [{"name": "audio_x", "mediaType": "image"}]}]
    c = IG._template_candidates(idx)
    assert [(t["name"], t["media"]) for t in c] == [("video_wan_t2v", "video")]
    js = (REPO / "web" / "static" / "app.js").read_text()
    for frag in ("f.type==='video'", "igIsVideo(o)", "accept=\"video/*\"", "data-media=", "🎬 "):
        assert frag in js, frag
