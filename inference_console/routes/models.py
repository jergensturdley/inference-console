"""Model library routes: list, delete, pin, fit and optimize.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import shlex, shutil
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _read_json, _write_json, BIN, CFG
from ..procs import _redact_cmd
from ..library import (_model_cache, _own_engine_pids, BENCHMARKS_PATH, bin_caps, estimate_vram,
                       human_size, LAUNCH_PROFILES_PATH, MODEL_META_PATH, scan_models, SPLIT_RE)
from ..engines.llama import MGR
from ..engines.avalon import SMGR
from ..engines.keyhole import KMGR
from ..engines.match import engine_matches
from ..hardware import vitals

# Defined in routes.agent, which loads after this module; panel.py binds it (_late_bind).
_LATE = ("OPT_AGENT",)
OPT_AGENT = None

router = RouteTable()

# ---------------------------------------------------------------- delete
class DeleteBody(BaseModel):
    path: str

@router.post("/api/models/delete")
def api_model_delete(b: DeleteBody):
    p = Path(b.path)
    if p.suffix.lower() != ".gguf":
        raise HTTPException(400, "not a gguf")
    roots = [Path(d).expanduser().resolve() for d in CFG["model_dirs"]]
    rp = p.resolve()
    if not any(rp.is_relative_to(root) for root in roots):
        raise HTTPException(400, "path outside configured model dirs")
    target = rp
    # inside an HF hub cache? delete the whole models--repo dir (frees blob storage)
    for root in roots:
        if rp.is_relative_to(root):
            rel = rp.relative_to(root).parts
            repo_dirs = [x for x in rel if x.startswith("models--")]
            if repo_dirs:
                cand = root.joinpath(*rel[: rel.index(repo_dirs[0]) + 1])
                if cand.name.startswith("models--"):
                    target = cand
            break
    if target.is_dir():
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
        count = sum(1 for f in target.rglob("*") if f.is_file())
        shutil.rmtree(target)
    else:
        # A split shard deletes its whole pack: llama.cpp treats the group as one model,
        # and leaving the remaining shards behind would show a broken entry.
        size = 0
        victims = [target]
        sm = SPLIT_RE.search(target.stem)
        if sm:
            base = target.stem[: sm.start()]
            victims = sorted(
                f for f in target.parent.iterdir()
                if f.is_file() and f.suffix.lower() == ".gguf"
                and (m := SPLIT_RE.search(f.stem)) and f.stem[: m.start()] == base
            )
        for f in victims:
            size += f.stat().st_size
            f.unlink(missing_ok=True)
        count = len(victims)
    _model_cache.clear()
    MGR.log(f"deleted {target.name} ({human_size(size)} freed)")
    return {"deleted": str(target), "freed_h": human_size(size), "count": count}

@router.get("/api/models")
def api_models():
    data = scan_models()
    profs = _read_json(LAUNCH_PROFILES_PATH, {})
    mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
    benches = _read_json(BENCHMARKS_PATH, [])
    pins = set(mmeta.get("pins", []))
    recents = mmeta.get("recents", {})
    # One hardware snapshot for the whole list: estimate_vram() would otherwise fork
    # nvidia-smi and probe both servers once per model.
    host_vit = vitals()
    srv_running = any(x.status().get("running") for x in (MGR, SMGR, KMGR))
    _g = host_vit.get("gpu") or {}
    own_pids = (_own_engine_pids() if srv_running else set()) \
        if (isinstance(_g.get("procs"), list) or _g.get("source") == "amdgpu-sysfs") else None
    # Compute latest benchmark per model path
    best_bench = {}
    for b in benches:
        mp = b.get("model_path") or b.get("model")
        if mp and mp not in best_bench:
            tps = b.get("gen_tps") or b.get("tok_s", 0)
            ptps = b.get("prompt_tps") or b.get("prompt_s", 0)
            best_bench[mp] = {"tok_s": tps, "gen_tps": tps, "prompt_s": ptps, "prompt_tps": ptps, "ts": b.get("ts", 0)}
    for m in data["models"]:
        p = m["path"]
        saved = profs.get(p, {})
        m["pinned"] = p in pins
        m["last_used"] = recents.get(p, 0)
        m["saved_profile"] = saved or None
        m["bench"] = best_bench.get(p)
        m["fit"] = estimate_vram(
            m,
            ctx=int(saved.get("ctx") or CFG.get("ctx", 8192) or 8192),
            ngl=99 if saved.get("ngl") is None else int(saved.get("ngl")),
            ctk=saved.get("ctk") or "f16",
            ctv=saved.get("ctv") or "f16",
            parallel=int(saved.get("parallel") or 1),
            preset=saved.get("preset") or "auto",
            ncmoe=int(saved.get("ncmoe") or 0),
            no_kv_offload=bool((saved.get("knobs") or {}).get("no_kv_offload")),
            ubatch=int(saved.get("ubatch") or 512),
            vit=host_vit, srv_running=srv_running, own_pids=own_pids,
        )
    # live swap-to-fit verdict against what is on the GPU right now (not for iGPU presets)
    try:
        import vram_stack
        st = vram_stack.stack()
        for m in data["models"]:
            f = m.get("fit")
            if f and not str(f.get("preset_resolved") or "").startswith("igpu"):
                f["live"] = vram_stack.fit_plan(f.get("vram_used_mb") or 0, st)
    except Exception:
        pass
    data["caps"] = bin_caps(CFG.get("server_binary", BIN))
    data["default_ctx"] = int(CFG.get("ctx", 8192) or 8192)
    return data

@router.get("/api/models/engines")
def api_model_engines(refresh: bool = False):
    """Which of Strata, Avalon, Keyhole and Maya can run each library model, plus the models they already
    have outside the library. Separate from /api/models: it asks the Strata CLI."""
    return engine_matches(scan_models()["models"], CFG.get("server_binary", BIN), refresh)

class PinBody(BaseModel):
    path: str
    pinned: bool | None = None

@router.post("/api/models/pin")
def api_model_pin(b: PinBody):
    mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
    pins = list(mmeta.get("pins", []))
    if b.pinned is True or (b.pinned is None and b.path not in pins):
        if b.path not in pins:
            pins.append(b.path)
        now_pinned = True
    else:
        pins = [x for x in pins if x != b.path]
        now_pinned = False
    mmeta["pins"] = pins
    _write_json(MODEL_META_PATH, mmeta)
    return {"path": b.path, "pinned": now_pinned, "pins": pins}

class FitQueryBody(BaseModel):
    model: str
    preset: str = "auto"
    ctx: int = 8192
    ngl: int = 99
    threads: int = 8
    fa: str = "auto"
    ctk: str = "f16"
    ctv: str = "f16"
    parallel: int = 1
    batch: int = 2048
    ubatch: int = 512
    ncmoe: int = 0
    mlock: bool = False
    no_mmap: bool = False
    draft: str = ""
    draft_max: int = 16
    draft_min: int = 0
    ot: str = ""
    tensor_split: str = ""
    tbatch: int | None = None
    keep: int | None = None
    jinja: str = "on"
    extra_args: str = ""
    knobs: dict = {}
    rpc: bool = False

@router.post("/api/models/fit")
def api_model_fit(b: FitQueryBody):
    meta = next((m for m in scan_models()["models"] if m["path"] == b.model), None)
    if not meta:
        raise HTTPException(404, "model not found")
    fit = estimate_vram(
        meta, ctx=b.ctx, ngl=b.ngl, ctk=b.ctk, ctv=b.ctv,
        parallel=b.parallel, preset=b.preset, ncmoe=b.ncmoe,
        no_kv_offload=bool((b.knobs or {}).get("no_kv_offload")),
        ubatch=int(b.ubatch or 512), swa_full=bool((b.knobs or {}).get("swa_full")),
    )
    try:
        args, resolved_preset, eff_ctx = MGR.build_args(
            b.model, preset=b.preset, extra_args=b.extra_args, ctx=b.ctx,
            ngl=b.ngl, threads=b.threads, fa=b.fa, ctk=b.ctk, ctv=b.ctv,
            parallel=b.parallel, batch=b.batch, ubatch=b.ubatch,
            ncmoe=b.ncmoe, mlock=b.mlock, no_mmap=b.no_mmap,
            draft=b.draft, draft_max=b.draft_max, draft_min=b.draft_min,
            ot=b.ot, tensor_split=b.tensor_split, tbatch=b.tbatch, keep=b.keep,
            jinja=b.jinja, port=int(CFG.get("port_base", 8830) or 8830), knobs=b.knobs,
            rpc=b.rpc,
        )
        cmd = _redact_cmd(shlex.join(args))
    except HTTPException as e:
        cmd = f"# {e.detail}"
    return {"fit": fit, "cmd": cmd}

class OptimizeBody(BaseModel):
    model: str = ""
    path: str = ""
    target: str = "balanced"   # an agent goal, or the short names speed | max_ctx

_TARGET_GOAL = {"speed": "fastest", "max_ctx": "max_context"}

@router.post("/api/models/optimize")
def api_model_optimize(b: OptimizeBody):
    target_path = b.path or b.model
    meta = next((m for m in scan_models()["models"] if m["path"] == target_path), None)
    if not meta:
        raise HTTPException(404, "model not found")
    try:
        adv = OPT_AGENT.advise(engine="llama", goal=_TARGET_GOAL.get(b.target, b.target), model=target_path, use_llm=False)
    except ValueError as e:
        raise HTTPException(400, str(e))
    rec = {k: v for k, v in adv["config"].items() if k != "model"}
    try:
        args, _, _ = MGR.build_args(target_path, port=int(CFG.get("port_base", 8830) or 8830), **rec)
        cmd = _redact_cmd(shlex.join(args))
    except Exception:
        cmd = ""
    return {**rec, "recommended": rec, "cmd": cmd, "fit": adv["fit"], "notes": adv["notes"], "plain": adv["plain"]}
