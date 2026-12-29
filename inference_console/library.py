"""Model library: llama-server capability probe, GGUF metadata, model scan, VRAM fit
estimate and launch recommendation, iGPU detection.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import mmap, os, re, struct, subprocess, time
from pathlib import Path

import gguf_tensors
import vram_budget

from .config import APP_DIR, CFG

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("KMGR", "MAYA", "MGR", "SMGR", "vitals")
KMGR = MAYA = MGR = SMGR = vitals = None

# ---------------------------------------------------------------- llama-server capabilities
_caps_cache: dict = {}

def bin_caps(binary: str) -> dict:
    """Parse `llama-server --help` once per binary build so the panel only emits flags it understands."""
    try:
        st = os.stat(binary)
    except OSError:
        return {"exists": False}
    key = (binary, st.st_mtime_ns)
    if key in _caps_cache:
        return _caps_cache[key]
    help_txt, ver = "", ""
    try:
        help_txt = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        pass
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
        m = re.search(r"version:\s*(.+)", (r.stdout or "") + (r.stderr or ""))
        ver = m.group(1).strip() if m else ""
    except Exception:
        pass

    def _flag_live(flag: str) -> bool:
        """Advertised in --help and not marked removed/deprecated on its help entry."""
        lines = help_txt.splitlines()
        for i, ln in enumerate(lines):
            # only the flag-name column counts, not "use --x instead" in another entry's text
            head = re.split(r"\s{2,}", ln.strip(), maxsplit=1)[0]
            if re.search(r"(?:^|[\s,])" + re.escape(flag) + r"(?![\w-])", head):
                entry = ln
                if i + 1 < len(lines) and not lines[i + 1].lstrip().startswith("-"):
                    entry += " " + lines[i + 1]   # wrapped description line
                return not re.search(r"\b(removed|deprecated)\b", entry, re.I)
        return False

    caps = {
        "exists": True, "version": ver,
        "fa_value": bool(re.search(r"--flash-attn \[on\|off", help_txt)),
        "ncmoe": "--n-cpu-moe" in help_txt,
        "metrics": "--metrics" in help_txt,
        "fit": bool(re.search(r"--fit \[on\|off\]", help_txt)),
        "ctk": "--cache-type-k" in help_txt,
        "mlock": "--mlock" in help_txt,
        "no_mmap": "--no-mmap" in help_txt,
        "parallel": "--parallel" in help_txt,
        "draft": ("--model-draft" in help_txt) or ("--spec-type" in help_txt),
        # llama.cpp removed --draft-max/--draft-min but still lists them (marked removed)
        # in --help, so a plain substring check would pass and the launch would fail.
        "draft_max": _flag_live("--draft-max"),
        "spec_draft_n_max": _flag_live("--spec-draft-n-max"),
        "spec_draft_n_min": _flag_live("--spec-draft-n-min"),
        "ot": "--override-tensor" in help_txt,
        "tensor_split": "--tensor-split" in help_txt,
        "tbatch": "--threads-batch" in help_txt,
        "keep": bool(re.search(r"--keep\s", help_txt)),
        "jinja": "--jinja" in help_txt,
        "rpc": _flag_live("--rpc"),
    }
    if not help_txt:   # unknown build: assume a modern llama.cpp
        caps.update(fa_value=True, ncmoe=True, metrics=True, ctk=True, mlock=True, no_mmap=True,
                    parallel=True, draft=True, draft_max=False, spec_draft_n_max=True,
                    spec_draft_n_min=True, ot=True, tensor_split=True,
                    tbatch=True, keep=True, jinja=True)
    _caps_cache.clear()
    _caps_cache[key] = caps
    return caps

# ---------------------------------------------------------------- gguf parsing
GTYPES = {0:1,1:1,2:1,3:1,4:4,5:4,6:4,7:1,8:None,9:None,10:8,11:8,12:8}  # value sizes; None=var
NAMES = {0:"u8",1:"i8",2:"u16",3:"i16",4:"u32",5:"i32",6:"f32",7:"bool",8:"str",9:"arr",10:"u64",11:"i64",12:"f64"}
FMT = {0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),5:("<i",4),6:("<f",4),7:("<?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}
WANT_GENERIC = {"general.architecture","general.name","general.file_type","general.size_label","general.quantization_imatrix",
                "general.type", "tokenizer.ggml.model", "tokenizer.ggml.pre", "clip.projector_type", "clip.vision.projector_type"}

def gguf_metadata(path: Path, limit_mb: int = 64):
    """Parse GGUF header KVs. Returns dict of interesting keys. Raises on bad magic."""
    out = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"gguf v{version} unsupported")
        f.seek(8)
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

        def read_str():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_val(t):
            if t == 8:
                return read_str()
            if t == 9:
                et, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                if et == 8:
                    vals = [read_str() for _ in range(n)]
                else:
                    fmt, sz = FMT[et]
                    vals = [struct.unpack(fmt, f.read(sz))[0] for _ in range(n)]
                return vals
            fmt, sz = FMT[t]
            return struct.unpack(fmt, f.read(sz))[0]

        per_layer = {}
        for _ in range(kv_count):
            key = read_str()
            t, = struct.unpack("<I", f.read(4))
            val = read_val(t)
            arch = out.get("general.architecture")
            if isinstance(val, list) and key.endswith(KV_LAYER_KEYS):
                per_layer[key] = val
            if key in WANT_GENERIC or (arch and key.startswith(arch + ".")):
                # head_count_kv / key_length / value_length are ARRAY-typed in GGUF. Every
                # converter emits a single element, so collapse numeric arrays to element 0 —
                # dropping them made GQA models look like MHA and inflated the KV estimate.
                if isinstance(val, list):
                    # Hybrid recurrent/attention stacks (Qwen3-Next style) flag each layer;
                    # only the attention layers hold a KV cache, so keep that count.
                    if key.endswith(".attention.recurrent_layers") and val:
                        out[arch + ".attention_layer_count"] = sum(1 for x in val if not x)
                    if val and not isinstance(val[0], str):
                        out[key] = val[0]
                else:
                    out[key] = val
            if f.tell() > limit_mb << 20:
                break
    layout = kv_layout({**out, **per_layer})
    if layout:
        out["kv_layout"] = layout
    return out

# Per-layer arrays that decide how much KV cache a model needs.
KV_LAYER_KEYS = (".attention.head_count_kv", ".attention.sliding_window_pattern")
# llama.cpp's built-in pattern for architectures whose GGUF does not carry one (load_swa_pattern):
# of every N layers, one keeps the full context and the others only a sliding window.
_SWA_PATTERN = {"gemma2": 2, "gemma3": 6, "gpt-oss": 2, "cohere2": 4}

def kv_layout(md: dict) -> dict | None:
    """KV cells per token for models with sliding-window attention, or None for the rest.

    Gemma 4 12B has 48 layers but only 8 cache the whole context; the other 40 keep the last
    1,024 tokens. Counting all 48 in full overstated its cache about 25 times at 32k."""
    arch = md.get("general.architecture") or ""
    g = lambda k, d=0: md.get(f"{arch}.attention.{k}", d) or d
    blocks, window = int(md.get(f"{arch}.block_count") or 0), int(g("sliding_window"))
    if not blocks or not window:
        return None
    pat = md.get(f"{arch}.attention.sliding_window_pattern") or _SWA_PATTERN.get(arch)
    if isinstance(pat, (list, tuple)) and len(pat) >= blocks:
        swa = [bool(x) for x in pat[:blocks]]
    elif isinstance(pat, int) and not isinstance(pat, bool) and pat > 1:
        swa = [i % pat < pat - 1 for i in range(blocks)]
    else:
        return None
    heads = g("head_count_kv") or g("head_count")
    heads = list(heads) if isinstance(heads, (list, tuple)) else [heads]
    embd, n_head = int(md.get(f"{arch}.embedding_length") or 0), g("head_count")
    n_head = int(n_head[0] if isinstance(n_head, (list, tuple)) else n_head)
    k = int(g("key_length") or (embd // n_head if n_head else 128))
    v = int(g("value_length") or k)
    ks, vs = int(g("key_length_swa") or k), int(g("value_length_swa") or v)
    out = {"window": window, "k": 0, "v": 0, "k_swa": 0, "v_swa": 0}
    for i in range(blocks - int(g("shared_kv_layers"))):      # the last ones reuse an earlier cache
        h = int(heads[i] if i < len(heads) else heads[-1])
        out["k_swa" if swa[i] else "k"] += h * (ks if swa[i] else k)
        out["v_swa" if swa[i] else "v"] += h * (vs if swa[i] else v)
    return out

QUANT_END_RE = re.compile(r"((?:IQ|TQ)\d_[0-9A-Z_]+|Q\d_[0-9A-Z_]+|MXFP4|BF16|FP16|F16|F32)$")
QUANT_ANY_RE = re.compile(r"((?:IQ|TQ)\d_[0-9A-Z_]+|Q\d_[0-9A-Z_]+|MXFP4|BF16|FP16|F16|F32)")
# llama.cpp split files: <base>-00001-of-00033.gguf — the library groups these into one entry
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})$")
MOE_RE = re.compile(r"\bA\d+B\b|\bA\d+x\d+B\b|[Mm]oe\b|[Mm]ixture")
_TOKEN_DROP = re.compile(r"^(i1|mmproj|[0-9.]+[bmk]?|[a-z])$", re.I)

def _tokens(name):
    out = set()
    for t in re.split(r"[-_. ]", name.lower()):
        if t and not _TOKEN_DROP.match(t) and not QUANT_ANY_RE.fullmatch(t.upper()):
            out.add(t)
    return out

def find_mmproj(model_path: str):
    p = Path(model_path)
    want = _tokens(p.stem)
    best = None
    for sib in p.parent.glob("*mmproj*.gguf"):
        toks = _tokens(sib.stem.replace("mmproj", ""))
        overlap = len(want & toks) / max(1, len(want | toks))
        sl = sib.stem.lower()
        pref = 2 if "q4" in sl else 1 if "q8" in sl else 0
        cand = (round(overlap, 3), pref, sib)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return str(best[2]) if best and best[0] > 0 else None

def find_draft(model_path: str):
    """Locate a speculative-decoding draft beside the weights: an MTP shared-expert file
    (`mtp-…`) or a classic draft GGUF (`…-draft…`). Prefers the token-overlap closest match,
    skips mmproj files and the model itself."""
    p = Path(model_path)
    want = _tokens(p.stem)
    best = None
    for sib in p.parent.glob("*.gguf"):
        if sib == p:
            continue
        sl = sib.stem.lower()
        if "mmproj" in sl or not ("mtp" in sl or "draft" in sl):
            continue
        toks = _tokens(sl.replace("mtp", "").replace("draft", ""))
        overlap = len(want & toks) / max(1, len(want | toks))
        cand = (round(overlap, 3), sib)
        if best is None or cand[0] > best[0]:
            best = cand
    return str(best[1]) if best else None

def human_size(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024

# general.file_type -> quant label. Values are the gguf LlamaFileType names with the
# MOSTLY_/ALL_ prefixes stripped; ids 4-6 and 33-35 are unassigned upstream, and 1024
# (GUESSED) is a sentinel rather than a quant, so it stays absent and renders "?".
# Kept as a literal rather than imported from gguf.constants: gguf pulls in numpy,
# requests and tqdm and is not a declared dependency, so an import-with-fallback would
# silently serve this table on any venv that lacks it. tests/test_panel_metrics.py
# asserts this table against a pinned spec fixture, and against gguf.constants when it
# happens to be importable, so drift fails loudly instead of quietly.
def _build_file_type_map():
    """Authoritative int→quant-name map (gguf-py LlamaFileType); static table = fallback."""
    try:
        from gguf.constants import LlamaFileType
        out = {}
        for m in LlamaFileType:
            if m.name == "GUESSED":
                continue
            out[int(m.value)] = m.name.replace("MOSTLY_", "").replace("ALL_F32", "F32")
        if out:
            return out
    except Exception:
        pass
    return {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",7:"Q8_0",8:"Q5_0",9:"Q5_1",10:"Q2_K",11:"Q3_K_S",12:"Q3_K_M",13:"Q3_K_L",14:"Q4_K_S",15:"Q4_K_M",16:"Q5_K_S",17:"Q5_K_M",18:"Q6_K",19:"IQ2_XXS",20:"IQ2_XS",21:"Q2_K_S",22:"IQ3_XS",23:"IQ3_XXS",24:"IQ1_S",25:"IQ4_NL",26:"IQ3_S",27:"IQ3_M",28:"IQ2_S",29:"IQ2_M",30:"IQ4_XS",31:"IQ1_M",32:"BF16",36:"TQ1_0",37:"TQ2_0",38:"MXFP4_MOE",39:"NVFP4",40:"Q1_0"}
_file_type = _build_file_type_map()

_model_cache = {}

def scan_models():
    models, accessories = [], []
    seen, _dupe_seen = set(), set()
    split_groups: dict = {}  # (dir, base-stem) -> head entry for a multi-shard pack
    for d in CFG["model_dirs"]:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*.gguf")):
            try:
                rp = f.resolve(strict=True)
            except OSError:
                continue
            if rp in seen:
                continue
            seen.add(rp)
            name_l = f.name.lower()
            if name_l.startswith("ggml-vocab"):
                continue
            st = rp.stat()
            if st.st_size < 1_000_000:  # LFS pointers / corrupt stubs
                continue
            key = (str(rp), st.st_mtime_ns, st.st_size)
            if "mmproj" in name_l or name_l.startswith("mtp-"):
                accessories.append({"path": str(f), "size": st.st_size})
                continue
            sm = SPLIT_RE.search(f.stem)
            if sm:
                gkey = (str(f.parent), f.stem[: sm.start()])
                g = split_groups.get(gkey)
                if g is not None:
                    g["shards"].append({"path": str(f), "size": st.st_size, "name": f.name})
                    continue
            if key in _model_cache:
                head = _model_cache[key]
                if sm:
                    head["shards"] = [{"path": str(f), "size": st.st_size, "name": f.name}]
                    split_groups[gkey] = head
                models.append(head)
                continue
            dupe_key = (f.stem, st.st_size)
            if dupe_key in _dupe_seen:
                continue
            _dupe_seen.add(dupe_key)
            try:
                md = gguf_metadata(f)
            except Exception as e:
                md = {"error": str(e)}
            arch = md.get("general.architecture", "?")
            stem = f.stem
            disp_name = stem[: sm.start()] if sm else stem
            qm = QUANT_END_RE.search(stem) or QUANT_ANY_RE.search(stem)
            quant = qm.group(1) if qm else _file_type.get(md.get("general.file_type", -1), "?")
            expert_count = md.get(f"{arch}.expert_count", 0) or 0
            expert_used = md.get(f"{arch}.expert_used_count", 0) or 0
            moe = bool(expert_count) or bool(MOE_RE.search(stem))
            name_label = md.get("general.size_label", "")
            embd = md.get(f"{arch}.embedding_length", 0) or 0
            n_head = md.get(f"{arch}.attention.head_count", 0) or 0
            n_kv = md.get(f"{arch}.attention.head_count_kv", n_head) or n_head
            k_len = md.get(f"{arch}.attention.key_length", (embd // n_head) if n_head else 128) or 128
            v_len = md.get(f"{arch}.attention.value_length", k_len) or k_len
            blocks = md.get(f"{arch}.block_count", 0) or 0
            attn_layers = md.get(f"{arch}.attention_layer_count", 0) or 0
            fai = md.get(f"{arch}.full_attention_interval", 0) or 0
            if not attn_layers and fai and blocks and fai > 1:
                attn_layers = blocks // fai
            mmproj = find_mmproj(str(f))
            m = {
                "path": str(f), "name": disp_name, "arch": arch,
                "quant": quant, "size": st.st_size, "size_h": human_size(st.st_size),
                "moe": moe, "vl": bool(VL_NAME_RE.search(stem)),
                "params": name_label, "ctx_len": md.get(f"{arch}.context_length", 0),
                "blocks": blocks, "embd": embd, "n_head": n_head, "n_kv": n_kv,
                "k_len": k_len, "v_len": v_len,
                "attn_layers": attn_layers, "kv_layout": md.get("kv_layout"),
                "experts": expert_count, "experts_used": expert_used,
                "imatrix": bool(md.get("general.quantization_imatrix", False)),
                "mmproj": mmproj,
                "adapter": md.get("general.type") == "adapter",   # a LoRA, not a model
                # how it splits text; only BPE models (tokenizer "gpt2") name one that a build must know
                "tok_pre": md.get("tokenizer.ggml.pre") or "" if md.get("tokenizer.ggml.model") == "gpt2" else "",
            }
            if sm:
                m["shards"] = [{"path": str(f), "size": st.st_size, "name": f.name}]
                split_groups[(str(f.parent), disp_name)] = m
            _model_cache[key] = m
            models.append(m)
    models.sort(key=lambda m: m["name"].lower())
    # Group totals: one entry per pack shows the sum of its shard sizes.
    for m in models:
        if m.get("shards"):
            m["size"] = sum(s["size"] for s in m["shards"])
            m["size_h"] = human_size(m["size"])
    # Cache keys carry mtime+size, so every re-download or re-quant adds an entry that a
    # scan never drops on its own. Forget entries for files that are gone.
    live_paths = {m["path"] for m in models}
    for stale in [k for k in _model_cache if k[0] not in live_paths]:
        _model_cache.pop(stale, None)
    return {"models": models, "mmproj": accessories}

_llama_arch_cache: dict = {}


def _build_names(binary: str, name: str, lib: str, controls: tuple) -> bool | None:
    """Whether a llama.cpp build (llama-server and the `lib` libraries beside it) contains `name`. Its tables
    are plain strings. None when they cannot be read that way: `controls` are names every build has."""
    try:
        exe = Path(binary).resolve(strict=True)
        files = [exe] + sorted(p for d in {exe.parent, exe.parent.parent / "lib"} if d.is_dir()
                               for p in d.glob(lib) if re.search(r"\.(so|dylib|dll)(\.|$)", p.name))
        key = (name, lib, tuple((str(f), f.stat().st_mtime_ns) for f in files))
    except OSError:
        return None
    if key not in _llama_arch_cache:
        def has(word: str) -> bool:
            for f in files:
                try:
                    with open(f, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                        if mm.find(word.encode() + b"\0") >= 0:
                            return True
                except (OSError, ValueError):
                    continue
            return False
        _llama_arch_cache[key] = has(name) if all(map(has, controls)) else None
    return _llama_arch_cache[key]


def llama_knows_arch(binary: str, arch: str) -> bool | None:
    return _build_names(binary, arch, "*llama*", ("qwen2moe", "gemma2")) if arch and arch != "?" else None


def llama_knows_tokenizer(binary: str, m: dict) -> bool | None:
    """A build can know a model's architecture and still refuse it over a newer tokenizer (Qwen4)."""
    return _build_names(binary, m["tok_pre"], "*llama*", ("qwen2", "llama-bpe")) if m.get("tok_pre") else None


def llama_loads(binary: str, m: dict) -> bool | None:
    """Whether this build can load a library model; None when that cannot be told."""
    return False if llama_knows_tokenizer(binary, m) is False else llama_knows_arch(binary, m.get("arch") or "")


_projector_cache: dict = {}


def mmproj_projector(mmproj: str) -> str:
    """The projector type an image file names, "" when it cannot be read."""
    try:
        key = (mmproj, os.stat(mmproj).st_mtime_ns)
        if key not in _projector_cache:
            md = gguf_metadata(Path(mmproj))
            _projector_cache[key] = md.get("clip.vision.projector_type") or md.get("clip.projector_type") or ""
    except Exception:
        return ""
    return _projector_cache[key]


def llama_knows_projector(binary: str, mmproj: str) -> bool | None:
    """Whether this build can read an image file. One it cannot read stops the whole model from loading."""
    name = mmproj_projector(mmproj)
    return _build_names(binary, name, "*mtmd*", ("gemma3", "pixtral")) if name else None


# ---------------------------------------------------------------- VRAM fit & launch profiles
LAUNCH_PROFILES_PATH = APP_DIR / "launch-profiles.json"
MODEL_META_PATH = APP_DIR / "model-meta.json"
BENCHMARKS_PATH = APP_DIR / "benchmarks.json"

KV_TYPE_BYTES = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625,
    "q5_1": 0.75, "q5_0": 0.6875, "q4_1": 0.625, "q4_0": 0.5625, "iq4_nl": 0.5625,
}

# Vision-language name markers. Substring matching is kept for the glued families
# (InternVL, Qwen3-VL without a separator) that word-boundary matching would miss, but
# `omni`/`vl` must not run straight into more letters, which is what made a bare
# `"vl" in stem` / `"omni" in stem` test flag OmniDocBench-style names.
# A paired mmproj sidecar is deliberately NOT used as a vl signal: find_mmproj() matches
# on token overlap, and in a flat library where files share a name prefix that overlap is
# non-zero for unrelated models, so it would tag every model VL (and flip the `auto`
# preset to vision). The name is the reliable signal here.
VL_NAME_RE = re.compile(
    r"(?i)(?:vlm|internvl|llava|pixtral|molmo|minicpm-v|vision|visual"
    r"|omni(?![a-z])|vl(?![a-z]))")

_own_pids_cache: dict = {"ts": 0.0, "pids": None}
_own_vram_cache: dict = {"ts": 0.0, "key": None, "mb": None}

def _own_engine_pids(ttl: float = 3.0) -> set:
    """Pids of engines this panel manages (llama.cpp incl. adopted, Avalon, Keyhole, Maya) plus their
    direct children; their VRAM is reclaimable because a relaunch replaces them. Cached for a
    few seconds: status() probes /health, and the Models tab estimates once per model."""
    now = time.time()
    if _own_pids_cache["pids"] is not None and now - _own_pids_cache["ts"] < ttl:
        return set(_own_pids_cache["pids"])
    pids: set = set()
    for getter in (lambda: MGR.status(), lambda: SMGR.status(), lambda: KMGR.status(),
                   lambda: globals()["MAYA"].status() if "MAYA" in globals() else {}):
        try:
            st = getter() or {}
        except Exception:
            continue
        if st.get("running") and st.get("pid"):
            pids.add(int(st["pid"]))
    for pid in list(pids):
        try:
            for task in Path(f"/proc/{pid}/task").iterdir():
                pids.update(int(k) for k in (task / "children").read_text().split() if k.isdigit())
        except OSError:
            pass
    _own_pids_cache.update(ts=now, pids=set(pids))
    return pids

def _own_amd_vram_mb(pids: set) -> int | None:
    """VRAM the panel's own engines hold on amdgpu (fdinfo), cached a few seconds."""
    key = tuple(sorted(pids))
    now = time.time()
    if _own_vram_cache["key"] == key and now - _own_vram_cache["ts"] < 3.0:
        return _own_vram_cache["mb"]
    try:
        from thermal_guard import proc_vram_mb
        mb = proc_vram_mb(list(pids))
    except Exception:
        mb = None
    mb = None if mb is None else int(mb)
    _own_vram_cache.update(ts=now, key=key, mb=mb)
    return mb

def _weight_split_for(model_meta: dict) -> dict | None:
    """Expert vs hot-path byte split from the GGUF tensor table (cached by file stat).
    None for models without a readable file, which keeps the file-size heuristics."""
    if "weight_split" in model_meta:
        return model_meta.get("weight_split") or None
    paths = [sh["path"] for sh in (model_meta.get("shards") or []) if sh.get("path")]
    if not paths and model_meta.get("path"):
        paths = [model_meta["path"]]
    if not paths or not all(Path(p).is_file() for p in paths):
        return None
    ws = gguf_tensors.weight_split(paths)
    if not ws or (ws.get("hot_bytes", 0) + ws.get("expert_bytes", 0)) <= 0:
        return None
    return ws

def estimate_vram(model_meta: dict, ctx: int = 8192, ngl: int = 99,
                  ctk: str = "f16", ctv: str = "f16", parallel: int = 1,
                  preset: str = "auto", ncmoe: int = 0,
                  vit: dict | None = None, srv_running: bool | None = None,
                  no_kv_offload: bool = False, ubatch: int = 512,
                  own_pids: set | None = None, reclaim_pids=(), swa_full: bool = False) -> dict:
    """Estimate VRAM & RAM footprint in MB for loading `model_meta` with given launch settings.

    Weights: from the GGUF tensor table when the file is readable (routed experts vs the
    hot path, input embeddings on the host), else from file-size fractions.
    Budget: measured per process when the GPU reports it (vram_budget), else the old
    heuristic. own_pids' VRAM is reclaimable; reclaim_pids adds other processes the caller
    plans to replace."""
    MB = 1048576.0
    size_mb = (model_meta.get("size", 0) or 0) / MB
    blocks = int(model_meta.get("blocks") or 32)
    n_kv = int(model_meta.get("n_kv") or 8)
    k_len = int(model_meta.get("k_len") or 128)
    v_len = int(model_meta.get("v_len") or 128)
    attn_layers = int(model_meta.get("attn_layers") or 0) or blocks
    moe = bool(model_meta.get("moe"))
    if preset in ("auto", ""):
        preset = "moe-split" if moe else ("vision" if (model_meta.get("vl") and model_meta.get("mmproj")) else "dense-gpu")

    eff_ngl = min(blocks, max(0, int(ngl))) if blocks > 0 else 32
    layer_frac = (eff_ngl / blocks) if blocks > 0 else 1.0
    ws = _weight_split_for(model_meta)
    staging_mb = 0.0
    cpu_expert_layers = 0

    if ws:
        hot_mb = ws["hot_bytes"] / MB
        per_layer_exp = [b / MB for b in ws.get("per_layer_expert_bytes") or []]
        if moe and per_layer_exp:
            n_exp_layers = len(per_layer_exp)
            if preset == "moe-split" and not (ncmoe and ncmoe > 0):
                cpu_expert_layers = n_exp_layers          # -ot ".ffn_.*_exps.=CPU"
            elif ncmoe and ncmoe > 0:
                cpu_expert_layers = min(n_exp_layers, int(ncmoe))   # first N layers' experts
            gpu_exp_mb = sum(per_layer_exp[cpu_expert_layers:])
            if cpu_expert_layers and eff_ngl > 0:
                # Prompt batches run the CPU experts' matmuls on the GPU (op offload), copying
                # one layer's expert weights at a time into the compute buffer.
                staging_mb = max(per_layer_exp[:cpu_expert_layers])
        else:
            gpu_exp_mb = ws.get("expert_bytes", 0) / MB
        weights_vram_mb = (hot_mb + gpu_exp_mb) * layer_frac
        weights_ram_mb = max(0.0, size_mb - weights_vram_mb)
    # MoE expert split or --n-cpu-moe keeps expert FFN weights (~75% of MoE file) on CPU RAM
    elif preset == "moe-split" and moe:
        weights_vram_mb = size_mb * 0.24 * layer_frac
        weights_ram_mb = size_mb - weights_vram_mb
    elif ncmoe and ncmoe > 0 and moe and blocks > 0:
        cpu_moe_frac = min(1.0, ncmoe / blocks)
        gpu_weights = size_mb * (1.0 - 0.75 * cpu_moe_frac) * layer_frac
        weights_vram_mb = gpu_weights
        weights_ram_mb = size_mb - weights_vram_mb
    else:
        weights_vram_mb = size_mb * layer_frac
        weights_ram_mb = size_mb * (1.0 - layer_frac)

    # Vision projector overhead if present
    mm_mb = 0.0
    if model_meta.get("mmproj"):          # build_args attaches it whenever it is there
        try:
            mm_mb = Path(model_meta["mmproj"]).stat().st_size / MB
        except OSError:
            mm_mb = 600.0

    kb = KV_TYPE_BYTES.get((ctk or "f16").lower(), 2.0)
    vb = KV_TYPE_BYTES.get((ctv or "f16").lower(), 2.0)
    # KV cache scales with total context across slots (llama.cpp -c is total context across slots unless divided,
    # but users often scale -c with parallel; we compute KV for the configured -c plus a small slot overhead).
    # Only attention layers hold KV: hybrid recurrent stacks report fewer than block_count.
    kv_per_tok_bytes = attn_layers * n_kv * (k_len * kb + v_len * vb)
    kv_total_mb = (kv_per_tok_bytes * max(512, int(ctx))) / MB
    lay = model_meta.get("kv_layout")
    if lay:
        cells = max(512, int(ctx))
        swa = cells if swa_full else min(cells, lay["window"] * max(1, int(parallel)) + int(ubatch or 512))
        kv_total_mb = ((lay["k"] * kb + lay["v"] * vb) * cells + (lay["k_swa"] * kb + lay["v_swa"] * vb) * swa) / MB
    if no_kv_offload:
        kv_vram_mb, kv_ram_mb = 0.0, kv_total_mb      # --no-kv-offload: KV stays in system RAM
    else:
        kv_vram_mb = kv_total_mb * layer_frac
        kv_ram_mb = kv_total_mb * (1.0 - layer_frac)

    compute_mb = 280.0 + (120.0 if int(ctx) >= 32768 else 0.0) + (60.0 * max(0, int(parallel) - 1))
    if ws:
        ub = max(32, int(ubatch or 512))
        if ws.get("n_vocab"):
            compute_mb += ws["n_vocab"] * ub * 4 / MB          # f32 logits for one ubatch
        if not no_kv_offload and eff_ngl > 0:
            compute_mb += max(512, int(ctx)) * ub * 2 / MB      # f16 KQ mask over the context
        compute_mb += staging_mb
    total_vram_mb = round(weights_vram_mb + mm_mb + kv_vram_mb + (compute_mb if eff_ngl > 0 else 0))
    total_ram_mb = round(weights_ram_mb + kv_ram_mb + 250.0)

    # Compare against available device memory
    if vit is None:
        vit = vitals()
    igpu = preset.startswith("igpu")
    reserve_mb = int(CFG.get("vram_reserve_mb", 512) or 512)
    bud = None
    if igpu:
        _, free_mib = igpu_device()
        budget_mb = free_mib or int(vit.get("mem", {}).get("total_gb", 16) * 1024 * 0.6)
        device_label = "Integrated GPU"
    elif "gpu" in vit and vit["gpu"].get("total_mb"):
        g = vit["gpu"]
        device_label = g.get("name", "dGPU VRAM")
        measurable = isinstance(g.get("procs"), list) or g.get("source") == "amdgpu-sysfs"
        if measurable:
            if own_pids is None:
                own_pids = set() if srv_running is False else _own_engine_pids()
            if g.get("source") == "amdgpu-sysfs":
                g = {**g, "own_vram_mb": _own_amd_vram_mb(set(own_pids)) if own_pids else 0}
            bud = vram_budget.compute_budget(g, own_pids, reclaim_pids, reserve_mb)
        if bud:
            budget_mb = bud["budget_mb"]
        else:
            # Nothing attributable: our own managed server's VRAM is reclaimable on reload,
            # and anything else is assumed to be at most 1 GB.
            if srv_running is None:
                srv_running = any(x.status().get("running") for x in (MGR, SMGR, KMGR))
            used_other = 0 if srv_running else min(g.get("used_mb", 0), 1024)
            budget_mb = max(0, g["total_mb"] - used_other)
    else:
        budget_mb = int(vit.get("mem", {}).get("total_gb", 16) * 1024 * 0.75)
        device_label = "Unified / System RAM"

    usable_mb = bud["usable_mb"] if bud else max(512, budget_mb - reserve_mb)
    ratio = total_vram_mb / usable_mb if usable_mb > 0 else 99.0
    if ratio <= 0.85:
        status, badge = "fit", "Comfortably fits"
    elif ratio <= 1.0:
        status, badge = "tight", "Tight fit"
    else:
        status, badge = "overflow", "Exceeds memory"

    return {
        "weights_vram_mb": round(weights_vram_mb + mm_mb),
        "kv_vram_mb": round(kv_vram_mb),
        "kv_total_mb": round(kv_total_mb),
        "kv_ram_mb": round(kv_ram_mb),
        "kv_offloaded": not no_kv_offload,
        "compute_vram_mb": round(compute_mb if eff_ngl > 0 else 0),
        "compute_mb": round(compute_mb if eff_ngl > 0 else 0),
        "expert_staging_mb": round(staging_mb),
        "cpu_expert_layers": cpu_expert_layers,
        "weights_source": "gguf tensor table" if ws else "file size",
        "total_vram_mb": total_vram_mb,
        "vram_used_mb": total_vram_mb,
        "total_ram_mb": total_ram_mb,
        "ram_offload_mb": total_ram_mb,
        "budget_mb": round(budget_mb),
        "usable_mb": round(usable_mb),
        "device": device_label,
        "budget_source": device_label,
        "vram_budget": bud,
        "budget_breakdown": bud["text"] if bud else None,
        # Same denominator as `status`/`badge` above: the reserve is what the verdict is
        # measured against, so a "Tight fit" badge can't sit next to a smaller percentage.
        "pct": min(999, round(100 * total_vram_mb / max(1, usable_mb))),
        "status": status,
        "badge": badge,
        "label": badge,
        "preset_resolved": preset,
        "eff_ngl": eff_ngl,
        "blocks": blocks,
    }

_igpu_cache = {"checked": 0.0, "tag": None, "free": 0}

def igpu_device(refresh=False):
    """Resolve the 780M iGPU's Vulkan device tag + free MiB via llama-server --list-devices."""
    now = time.time()
    if not refresh and _igpu_cache["tag"] and now - _igpu_cache["checked"] < 30:
        return _igpu_cache["tag"], _igpu_cache["free"]
    tag, free = None, 0
    try:
        out = subprocess.run([CFG["server_binary"], "--list-devices"],
                             capture_output=True, text=True, timeout=20).stdout
        for ln in out.splitlines():
            m = re.match(r"\s*(Vulkan\d+):", ln)
            if not m:
                continue
            mi = re.search(r"\((\d+) MiB, (\d+) MiB free\)", ln)
            if ("780M" in ln or "PHOENIX" in ln.upper()) and mi:
                tag, free = m.group(1), int(mi.group(2))
                break
    except Exception:
        pass
    _igpu_cache.update(checked=now, tag=tag, free=free)
    return tag, free
