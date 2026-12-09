"""Private coding eval: EVAL and the /api/eval routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
from pathlib import Path

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

import router_mode
from eval_bench import EvalBench, EvalError

from ..routing import RouteTable
from ..config import APP_DIR, CFG
from ..engines.llama import MGR
from ..engines.targets import _chat_target, _current_llm
from ..routes.agent import OPT_AGENT

router = RouteTable()

# ---------------------------------------------------------------- private coding eval

def _eval_chat(messages, max_tokens=4096):
    """One non-streaming completion from whichever engine is serving.

    The eval loop needs whole replies (file blocks), not token deltas, and it wants the
    engine's real refusal/truncation behaviour rather than a stream that silently ends.
    """
    tgt = _chat_target()
    if not tgt:
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    port, key = tgt
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    MGR.touch()
    rmodel = router_mode.model_for(port)
    with httpx.Client(timeout=httpx.Timeout(60.0, read=1800.0)) as c:
        r = c.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=headers,
                   json={"messages": messages, "max_tokens": int(max_tokens),
                         "temperature": 0.2, "stream": False,
                         **({"model": rmodel} if rmodel else {})})
        r.raise_for_status()
        j = r.json()
    return ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

EVAL = EvalBench(
    tasks_path=Path(CFG.get("eval_tasks") or (APP_DIR / "evals/tasks.json")),
    work_dir=APP_DIR / "evals/work",
    results_path=APP_DIR / "evals/results.json",
    chat=_eval_chat,
    max_turns=int(CFG.get("eval_max_turns") or 4),
    verifier_timeout=int(CFG.get("eval_verifier_timeout") or 900),
    log=lambda m: MGR.logbuf.append(f"[eval] {m}"),
)

@router.get("/api/eval/tasks")
def api_eval_tasks():
    try:
        tasks = EVAL.tasks()
    except EvalError as e:
        raise HTTPException(400, str(e))
    return {"tasks": tasks, "results": EVAL.results()[:50], "progress": EVAL.progress(),
            "manifest": str(EVAL.tasks_path)}

class EvalRunBody(BaseModel):
    task_id: str
    max_tokens: int = 4096

@router.post("/api/eval/run")
def api_eval_run(b: EvalRunBody):
    if EVAL.progress().get("running"):
        raise HTTPException(409, "an eval run is already in progress")
    if OPT_AGENT.thermal_lockout:
        raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
    if b.task_id not in {t["id"] for t in EVAL.tasks()}:
        raise HTTPException(404, f"unknown task: {b.task_id}")
    if not _chat_target():
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    cur = _current_llm()
    model = cur[0] if cur else "model"
    try:
        EVAL.start(b.task_id, model, b.max_tokens)    # lock check + thread start are atomic
    except EvalError as e:
        raise HTTPException(409, str(e))
    return {"started": True, "task": b.task_id, "model": model}

@router.post("/api/eval/cancel")
def api_eval_cancel():
    """Stop the running eval: kills the verifier process group; the run resets its workspace."""
    if not EVAL.cancel():
        return {"ok": False, "cancel_requested": False, "detail": "no eval run in progress"}
    return {"ok": True, "cancel_requested": True}

@router.get("/api/eval/status")
def api_eval_status():
    return EVAL.progress()

@router.get("/api/eval/results")
def api_eval_results():
    return EVAL.results()

@router.delete("/api/eval/results")
def api_eval_results_clear():
    EVAL.clear_results()
    return {"cleared": True}
