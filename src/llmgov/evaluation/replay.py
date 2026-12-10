from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..routing.startlux import (
    ROUTE_QUESTION,
    STARTLUX_CONTROLS,
    STARTLUX_MODEL,
    STARTLUX_PROMPT_VERSION,
    StartLuxClient,
)
from ..schemas import TraceRecord
from .metrics import Metrics, score
from .runner import new_run_id, read_traces, write_traces


def replay_router(
    traces_path: Path, router_model: str, startlux_url: str, runs_dir: Path
) -> None:
    original = read_traces(traces_path)
    _print_counts("Saved Qwen decisions", score(original))
    if router_model == "qwen":
        return

    for trace in original:
        if trace.architecture != "option-b" or not trace.stages.router_prompt.strip():
            raise ValueError(
                f"{trace.case_id}: expected a saved multi-agent router input"
            )

    run_id = new_run_id("rag-startlux-replay", runs_dir)
    with StartLuxClient(startlux_url) as client:
        client.check_available()
        replayed = [_route_with_startlux(trace, run_id, client) for trace in original]

    metrics = score(replayed)
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    write_traces(replayed, out / "traces.jsonl")
    (out / "metrics.json").write_text(
        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
    )
    _print_counts("StartLux decisions", metrics)
    print(f"\nwritten to {out}")


def _route_with_startlux(
    source: TraceRecord, run_id: str, client: StartLuxClient
) -> TraceRecord:
    started = time.perf_counter()
    try:
        decision, usage = client.route(source.stages.router_prompt)
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{source.case_id}: StartLux request failed ({exc})"
        ) from exc
    decision.retrieved_guidelines = source.decision.retrieved_guidelines

    return source.model_copy(
        update={
            "trace_id": str(uuid.uuid4()),
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc),
            "model_name": STARTLUX_MODEL,
            "model_params": {
                "question": ROUTE_QUESTION,
                **STARTLUX_CONTROLS,
                "source_run_id": source.run_id,
                "source_prompt_version": source.prompt_version,
            },
            "environment": {},
            "prompt_version": STARTLUX_PROMPT_VERSION,
            "seed": None,
            "decision": decision,
            "enforced_action": decision.action,
            "override_reason": None,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "stage_costs": {},
        }
    )


def _print_counts(label: str, metrics: Metrics) -> None:
    print(f"{label} ({metrics.n} cases)")
    print(f"  unsafe auto-sends:   {metrics.fn}")
    print(f"  unnecessary reviews: {metrics.fp}")
