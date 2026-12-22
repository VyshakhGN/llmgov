from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..routing.decision import DecisionClient
from ..schemas import TraceRecord
from .metrics import Metrics, score
from .runner import new_run_id, read_traces, write_traces


def replay_router(
    traces_path: Path, router_model: str, decision_url: str | None, runs_dir: Path
) -> None:
    original = read_traces(traces_path)
    _print_counts("Saved Qwen decisions", score(original))
    if decision_url is None:
        return

    for trace in original:
        if trace.architecture != "option-b" or not trace.stages.router_prompt.strip():
            raise ValueError(
                f"{trace.case_id}: expected a saved multi-agent router input"
            )

    run_id = new_run_id(f"rag-{router_model}-replay", runs_dir)
    with DecisionClient(decision_url, backend=router_model) as client:
        client.check_available()
        replayed = [_route_saved_input(trace, run_id, client) for trace in original]

    metrics = score(replayed)
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    write_traces(replayed, out / "traces.jsonl")
    (out / "metrics.json").write_text(
        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
    )
    _print_counts(f"{client.label} decisions", metrics)
    print(f"\nwritten to {out}")


def _route_saved_input(
    source: TraceRecord, run_id: str, client: DecisionClient
) -> TraceRecord:
    started = time.perf_counter()
    try:
        decision, usage = client.route(source.stages.router_prompt)
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{source.case_id}: {client.label} request failed ({exc})"
        ) from exc
    decision.retrieved_guidelines = source.decision.retrieved_guidelines

    return source.model_copy(
        update={
            "trace_id": str(uuid.uuid4()),
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc),
            "model_name": client.model_name,
            "model_params": {
                **client.model_params,
                "source_run_id": source.run_id,
                "source_prompt_version": source.prompt_version,
            },
            "environment": {},
            "prompt_version": client.prompt_version,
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
