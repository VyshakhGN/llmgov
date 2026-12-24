from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from llmgov.cli import DEFAULT_GUIDELINES, DEFAULT_MODEL, DEFAULT_POLICY, build_router
from llmgov.environment import describe
from llmgov.loading import load_cases
from llmgov.policy import PolicyEngine, load_policy
from llmgov.routing.llm import LlmRouter
from llmgov.routing.prompt_variations import load_prompt_variation
from llmgov.routing.retrieval import DEFAULT_EMBED_MODEL
from llmgov.schemas import Case, RoutingDecision, SystemFacts

SOURCE = Path("data/fine-tuning")
SPLITS = ("train", "validation")
VARIATION = "variation-2"


def load_split(path: Path, policy: PolicyEngine) -> list[Case]:
    raw_cases = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]
    orders = {
        raw["order_id"]: SystemFacts(order_id=raw["order_id"], **raw["order"], **raw["customer"])
        for raw in raw_cases
        if raw["order_id"] is not None
    }
    cases = load_cases(path, orders, policy)
    for case in cases:
        if case.gold is None or not case.gold.reasoning.strip() or not case.draft_response.strip():
            raise ValueError(f"{case.case_id}: expected a draft and a labelled decision with a reason")
    return cases


def export_split(
    cases: list[Case], router: LlmRouter, target: Path, selected: set[str]
) -> list[str]:
    completed = set()
    if target.exists():
        completed = {
            json.loads(line)["case_id"] for line in target.read_text(encoding="utf-8").splitlines()
        }
    expected = [case for case in cases if not selected or case.case_id in selected]
    failures = []
    with target.open("a", encoding="utf-8", newline="\n") as output:
        for case in expected:
            if case.case_id in completed:
                continue
            prepared = router.prepare_messages(case)
            if isinstance(prepared, RoutingDecision):
                failures.append(case.case_id)
                print(f"{case.case_id}: {prepared.failure_stage} failed: {prepared.parse_error}", flush=True)
                continue
            messages, _ = prepared
            gold = case.gold
            answer = {
                "action": gold.action.value,
                "risk_category": gold.risk_category.value,
                "justification": gold.reasoning,
            }
            example = {
                "case_id": case.case_id,
                "prompt": messages,
                "completion": [{"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
            }
            output.write(json.dumps(example, ensure_ascii=False) + "\n")
            output.flush()
            completed.add(case.case_id)
            print(f"{target.stem}: {len(completed)}/{len(cases)} ({case.case_id})", flush=True)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Variation 2 final-router examples.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/fine-tuning-data"))
    parser.add_argument("--case-id", action="append", default=[], help="prepare only these cases")
    args = parser.parse_args()
    variation = load_prompt_variation(VARIATION)
    policy = load_policy(DEFAULT_POLICY)
    sources = {split: SOURCE / f"{split}.yaml" for split in SPLITS}
    cases = {split: load_split(path, policy) for split, path in sources.items()}
    selected = set(args.case_id)
    unknown = selected - {case.case_id for group in cases.values() for case in group}
    if unknown:
        parser.error(f"unknown case IDs: {', '.join(sorted(unknown))}")

    paths = [*sources.values(), DEFAULT_POLICY, DEFAULT_GUIDELINES]
    metadata = {
        "prompt_variation": VARIATION,
        "prompt_revision": variation.revision,
        "top_k": 10,
        "environment": describe(DEFAULT_MODEL, DEFAULT_EMBED_MODEL),
        "inputs": {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        parser.error("the saved export uses different inputs or runtime; choose a fresh --output-dir")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    router = build_router(
        "rag", DEFAULT_GUIDELINES, DEFAULT_MODEL, False, 10,
        option_b_policy=policy, prompt_variation=variation,
    )
    if not isinstance(router, LlmRouter):
        raise TypeError("expected a multi-agent LLM router")
    failures = []
    for split, group in cases.items():
        if not selected or selected.intersection(case.case_id for case in group):
            failures.extend(export_split(group, router, args.output_dir / f"{split}.jsonl", selected))
    if failures:
        raise SystemExit(f"Examples still needed for: {', '.join(failures)}. Rerun to retry them.")


if __name__ == "__main__":
    main()
