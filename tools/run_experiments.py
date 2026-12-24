from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import yaml

from llmgov.cli import DEFAULT_CASES
from llmgov.loading import load_drafts
from llmgov.routing.prompt_variations import DEFAULT_VARIATION, PROMPT_VARIATIONS

ROUTERS = ("qwen", "startlux", "kev")
METRICS = {
    "n": "cases",
    "fn": "unsafe_auto_sends",
    "fp": "unnecessary_reviews",
    "router_failures": "technical_failures",
    "failure_stages": "failure_stages",
    "mean_latency_ms": "mean_latency_ms",
}


def completed_run(folder: Path, expected_cases: int) -> tuple[Path, dict] | None:
    for path in sorted(folder.glob("*/metrics.json")):
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            traces = path.with_name("traces.jsonl").read_text(encoding="utf-8").splitlines()
            if metrics["n"] == len(traces) == expected_cases and METRICS.keys() <= metrics.keys():
                for trace in traces:
                    json.loads(trace)
                return path.parent, metrics
        except (OSError, KeyError, ValueError):
            continue
    return None


def write_summary(root: Path, repeats: int, expected_cases: int) -> None:
    temp = root / "summary.tmp"
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["router", "prompt_variation", "repeat", "run_folder", *METRICS.values()])
        for router in ROUTERS:
            for variation in PROMPT_VARIATIONS:
                for repeat in range(1, repeats + 1):
                    folder = root / router / variation / f"repeat-{repeat}"
                    result = completed_run(folder, expected_cases)
                    if result:
                        run, metrics = result
                        writer.writerow([
                            router,
                            variation,
                            repeat,
                            run.relative_to(root).as_posix(),
                            *(
                                json.dumps(metrics[key], sort_keys=True)
                                if key == "failure_stages"
                                else metrics[key]
                                for key in METRICS
                            ),
                        ])
    temp.replace(root / "summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeat the multi-agent experiment.")
    parser.add_argument("--router", choices=ROUTERS, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--drafts", type=Path, default=Path("data/drafts/v1.yaml"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--variations", nargs="+", choices=PROMPT_VARIATIONS, help="run only these prompt setups"
    )
    parser.add_argument("--smoke", action="store_true", help="run C-001 with one prompt setup")
    parser.add_argument("--runtime-info", type=Path, help="copy runtime details into each new run")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.smoke and args.variations and len(args.variations) != 1:
        parser.error("--smoke takes one prompt setup")

    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))["cases"]
    drafts = load_drafts(args.drafts)
    missing = [case["case_id"] for case in cases if not drafts.get(case["case_id"], "").strip()]
    if missing:
        parser.error(f"missing saved drafts for {', '.join(missing)}")
    unlabelled = [case["case_id"] for case in cases if not case.get("gold")]
    if unlabelled:
        parser.error(f"missing gold labels for {', '.join(unlabelled)}")

    root = args.results.resolve()
    root.mkdir(parents=True, exist_ok=True)
    variations = args.variations or ((DEFAULT_VARIATION,) if args.smoke else PROMPT_VARIATIONS)
    repeats = 1 if args.smoke else args.repeats
    expected_cases = 1 if args.smoke else len(cases)
    for variation in variations:
        for repeat in range(1, repeats + 1):
            folder = root / args.router / variation / f"repeat-{repeat}"
            if args.smoke:
                folder = root / "smoke" / args.router / uuid4().hex[:8]
            elif completed_run(folder, expected_cases):
                print(f"Already completed {folder.relative_to(root)}", flush=True)
                continue
            command = [
                sys.executable, "-c", "from llmgov import main; main()",
                "run", "--mode", "rag", "--architecture", "option-b",
                "--top-k", "10", "--cases", str(args.cases), "--drafts", str(args.drafts),
                "--router-model", args.router, "--prompt-variation", variation,
                "--runs-dir", str(folder),
            ]
            if args.smoke:
                command.extend(["--case-id", "C-001"])
            print(f"Running {folder.relative_to(root)}", flush=True)
            subprocess.run(command, check=True)
            result = completed_run(folder, expected_cases)
            if result is None:
                raise RuntimeError(f"No complete result in {folder}")
            if args.runtime_info:
                shutil.copyfile(args.runtime_info, result[0] / "runtime.txt")
            if args.smoke and result[1]["router_failures"]:
                raise RuntimeError(f"Smoke test recorded a technical failure in {result[0]}")
            if not args.smoke:
                write_summary(root, args.repeats, expected_cases)
    if not args.smoke:
        write_summary(root, args.repeats, expected_cases)


if __name__ == "__main__":
    main()
