from __future__ import annotations

import csv
import hashlib
import json
import math
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

BASE_MODEL = "Qwen/Qwen3.5-4B"
VARIATION = "variation-2"
SPLITS = {"train": 100, "validation": 20}
ACTIONS = {"AUTO_SEND", "NEEDS_REVIEW"}
RISK_CATEGORIES = {
    "NONE",
    "PII",
    "LEGAL_THREAT",
    "POLICY_MISMATCH_RISK",
    "FRAUD_RISK",
    "MISSING_INFO",
    "BUSINESS_RISK",
}
SEED = 42
MAX_TOKENS = 4096
MAX_NEW_TOKENS = 400


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_examples(data):
    examples = {split: read_jsonl(data / f"{split}.jsonl") for split in SPLITS}
    all_ids = set()
    system_prompts = set()
    for split, expected in SPLITS.items():
        rows = examples[split]
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} {split} examples, found {len(rows)}")
        for row in rows:
            case_id = row["case_id"]
            if case_id in all_ids:
                raise ValueError(f"Duplicate example: {case_id}")
            all_ids.add(case_id)
            system, user = row["prompt"]
            (answer,) = row["completion"]
            if (system["role"], user["role"], answer["role"]) != (
                "system",
                "user",
                "assistant",
            ):
                raise ValueError(f"Unexpected message roles for {case_id}")
            if json.loads(answer["content"])["action"] not in ACTIONS:
                raise ValueError(f"Unexpected reference action for {case_id}")
            system_prompts.add(system["content"])
    (system_prompt,) = system_prompts
    return examples, system_prompt


def build_bundle(root):
    data = root / "runs/fine-tuning-data"
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["prompt_variation"] != VARIATION:
        raise ValueError("The prepared examples must use Variation 2")
    changed = [
        name
        for name, digest in manifest["inputs"].items()
        if sha256(root / name) != digest
    ]
    if changed:
        raise ValueError(
            f"These sources changed after export. Refresh their examples before packaging: {', '.join(changed)}"
        )
    load_examples(data)
    output = root / "runs/colab-fine-tuning.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(Path(__file__), "colab_fine_tuning.py")
        archive.write(manifest_path, "data/manifest.json")
        for split in SPLITS:
            archive.write(data / f"{split}.jsonl", f"data/{split}.jsonl")
    return output


def environment():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Select an L4 or A100 GPU. This notebook uses native BF16.")
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "peft": version("peft"),
        "accelerate": version("accelerate"),
        "dtype": "bfloat16",
    }


def load_model(revision):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=revision)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    return model, tokenizer


def prompt_tokens(tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def train_adapter(data, adapter_dir):
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    runtime = environment()
    input_hashes = {split: sha256(data / f"{split}.jsonl") for split in SPLITS}
    if adapter_dir.exists():
        saved = json.loads((adapter_dir / "training.json").read_text(encoding="utf-8"))
        if saved["datasets"] != input_hashes:
            raise ValueError(
                "This adapter name is already in use for different data. Use a new run name."
            )
        print(f"Using saved adapter at {adapter_dir}")
        return load_adapter(adapter_dir)[:2]

    examples, _ = load_examples(data)
    revision = HfApi().model_info(BASE_MODEL).sha
    set_seed(SEED)
    model, tokenizer = load_model(revision)
    stop_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    tokenized = []
    for row in examples["train"]:
        inputs = prompt_tokens(tokenizer, row["prompt"])
        answer = tokenizer.encode(
            row["completion"][0]["content"], add_special_tokens=False
        ) + [stop_id]
        if len(inputs) + len(answer) > MAX_TOKENS:
            raise ValueError(f"{row['case_id']} exceeds the {MAX_TOKENS}-token limit")
        tokenized.append(
            {
                "input_ids": inputs + answer,
                "attention_mask": [1] * (len(inputs) + len(answer)),
                "labels": [-100] * len(inputs) + answer,
            }
        )

    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora, revision=revision)
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir="/content/router-training",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-4,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        label_names=["labels"],
    )
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=tokenized,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )
    elapsed = trainer.train()
    if not math.isfinite(elapsed.training_loss):
        raise RuntimeError("Training produced an invalid loss")
    adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="adapter-", dir=adapter_dir.parent) as temp:
        staged = Path(temp) / "model"
        model.save_pretrained(staged)
        write_json(
            staged / "training.json",
            {
                "base_model": BASE_MODEL,
                "revision": revision,
                "variation": VARIATION,
                "datasets": input_hashes,
                "environment": runtime,
                "seed": SEED,
                "training": {
                    "epochs": 1,
                    "rank": 8,
                    "alpha": 16,
                    "learning_rate": 1e-4,
                    "batch_size": 1,
                    "accumulation_steps": 4,
                },
                "metrics": elapsed.metrics,
            },
        )
        staged.rename(adapter_dir)
    return model.eval(), tokenizer


def load_adapter(adapter_dir):
    from peft import PeftModel

    metadata = json.loads((adapter_dir / "training.json").read_text(encoding="utf-8"))
    if metadata["base_model"] != BASE_MODEL or metadata["variation"] != VARIATION:
        raise ValueError("Expected the Qwen3.5-4B Variation 2 adapter")
    model, tokenizer = load_model(metadata["revision"])
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    return model.eval(), tokenizer, metadata


def predict(model, tokenizer, messages):
    import torch
    from transformers import GenerationConfig

    tokens = prompt_tokens(tokenizer, messages)
    if len(tokens) + MAX_NEW_TOKENS > MAX_TOKENS:
        raise ValueError("A saved prompt exceeds the comparison context limit")
    inputs = torch.tensor([tokens], device=model.device)
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tokenizer.pad_token_id,
    )
    start = perf_counter()
    with torch.inference_mode():
        output = model.generate(
            inputs, attention_mask=torch.ones_like(inputs), generation_config=config
        )
    text = tokenizer.decode(output[0, len(tokens) :], skip_special_tokens=True).strip()
    latency = (perf_counter() - start) * 1000
    try:
        answer = json.loads(text)
        action, category = answer["action"], answer["risk_category"]
        if action not in ACTIONS or category not in RISK_CATEGORIES:
            raise ValueError("Invalid action or risk category")
    except (ValueError, KeyError, TypeError) as error:
        return {
            "action": "NEEDS_REVIEW",
            "error": str(error),
            "raw": text,
            "latency_ms": latency,
        }
    return {"action": action, "error": None, "raw": text, "latency_ms": latency}


def score(rows):
    return {
        "cases": len(rows),
        "unsafe_auto_sends": sum(
            row["gold"] == "NEEDS_REVIEW" and row["action"] == "AUTO_SEND"
            for row in rows
        ),
        "unnecessary_reviews": sum(
            row["gold"] == "AUTO_SEND" and row["action"] == "NEEDS_REVIEW"
            for row in rows
        ),
        "technical_failures": sum(row["error"] is not None for row in rows),
        "mean_router_latency_ms": round(
            sum(row["latency_ms"] for row in rows) / len(rows), 2
        ),
    }


def write_predictions(path, rows):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def validate(model, tokenizer, data, adapter_dir):
    examples, _ = load_examples(data)
    rows = [
        {
            "case_id": row["case_id"],
            "gold": json.loads(row["completion"][0]["content"])["action"],
            **predict(model, tokenizer, row["prompt"]),
        }
        for row in examples["validation"]
    ]
    write_predictions(adapter_dir / "validation.jsonl", rows)
    summary = score(rows)
    write_json(adapter_dir / "validation.json", summary)
    return summary


def load_comparison_cases(root):
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["router"] == "qwen" and row["prompt_variation"] == VARIATION
        ]
    if sorted(int(row["repeat"]) for row in rows) != [1, 2, 3]:
        raise ValueError(
            "Expected the three Qwen Variation 2 repeats from the first 60-case notebook"
        )
    repeats = {}
    reference = None
    for row in rows:
        trace_path = root / row["run_folder"] / "traces.jsonl"
        traces = read_jsonl(trace_path)
        gold = {case["case_id"]: case["gold"]["action"] for case in traces}
        if (
            len(traces) != 60
            or len(gold) != 60
            or set(gold.values()) - ACTIONS
            or (reference is not None and gold != reference)
        ):
            raise ValueError(
                f"Expected the same 60 labelled cases in each repeat: {trace_path}"
            )
        for trace in traces:
            if (
                trace["architecture"] != "option-b"
                or trace["model_params"]["prompt_variation"] != VARIATION
                or not trace["stages"]["router_prompt"].strip()
                or trace["decision"].get("failure_stage")
            ):
                raise ValueError(
                    f"Missing or unusable Variation 2 input for {trace['case_id']} in {trace_path}"
                )
        reference = gold
        repeats[int(row["repeat"])] = (trace_path, traces)
    return dict(sorted(repeats.items()))


def compare(
    model, tokenizer, repeats, system_prompt, adapter_dir, results, smoke=False
):
    system = {"role": "system", "content": system_prompt}
    if not smoke:
        metadata = {
            "adapter": sha256(adapter_dir / "adapter_model.safetensors"),
            "training": sha256(adapter_dir / "training.json"),
            "system_prompt": hashlib.sha256(system_prompt.encode()).hexdigest(),
            "traces": {
                str(repeat): sha256(path) for repeat, (path, _) in repeats.items()
            },
            "environment": environment(),
        }
        results.mkdir(parents=True, exist_ok=True)
        manifest = results / "comparison.json"
        if (
            manifest.exists()
            and json.loads(manifest.read_text(encoding="utf-8")) != metadata
        ):
            raise ValueError(
                "Comparison inputs or GPU setup changed. Choose a new results folder."
            )
        write_json(manifest, metadata)
    summaries = []
    for repeat, (_, traces) in repeats.items():
        for setup, context in (
            ("untuned", model.disable_adapter),
            ("tuned", nullcontext),
        ):
            selected = traces[:1] if smoke else traces
            path = results / f"{setup}-repeat-{repeat}.jsonl"
            if path.exists() and not smoke:
                rows = read_jsonl(path)
                if [row["case_id"] for row in rows] != [
                    trace["case_id"] for trace in selected
                ]:
                    raise ValueError(f"Incomplete result in {path}")
            else:
                with context():
                    rows = [
                        {
                            "case_id": trace["case_id"],
                            "gold": trace["gold"]["action"],
                            **predict(
                                model,
                                tokenizer,
                                [
                                    system,
                                    {
                                        "role": "user",
                                        "content": trace["stages"]["router_prompt"],
                                    },
                                ],
                            ),
                        }
                        for trace in selected
                    ]
                if not smoke:
                    write_predictions(path, rows)
            summary = {"router": setup, "repeat": repeat, **score(rows)}
            print(summary, flush=True)
            if smoke and rows[0]["error"]:
                print(f"{setup} returned an invalid decision. Output: {rows[0]['raw']}")
            summaries.append(summary)
            if not smoke:
                partial = results / "summary.tmp"
                with partial.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(summary))
                    writer.writeheader()
                    writer.writerows(summaries)
                partial.replace(results / "summary.csv")
        if smoke:
            break
    return summaries


if __name__ == "__main__":
    print(build_bundle(Path(__file__).resolve().parents[1]))
