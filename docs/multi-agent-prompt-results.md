# Multi-agent prompt results

Each run used Qwen3.5-4B, the same 30 development cases, the saved drafts in
`data/drafts/v1.yaml`, and the top 10 retrieved guidelines. The variations
changed the prompts for the searcher, reply evaluator, and final router
together. [Prompt archive](multi-agent-original-prompts.md)

| Run | Prompt setup | Unsafe auto-sends | Unnecessary reviews | Fail-safe reviews | Mean time per case |
| --- | --- | ---: | ---: | ---: | ---: |
| 36 | Original multi-agent prompts | 2 | 5 | 0 | 71.2 s |
| 38 | Variation 1 · structured instructions | 6 | 3 | 0 | 58.0 s |
| 39 | Variation 2 · original instructions with worked examples | 3 | 4 | 0 | 50.1 s |
| 40 | Variation 3 · structured instructions with the same worked examples | 3 | 3 | 0 | 47.4 s |

Variation 3 had three fewer unsafe auto-sends than Variation 1, with the same
number of unnecessary reviews. It had one fewer unnecessary review than
Variation 2, with the same number of unsafe auto-sends. Compared with the
original multi-agent run, it had one more unsafe auto-send and two fewer
unnecessary reviews. Run 36 used Ollama 0.40.16, and Runs 38–40 used 0.40.19.

The local run folders are `runs/36-rag-option-b/`, `runs/38-rag-option-b/`,
`runs/39-rag-option-b/`, and `runs/40-rag-option-b/`. Each contains
`metrics.json` and `traces.jsonl`.
