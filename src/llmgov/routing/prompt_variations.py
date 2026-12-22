from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib.resources import files

DEFAULT_VARIATION = "variation-3"
PROMPT_VARIATIONS = ("original", "variation-1", "variation-2", DEFAULT_VARIATION)


@dataclass(frozen=True)
class PromptVariation:
    name: str
    revision: int
    searcher: str
    evaluator: str
    router: str

    @property
    def decision_instructions(self) -> str:
        instructions = self.router.partition("\n\nWorked examples\n")[0]
        instructions = instructions.partition("\n\n## Output\n")[0]
        return instructions.replace("\n\nGive a short justification. Respond with JSON only.", "")


def load_prompt_variation(name: str) -> PromptVariation | None:
    if name == DEFAULT_VARIATION:
        return None
    archived = tomllib.loads(files(__package__).joinpath("archived_prompts.toml").read_text("utf-8"))
    return PromptVariation(name=name, **archived[name])
