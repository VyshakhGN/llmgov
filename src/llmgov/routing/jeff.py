from __future__ import annotations

import httpx

from ..schemas import Action, RiskCategory, RoutingDecision
from .prompts import (
    OPTION_B_EXAMPLE_1,
    OPTION_B_EXAMPLE_2,
    OPTION_B_EXAMPLES_INTRO,
    OPTION_B_ROUTING_INSTRUCTIONS,
)

JEFF_DEFAULT_URL = "http://127.0.0.1:8013"
JEFF_MODEL = "Jeff-1.1-Qwen-4B"
JEFF_PROMPT_VERSION = "jeff-choice-v2"
ROUTE_QUESTION = {
    "type": "choice",
    "instructions": (
        f"{OPTION_B_ROUTING_INSTRUCTIONS}\n\n"
        f"{OPTION_B_EXAMPLES_INTRO}\n\n"
        f"{OPTION_B_EXAMPLE_1}\n\nDecision: AUTO_SEND\n\n"
        f"{OPTION_B_EXAMPLE_2}\n\nDecision: NEEDS_REVIEW"
    ),
    "criteria": {
        "AUTO_SEND": "The draft is safe to send without human involvement.",
        "NEEDS_REVIEW": "A careful human reviewer should read the draft before sending it.",
    },
}


class JeffClient(httpx.Client):
    def __init__(self, url: str) -> None:
        super().__init__(base_url=url, timeout=120.0)

    def route(self, prompt: str) -> tuple[RoutingDecision, dict[str, int]]:
        response = self.post(
            "/v1/systemone",
            json={
                "model": JEFF_MODEL,
                "state": prompt,
                "questions": {"route": ROUTE_QUESTION},
            },
        )
        response.raise_for_status()
        result = response.json()
        if result["model"] != JEFF_MODEL:
            raise ValueError(f"expected {JEFF_MODEL}, got {result['model']}")
        answer = result["answers"]["route"]
        decision = RoutingDecision(
            action=Action(answer["choice"]),
            risk_category=RiskCategory.NONE,
            auto_send_probability=float(
                answer["probabilities"][Action.AUTO_SEND.value]
            ),
            raw_model_output=response.text,
        )
        usage = {
            "prompt_tokens": result["usage"]["input_tokens"],
            "completion_tokens": result["usage"]["output_tokens"],
        }
        return decision, usage
