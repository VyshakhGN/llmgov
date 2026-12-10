from __future__ import annotations

import httpx

from ..schemas import Action, RiskCategory, RoutingDecision
from .prompts import (
    OPTION_B_EXAMPLE_1,
    OPTION_B_EXAMPLE_2,
    OPTION_B_EXAMPLES_INTRO,
    OPTION_B_ROUTING_INSTRUCTIONS,
)

STARTLUX_DEFAULT_URL = "http://127.0.0.1:8090"
STARTLUX_MODEL = "StartLux-Decision-v1.1-4B-Instant"
STARTLUX_PROMPT_VERSION = "startlux-choice-v1"
STARTLUX_CONTROLS = {
    "think_mode": "never",
    "none_check": False,
    "allow_none": False,
}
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


class StartLuxClient(httpx.Client):
    def __init__(self, url: str) -> None:
        super().__init__(base_url=url, timeout=120.0)

    def check_available(self) -> None:
        try:
            self.route(
                "Test case: the retailer has prepared a reply confirming an approved refund."
            )
        except httpx.ConnectError as exc:
            url = self.base_url.copy_with(username=None, password=None)
            raise RuntimeError(
                f"Cannot connect to StartLux at {url}. Start the decision server or set --startlux-url."
            ) from exc
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"StartLux startup check failed: {exc}") from exc

    def route(self, prompt: str) -> tuple[RoutingDecision, dict[str, int]]:
        response = self.post(
            "/v1/systemone",
            json={
                "model": STARTLUX_MODEL,
                "state": prompt,
                "questions": {"route": ROUTE_QUESTION},
                **STARTLUX_CONTROLS,
            },
        )
        response.raise_for_status()
        result = response.json()
        if result["model"] != STARTLUX_MODEL:
            raise ValueError(f"expected {STARTLUX_MODEL}, got {result['model']}")
        answer = result["answers"]["route"]
        decision = RoutingDecision(
            action=Action(answer["choice"]),
            risk_category=RiskCategory.NONE,
            confidence=answer.get("confidence"),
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
