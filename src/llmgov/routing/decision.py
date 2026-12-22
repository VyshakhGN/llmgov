from __future__ import annotations

import httpx

from ..schemas import Action, RiskCategory, RoutingDecision
from .prompt_variations import PromptVariation
from .prompts import (
    OPTION_B_EXAMPLE_1,
    OPTION_B_EXAMPLE_2,
    OPTION_B_EXAMPLES_INTRO,
    OPTION_B_ROUTING_INSTRUCTIONS,
)

STARTLUX_DEFAULT_URL = "http://127.0.0.1:8090"
STARTLUX_MODEL = "StartLux-Decision-v1.1-4B-Instant"
STARTLUX_CONTROLS = {
    "think_mode": "never",
    "none_check": False,
    "allow_none": False,
}
KEV_DEFAULT_URL = "http://127.0.0.1:8082"
KEV_MODEL = "Kev-0.8B"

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


class DecisionClient(httpx.Client):
    def __init__(
        self, url: str, *, backend: str, prompt_variation: PromptVariation | None = None
    ) -> None:
        super().__init__(base_url=url, timeout=120.0)
        self.backend = backend
        self.label = "StartLux" if backend == "startlux" else "Kev"
        self.model_name = STARTLUX_MODEL if backend == "startlux" else KEV_MODEL
        self.prompt_version = f"{backend}-choice-v1"
        self.controls = STARTLUX_CONTROLS if backend == "startlux" else {}
        self.question = ROUTE_QUESTION
        if prompt_variation is not None:
            instructions = prompt_variation.decision_instructions
            if prompt_variation.name == "variation-2":
                examples = ROUTE_QUESTION["instructions"].partition("\n\nWorked examples")[2]
                instructions += "\n\nWorked examples" + examples
            self.question = {**ROUTE_QUESTION, "instructions": instructions}
            self.prompt_version += f"-{prompt_variation.name}"
        self.model_params = {"question": self.question, **self.controls}

    def check_available(self) -> None:
        try:
            self.route(
                "Test case: the retailer has prepared a reply confirming an approved refund."
            )
        except httpx.ConnectError as exc:
            url = self.base_url.copy_with(username=None, password=None)
            raise RuntimeError(
                f"Cannot connect to {self.label} at {url}. "
                f"Start the decision server or set --{self.backend}-url."
            ) from exc
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{self.label} startup check failed: {exc}") from exc

    def route(self, prompt: str) -> tuple[RoutingDecision, dict[str, int]]:
        request = {
            "state": prompt,
            "questions": {"route": self.question},
            **self.controls,
        }
        if self.backend == "startlux":
            request["model"] = STARTLUX_MODEL
        response = self.post("/v1/systemone", json=request)
        response.raise_for_status()
        result = response.json()
        model = result["model"]
        if not isinstance(model, str):
            raise ValueError("Decision server returned an invalid model name")
        if self.backend == "startlux":
            if model != STARTLUX_MODEL:
                raise ValueError(f"expected {STARTLUX_MODEL}, got {model}")
        else:
            model = model.replace("\\", "/").rsplit("/", 1)[-1]
            if not model.casefold().startswith(KEV_MODEL.casefold()):
                raise ValueError(f"expected {KEV_MODEL}, got {model}")
            self.model_name = model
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
