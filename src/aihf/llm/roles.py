"""Build the quick and the deep model of an experiment, each with its own settings.

The experiment yaml says which of the model's modes each role uses, e.g. for Qwen3.8:

    quick_settings: {mode: no_think}                     # analysts, researchers, trader, risk
    deep_settings: {mode: think, max_tokens: 16384}      # Research Manager, Portfolio Manager

and the model yaml says what a mode means (the model card's settings, sent with every request).
Without settings (E1, Llama) both models send plain requests, exactly as before.

Not exported from aihf.llm on purpose: this module reads aihf.config, which imports the agents,
which import aihf.llm. Import it as `from aihf.llm.roles import make_role_models`.
"""

from typing import Any

from aihf.config import ExperimentConfig, ModelConfig, RoleSettings
from aihf.llm.client import AihfChatOpenAI, make_chat_model


def role_request(experiment: ExperimentConfig, model: ModelConfig, settings: RoleSettings) -> dict:
    """The extra request body of one role: its mode's settings, minus the temperature when the
    experiment sets one itself (e.g. the temperature-0 reference run: 0 must win)."""
    body = dict(model.modes[settings.mode]) if settings.mode else {}
    if experiment.temperature is not None:
        body.pop("temperature", None)
    return body


def make_role_models(experiment: ExperimentConfig, model: ModelConfig, base_url: str, *,
                     callbacks: list | None = None,
                     http_client: Any = None) -> tuple[AihfChatOpenAI, AihfChatOpenAI]:
    """(quick, deep), ready for the agents. http_client is only for tests."""

    def one(served_name: str, settings: RoleSettings) -> AihfChatOpenAI:
        return make_chat_model(
            base_url, served_name,
            temperature=experiment.temperature,
            max_tokens=settings.max_tokens or experiment.max_tokens,
            extra_body=role_request(experiment, model, settings) or None,
            callbacks=callbacks, http_client=http_client)

    return (one(experiment.quick_model, experiment.quick_settings),
            one(experiment.deep_model, experiment.deep_settings))
