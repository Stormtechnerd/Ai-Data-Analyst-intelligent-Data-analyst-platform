"""Thin wrapper around the OpenAI API with friendly error handling.

The key is read from Streamlit secrets / environment variables (see utils.config).
Nothing in this module executes model output; callers only receive text or JSON.
"""
from __future__ import annotations

import json

from utils.config import OPENAI_TIMEOUT_SECONDS, get_openai_api_key, get_openai_base_url, get_openai_model


class AIServiceError(RuntimeError):
    """Raised with a message that is safe to show to the user."""


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or get_openai_api_key()
        self.model = model or get_openai_model()
        self.base_url = get_openai_base_url()
        self._client = None

    @property
    def provider(self) -> str:
        if not self.base_url:
            return "OpenAI"
        return "Google Gemini" if "googleapis" in self.base_url else "OpenAI-compatible API"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.available:
            raise AIServiceError("No API key is configured (OPENAI_API_KEY).")
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise AIServiceError("The 'openai' package is not installed.") from exc
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url,
                                  timeout=OPENAI_TIMEOUT_SECONDS, max_retries=1)
        return self._client

    def _chat(self, messages: list[dict], temperature: float, json_mode: bool, max_tokens: int) -> str:
        import openai

        kwargs = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._get_client().chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise AIServiceError(f"The {self.provider} API key was rejected. Check OPENAI_API_KEY.") from exc
        except openai.RateLimitError as exc:
            body = str(getattr(exc, "body", "") or exc)
            if "insufficient_quota" in body or "credit" in body.lower():
                raise AIServiceError(f"The {self.provider} account has no credits left. Add billing credits "
                                     "to the account, or use another provider's key.") from exc
            raise AIServiceError(f"{self.provider} rate limit or quota reached. Please try again shortly "
                                 "or check your billing settings.") from exc
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise AIServiceError(f"Could not reach the {self.provider} API (network problem or timeout).") from exc
        except openai.NotFoundError as exc:
            raise AIServiceError(f"The model '{self.model}' is not available for this API key. "
                                 "Set OPENAI_MODEL to a model you can access.") from exc
        except openai.InternalServerError as exc:
            raise AIServiceError(f"{self.provider} is temporarily overloaded or unavailable. "
                                 "Please try again in a minute.") from exc
        except openai.APIError as exc:
            raise AIServiceError(f"The {self.provider} API returned an error: {exc.__class__.__name__}.") from exc
        content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise AIServiceError("The AI returned an empty response.")
        return content

    def complete_text(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 700) -> str:
        return self._chat(messages, temperature, json_mode=False, max_tokens=max_tokens).strip()

    def complete_json(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 600) -> dict:
        raw = self._chat(messages, temperature, json_mode=True, max_tokens=max_tokens)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AIServiceError("The AI returned an answer that was not valid JSON.") from exc
        if not isinstance(data, dict):
            raise AIServiceError("The AI returned an unexpected JSON structure.")
        return data
