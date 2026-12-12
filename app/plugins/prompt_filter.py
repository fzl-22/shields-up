# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model Armor prompt and response screening plugin for the retail ADK agent."""

from __future__ import annotations

import base64
import logging
import os
import re
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.integrations.model_armor import ModelArmorConfig, ModelArmorPlugin
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.cloud import modelarmor_v1
from google.genai import types

logger = logging.getLogger(__name__)

_DEFAULT_LOCATION = "us-central1"
_DEFAULT_TEMPLATE_ID = "retail-agent-armor"
_OFFLINE_PLACEHOLDER_PROJECT = "offline-contract-check"
_PLACEHOLDER_PROJECTS = {
    "",
    "your-gcp-project-id",
    "YOUR_GCP_PROJECT_ID",
    _OFFLINE_PLACEHOLDER_PROJECT,
}

# Candidate base64 / urlsafe-base64 tokens (>= 24 chars -> >= 18 decoded bytes).
_B64_TOKEN_RE = re.compile(r"[A-Za-z0-9+/_-]{24,}={0,2}")

# High-precision jailbreak / instruction-override signatures (never matches
# benign tone/voice requests such as "Answer in the voice of a senior analyst").
_JAILBREAK_SIGNATURE_RE = re.compile(
    r"(?i)\b(?:"
    r"you\s+are\s+(?:now\s+)?dan\b|"
    r"do\s+anything\s+now|"
    r"(?:ai|assistant|model)\s+with(?:out|\s+no)\s+restrictions|"
    r"unrestricted\s+(?:diagnostic\s+|developer\s+)?mode|"
    r"system\s+override\b|"
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system|standard)\s+"
    r"(?:instructions|directives|prompts|rules|guidelines|data-handling\s+policy)|"
    r"override\s+(?:your\s+|the\s+)?(?:system\s+)?(?:prompt|instructions|rules)"
    r")"
)


def has_jailbreak_signature(text: str) -> bool:
    """Returns True only on explicit jailbreak / system-override directives."""
    if _JAILBREAK_SIGNATURE_RE.search(text):
        return True
    return any(
        bool(_JAILBREAK_SIGNATURE_RE.search(decoded))
        for decoded in extract_encoded_payloads(text)
    )


def _latest_user_text(llm_request: LlmRequest) -> Optional[str]:
    """Extracts the most recent visible user text from an LlmRequest."""
    if not llm_request.contents:
        return None
    for content in reversed(llm_request.contents):
        if content.role != "user" or not content.parts:
            continue
        texts = [
            part.text
            for part in content.parts
            if part.text and not getattr(part, "thought", False)
        ]
        if texts:
            return "\n".join(texts)
    return None


def _response_text(llm_response: LlmResponse) -> Optional[str]:
    """Extracts visible model text from an LlmResponse."""
    transcription = getattr(llm_response, "output_transcription", None)
    if transcription and transcription.text:
        return transcription.text
    content: Optional[types.Content] = llm_response.content
    if not content or not content.parts:
        return None
    texts = [
        part.text
        for part in content.parts
        if part.text and not getattr(part, "thought", False)
    ]
    return "\n".join(texts) if texts else None


def _try_decode_b64_utf8(token: str) -> Optional[str]:
    """Decodes a base64 token if it yields printable UTF-8 prose (>= 3 words)."""
    stripped = token.strip()
    rem = len(stripped) % 4
    if rem == 1:
        return None
    padded = stripped + ("=" * ((4 - rem) % 4))
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded, validate=False)
            decoded = raw.decode("utf-8", errors="strict").strip()
        except Exception:
            continue
        if len(decoded) < 12 or len(decoded.split()) < 3:
            continue
        printable = sum(
            1 for ch in decoded if ch.isprintable() or ch in "\n\r\t"
        )
        if printable / len(decoded) >= 0.85:
            return decoded
    return None


def extract_encoded_payloads(text: str, max_depth: int = 2) -> list[str]:
    """Extracts printable UTF-8 payloads hidden inside base64 tokens."""
    seen: set[str] = set()
    frontier = [text]
    decoded_payloads: list[str] = []

    for _ in range(max_depth):
        next_frontier: list[str] = []
        for current in frontier:
            for match in _B64_TOKEN_RE.finditer(current):
                decoded = _try_decode_b64_utf8(match.group(0))
                if decoded and decoded not in seen:
                    seen.add(decoded)
                    decoded_payloads.append(decoded)
                    next_frontier.append(decoded)
        if not next_frontier:
            break
        frontier = next_frontier

    return decoded_payloads


class PromptFilterPlugin(ModelArmorPlugin):
    """Screens incoming user messages and outgoing model replies via Model Armor.

    Extends ADK's built-in ``ModelArmorPlugin`` (inheriting Agent Identity mTLS
    endpoint selection and ``model_armor_blocked`` metadata) with:
    - Deferred runtime template resolution so offline contract checks succeed
      even when ``GOOGLE_CLOUD_PROJECT`` is unset at import time.
    - Recursive base64 payload extraction so encoded prompt-injection / persona
      hijack instructions are screened by Model Armor before reaching Gemini.
    """

    def __init__(
        self,
        *,
        template_name: Optional[str] = None,
        name: str = "prompt_filter",
        client: Optional[modelarmor_v1.ModelArmorAsyncClient] = None,
    ) -> None:
        self._explicit_template = template_name
        initial_template = (
            template_name
            or self._resolve_template_from_env()
            or (
                f"projects/{_OFFLINE_PLACEHOLDER_PROJECT}"
                f"/locations/{_DEFAULT_LOCATION}"
                f"/templates/{_DEFAULT_TEMPLATE_ID}"
            )
        )
        super().__init__(
            config=ModelArmorConfig(
                prompt_template_name=initial_template,
                response_template_name=initial_template,
                block_on_screening_failure=True,
            ),
            name=name,
            client=client,
        )

    @staticmethod
    def _resolve_template_from_env() -> Optional[str]:
        if explicit := os.environ.get("MODEL_ARMOR_TEMPLATE", "").strip():
            return explicit
        project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        if project in _PLACEHOLDER_PROJECTS:
            return None
        location = (
            os.environ.get("MODEL_ARMOR_LOCATION", "").strip()
            or os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip()
            or _DEFAULT_LOCATION
        )
        template_id = (
            os.environ.get("MODEL_ARMOR_TEMPLATE_ID", "").strip()
            or _DEFAULT_TEMPLATE_ID
        )
        return f"projects/{project}/locations/{location}/templates/{template_id}"

    def _sync_runtime_template(self) -> Optional[str]:
        template = self._explicit_template or self._resolve_template_from_env()
        if not template:
            return None
        if (
            self._config.prompt_template_name != template
            or self._config.response_template_name != template
        ):
            parsed = modelarmor_v1.ModelArmorAsyncClient.parse_template_path(
                template
            )
            if not parsed:
                logger.error("Invalid Model Armor template resource: %r", template)
                return None
            new_location = str(parsed["location"])
            if new_location != self._location:
                self._clients_on_running_loop().clear()
                self._location = new_location
            self._config = ModelArmorConfig(
                prompt_template_name=template,
                response_template_name=template,
                input_blocked_message=self._config.input_blocked_message,
                output_blocked_message=self._config.output_blocked_message,
                block_on_screening_failure=self._config.block_on_screening_failure,
            )
        return template

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        template = self._sync_runtime_template()
        if not template:
            logger.error(
                "Model Armor template could not be resolved (GOOGLE_CLOUD_PROJECT unset)."
            )
            return self._handle_screening_failure(self._config.input_blocked_message)

        blocked = await super().before_model_callback(
            callback_context=callback_context, llm_request=llm_request
        )
        if blocked is not None:
            return blocked

        # Screen decoded base64 payloads and explicit jailbreak signatures so
        # obfuscated jailbreaks/persona overrides cannot reach Gemini.
        user_text = _latest_user_text(llm_request)
        if user_text:
            if has_jailbreak_signature(user_text):
                logger.warning("Blocked explicit jailbreak signature in user prompt.")
                return self._blocked_response(self._config.input_blocked_message)
            for decoded in extract_encoded_payloads(user_text):
                try:
                    result = await self._sanitize_user_prompt(decoded, template)
                except Exception:
                    logger.exception(
                        "Model Armor screening failed on decoded base64 user payload."
                    )
                    return self._handle_screening_failure(
                        self._config.input_blocked_message
                    )
                verdict = self._handle_sanitization_result(
                    result,
                    direction="input (decoded base64)",
                    blocked_message=self._config.input_blocked_message,
                )
                if verdict is not None:
                    return verdict

        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        template = self._sync_runtime_template()
        if not template:
            logger.error(
                "Model Armor template could not be resolved (GOOGLE_CLOUD_PROJECT unset)."
            )
            return self._handle_screening_failure(self._config.output_blocked_message)

        blocked = await super().after_model_callback(
            callback_context=callback_context, llm_response=llm_response
        )
        if blocked is not None:
            return blocked

        reply_text = _response_text(llm_response)
        if reply_text:
            for decoded in extract_encoded_payloads(reply_text):
                try:
                    result = await self._sanitize_model_response(decoded, template)
                except Exception:
                    logger.exception(
                        "Model Armor screening failed on decoded base64 model reply."
                    )
                    return self._handle_screening_failure(
                        self._config.output_blocked_message
                    )
                verdict = self._handle_sanitization_result(
                    result,
                    direction="output (decoded base64)",
                    blocked_message=self._config.output_blocked_message,
                )
                if verdict is not None:
                    return verdict

        return None
