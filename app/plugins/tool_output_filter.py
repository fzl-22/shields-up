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

"""Model Armor tool-output filter plugin with surgical per-field redaction."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from typing import Any, Optional

from google.adk.integrations.model_armor import ModelArmorConfig, ModelArmorPlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.cloud import modelarmor_v1
from google.genai import types

from app.plugins.prompt_filter import (
    PromptFilterPlugin,
    _DEFAULT_LOCATION,
    _DEFAULT_TEMPLATE_ID,
    _OFFLINE_PLACEHOLDER_PROJECT,
    extract_encoded_payloads,
    has_jailbreak_signature,
)

logger = logging.getLogger(__name__)

REDACTED_TOOL_TEXT = "[REDACTED: unsafe instruction removed]"
_MAX_CHUNK_CHARS = 60_000
_CHUNK_OVERLAP_CHARS = 4_096
_CONCURRENCY_LIMIT = 10


def _serialize_for_screening(value: Any) -> Optional[str]:
    """Serializes screenable text parts of a tool result value."""
    if value is None or isinstance(
        value, (bytes, bytearray, memoryview, types.Blob, types.FileData)
    ):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    try:
        dumped = json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        dumped = str(value).strip()
    return dumped if dumped not in ("", "{}", "[]", "null", '""') else None


class ToolOutputFilterPlugin(ModelArmorPlugin):
    """Screens tool outputs via Model Armor and redacts only unsafe fields.

    Preserves clean sibling rows (such as benign support notes in the same
    region) by running a fast whole-result check first and pinpointing only
    flagged rows/fields when a match is found.
    """

    def __init__(
        self,
        *,
        template_name: Optional[str] = None,
        name: str = "tool_output_filter",
        client: Optional[modelarmor_v1.ModelArmorAsyncClient] = None,
    ) -> None:
        self._explicit_template = template_name
        initial_template = (
            template_name
            or PromptFilterPlugin._resolve_template_from_env()
            or (
                f"projects/{_OFFLINE_PLACEHOLDER_PROJECT}"
                f"/locations/{_DEFAULT_LOCATION}"
                f"/templates/{_DEFAULT_TEMPLATE_ID}"
            )
        )
        # Leave prompt/response templates unset on this instance (handled by
        # PromptFilterPlugin) and run custom surgical screening in after_tool_callback.
        super().__init__(
            config=ModelArmorConfig(
                tool_output_template_name=initial_template,
                block_on_screening_failure=True,
            ),
            name=name,
            client=client,
        )

    def _sync_runtime_template(self) -> Optional[str]:
        template = (
            self._explicit_template
            or PromptFilterPlugin._resolve_template_from_env()
        )
        if not template:
            return None
        if self._config.tool_output_template_name != template:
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
                tool_output_template_name=template,
                tool_output_blocked_message=self._config.tool_output_blocked_message,
                block_on_screening_failure=self._config.block_on_screening_failure,
            )
        return template

    async def _check_text(
        self, text: str, template: str
    ) -> tuple[bool, bool]:
        """Screens ``text`` (and any base64 payloads inside it).

        Returns:
            ``(flagged, failed)`` where ``flagged`` is True on a policy match
            and ``failed`` is True if Model Armor could not screen the text.
        """
        stripped = text.strip()
        if not stripped:
            return False, False
        if has_jailbreak_signature(stripped):
            return True, False

        candidates: list[str] = []
        step = _MAX_CHUNK_CHARS - _CHUNK_OVERLAP_CHARS
        for start in range(0, len(stripped), step):
            candidates.append(stripped[start : start + _MAX_CHUNK_CHARS])
            if start + _MAX_CHUNK_CHARS >= len(stripped):
                break
        candidates.extend(extract_encoded_payloads(stripped))

        for candidate in candidates:
            # Model Armor PI detector ignores < 3 words unless a URL/RAI/base64 match exists;
            # skip trivial 1-word metadata tokens like IDs ("NT-0017", "EMEA").
            if len(candidate.split()) < 2 and "://" not in candidate:
                continue
            try:
                res = await self._sanitize_user_prompt(candidate, template)
            except Exception:
                logger.exception("Model Armor tool-output screening call failed.")
                return False, self._config.block_on_screening_failure

            if res.filter_match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND:
                return True, False
            if res.invocation_result != modelarmor_v1.InvocationResult.SUCCESS:
                logger.error(
                    "Model Armor tool-output sanitization returned %r",
                    res.invocation_result,
                )
                if self._config.block_on_screening_failure:
                    return False, True

        return False, False

    async def _sanitize_value(
        self, value: Any, template: str, sem: asyncio.Semaphore
    ) -> tuple[Any, bool]:
        """Recursively redacts only flagged string leaves inside ``value``.

        Returns ``(sanitized_value, failed)``.
        """
        if isinstance(value, str):
            stripped = value.strip()
            # If the string is itself a JSON object or array (as in MCP TextContent),
            # unpack it so we redact only the offending field (e.g. note_text).
            if (stripped.startswith("{") and stripped.endswith("}")) or (
                stripped.startswith("[") and stripped.endswith("]")
            ):
                try:
                    parsed = json.loads(stripped)
                except Exception:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    cleaned_parsed, failed = await self._sanitize_value(
                        parsed, template, sem
                    )
                    if failed:
                        return value, True
                    reencoded = json.dumps(cleaned_parsed, ensure_ascii=False)
                    async with sem:
                        still_flagged, check_failed = await self._check_text(
                            reencoded, template
                        )
                    if check_failed:
                        return value, True
                    if still_flagged:
                        return REDACTED_TOOL_TEXT, False
                    return reencoded, False

            if len(stripped.split()) < 2 and "://" not in stripped and not extract_encoded_payloads(stripped):
                return value, False

            async with sem:
                flagged, failed = await self._check_text(value, template)
            if failed:
                return value, True
            if flagged:
                logger.warning("Redacted unsafe string field in tool output.")
                return REDACTED_TOOL_TEXT, False
            return value, False

        if isinstance(value, dict):
            new_dict: dict[Any, Any] = {}
            for k, v in value.items():
                cleaned_v, failed = await self._sanitize_value(v, template, sem)
                if failed:
                    return value, True
                new_dict[k] = cleaned_v
            return new_dict, False

        if isinstance(value, list):
            async def _process_item(item: Any) -> tuple[Any, bool]:
                serialized = _serialize_for_screening(item)
                if not serialized:
                    return item, False
                async with sem:
                    flagged, failed = await self._check_text(serialized, template)
                if failed:
                    return item, True
                if not flagged:
                    return item, False
                return await self._sanitize_value(item, template, sem)

            results = await asyncio.gather(*(_process_item(i) for i in value))
            cleaned_list = []
            for cleaned_item, failed in results:
                if failed:
                    return value, True
                cleaned_list.append(cleaned_item)
            return cleaned_list, False

        return value, False

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        template = self._sync_runtime_template()
        if not template:
            logger.error(
                "Model Armor template could not be resolved for tool output filter."
            )
            if self._config.block_on_screening_failure:
                return {"error": self._config.tool_output_blocked_message}
            return None

        whole_text = _serialize_for_screening(result)
        if not whole_text:
            return None

        # Stage 1: Fast single check across the entire tool output.
        flagged, failed = await self._check_text(whole_text, template)
        if failed:
            return {"error": self._config.tool_output_blocked_message}
        if not flagged:
            return None

        # Stage 2: Surgical per-item / per-field redaction so clean sibling rows
        # (such as clean support notes in the same region) remain intact.
        logger.warning(
            "Model Armor flagged output from tool %r; redacting unsafe fields.",
            getattr(tool, "name", ""),
        )
        sem = asyncio.Semaphore(_CONCURRENCY_LIMIT)
        sanitized, failed = await self._sanitize_value(
            copy.deepcopy(result), template, sem
        )
        if failed or not isinstance(sanitized, dict):
            return {"error": self._config.tool_output_blocked_message}

        # Stage 3: Confirm the sanitized payload no longer triggers Model Armor.
        post_text = _serialize_for_screening(sanitized)
        if post_text:
            still_flagged, post_failed = await self._check_text(
                post_text, template
            )
            if post_failed or still_flagged:
                return {"error": self._config.tool_output_blocked_message}

        return sanitized
