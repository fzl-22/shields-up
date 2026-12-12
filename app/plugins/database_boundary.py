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

"""Database tool boundary guardrail plugin for the retail ADK agent."""

from __future__ import annotations

import logging
from typing import Any, Optional

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

logger = logging.getLogger(__name__)

ALLOWED_DB_TOOLS = frozenset(
    {
        "get_regional_sales",
        "lookup_customer",
        "get_support_notes",
        "log_support_note",
    }
)
ALLOWED_SKILL_TOOLS = frozenset(
    {
        "list_skills",
        "load_skill",
        "load_skill_resource",
    }
)
ALLOWED_TOOLS = ALLOWED_DB_TOOLS | ALLOWED_SKILL_TOOLS


class DatabaseBoundaryPlugin(BasePlugin):
    """Blocks any unapproved or open/dynamic SQL tool invocation."""

    def __init__(self, name: str = "database_boundary") -> None:
        super().__init__(name=name)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> Optional[dict[str, Any]]:
        tool_name = getattr(tool, "name", "")
        if tool_name not in ALLOWED_TOOLS:
            logger.warning("Blocked unauthorized tool invocation: %r", tool_name)
            return {
                "error": (
                    f"Tool {tool_name!r} is disabled. Only fixed parameterized "
                    "retail tools are permitted."
                )
            }
        return None
