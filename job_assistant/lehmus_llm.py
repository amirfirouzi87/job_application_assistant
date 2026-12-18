"""Custom Google ADK BaseLlm adapter for Lehmus AI (/v1/responses endpoint)."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Optional

import httpx
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import Field


def _extract_system_instruction(llm_request: LlmRequest) -> Optional[str]:
    """Extracts plain-text system instructions from an ADK LlmRequest."""
    config = llm_request.config
    if not config or not config.system_instruction:
        return None
    si = config.system_instruction
    if isinstance(si, str):
        return si
    if isinstance(si, types.Content) and si.parts:
        return "\n".join(p.text for p in si.parts if getattr(p, "text", None))
    if isinstance(si, list):
        chunks = []
        for item in si:
            if isinstance(item, str):
                chunks.append(item)
            elif getattr(item, "text", None):
                chunks.append(item.text)
        return "\n".join(chunks) or None
    return str(si)


def _schema_to_json_schema(schema: Any) -> dict[str, Any]:
    """Converts a google.genai.types.Schema object to standard JSON Schema."""
    if schema is None:
        return {"type": "object", "properties": {}}
    if isinstance(schema, dict):
        return schema

    result: dict[str, Any] = {}
    schema_type = getattr(schema, "type", None)
    if schema_type is not None:
        t_str = str(schema_type)
        if "." in t_str:
            t_str = t_str.split(".")[-1]
        result["type"] = t_str.lower()
    else:
        result["type"] = "object"

    if getattr(schema, "description", None):
        result["description"] = schema.description
    if getattr(schema, "enum", None):
        result["enum"] = list(schema.enum)
    if getattr(schema, "properties", None):
        result["properties"] = {
            k: _schema_to_json_schema(v) for k, v in schema.properties.items()
        }
    if getattr(schema, "required", None):
        result["required"] = list(schema.required)
    if getattr(schema, "items", None):
        result["items"] = _schema_to_json_schema(schema.items)
    return result


def _extract_tools(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """Converts ADK function declarations into OpenAI /v1/responses function tools."""
    config = llm_request.config
    if not config or not config.tools:
        return []

    tools_out: list[dict[str, Any]] = []
    for tool in config.tools:
        declarations = getattr(tool, "function_declarations", None) or []
        for decl in declarations:
            if getattr(decl, "parameters_json_schema", None):
                params = decl.parameters_json_schema
            else:
                params = _schema_to_json_schema(getattr(decl, "parameters", None))
            tools_out.append(
                {
                    "type": "function",
                    "name": decl.name,
                    "description": decl.description or "",
                    "parameters": params,
                }
            )
    return tools_out


def _contents_to_responses_input(
    contents: list[types.Content],
) -> list[dict[str, Any]]:
    """Maps ADK conversation history (including function calls/outputs) to /v1/responses input."""
    items: list[dict[str, Any]] = []
    pending_call_ids: dict[str, list[str]] = {}

    for content in contents:
        role = "assistant" if content.role == "model" else "user"
        text_parts: list[str] = []

        for part in content.parts or []:
            if getattr(part, "text", None):
                text_parts.append(part.text)
            elif getattr(part, "function_call", None):
                if text_parts:
                    items.append({"role": role, "content": "\n".join(text_parts)})
                    text_parts = []
                fc = part.function_call
                call_id = fc.id or f"call_{uuid.uuid4().hex[:12]}"
                pending_call_ids.setdefault(fc.name, []).append(call_id)
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": fc.name,
                        "arguments": json.dumps(fc.args or {}),
                    }
                )
            elif getattr(part, "function_response", None):
                if text_parts:
                    items.append({"role": role, "content": "\n".join(text_parts)})
                    text_parts = []
                fr = part.function_response
                call_id = fr.id
                if not call_id and pending_call_ids.get(fr.name):
                    call_id = pending_call_ids[fr.name].pop(0)
                call_id = call_id or f"call_{uuid.uuid4().hex[:12]}"
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(fr.response, default=str),
                    }
                )

        if text_parts:
            items.append({"role": role, "content": "\n".join(text_parts)})

    return items


class LehmusResponsesLlm(BaseLlm):
    """Google ADK BaseLlm implementation targeting Lehmus AI's /v1/responses endpoint."""

    api_key: str = Field(..., exclude=True)
    endpoint: str = "https://api.lehmus-ai.oulu.fi/v1/responses"
    timeout_seconds: float = 90.0
    temperature: float = 0.2
    max_retries: int = 3

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r".*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Sends an LlmRequest to Lehmus AI /v1/responses and yields an LlmResponse."""
        if not self.api_key:
            raise ValueError(
                "LEHMUS_API_KEY is missing. Copy .env.example to .env and set your API key."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "input": _contents_to_responses_input(llm_request.contents or []),
            "temperature": self.temperature,
        }

        instructions = _extract_system_instruction(llm_request)
        if instructions:
            payload["instructions"] = instructions

        tools = _extract_tools(llm_request)
        if tools:
            payload["tools"] = tools

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        data = await self._post_with_retry(payload, headers)
        parts = self._parse_response_parts(data)

        if not parts:
            raw_types = [item.get("type") for item in data.get("output", [])]
            print(
                f"  [WARN] Empty parsed response from model={self.model}; "
                f"status={data.get('status')}, incomplete={data.get('incomplete_details')}, "
                f"output_types={raw_types}"
            )
            parts = [types.Part.from_text(text="")]

        yield LlmResponse(content=types.Content(role="model", parts=parts))

    async def _post_with_retry(
        self, payload: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        """Executes HTTP POST with exponential backoff on 429/5xx transient errors."""
        last_error: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for attempt in range(self.max_retries):
                try:
                    resp = await client.post(
                        self.endpoint, json=payload, headers=headers
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(2**attempt)
                        continue
                    resp.raise_for_status()
                    return resp.json()
                except httpx.HTTPError as exc:
                    last_error = exc
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(2**attempt)
                    else:
                        raise RuntimeError(
                            f"Lehmus AI request failed after {self.max_retries} attempts: {exc}"
                        ) from exc
        raise RuntimeError(f"Lehmus AI request failed: {last_error}")

    def _parse_response_parts(self, data: dict[str, Any]) -> list[types.Part]:
        """Parses OpenAI Responses API output items into Google ADK Content parts."""
        parts: list[types.Part] = []

        for item in data.get("output", []):
            item_type = item.get("type")
            if item_type == "message":
                for block in item.get("content", []):
                    if block.get("type") in ("output_text", "text") and block.get("text"):
                        parts.append(types.Part.from_text(text=block["text"]))
            elif item_type == "function_call":
                raw_args = item.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                except json.JSONDecodeError:
                    parsed_args = {"raw_arguments": raw_args}
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=item.get("call_id") or item.get("id"),
                            name=item["name"],
                            args=parsed_args,
                        )
                    )
                )

        if not parts and data.get("output_text"):
            parts.append(types.Part.from_text(text=str(data["output_text"])))

        return parts
