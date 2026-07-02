#!/usr/bin/env python3
"""Small DeepSeek/OpenAI-compatible LLM helper for HULU."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import yaml


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
LLM_CONFIG_PATH = Path(os.environ.get("HULU_LLM_CONFIG", ARTIFACT_ROOT / "configs" / "llm_config.yaml"))


def extract_llm_defaults(config_path: Path = LLM_CONFIG_PATH) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "api_key_env": "DEEPSEEK_API_KEY",
        "api_key": "",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-pro",
        "temperature": 0.0,
        "max_tokens": 10000,
    }
    if not config_path.exists():
        return defaults

    text = config_path.read_text(encoding="utf-8")
    patterns = {
        "api_key_env": r'"api_key_env"\s*:\s*"([^"]+)"',
        "api_key": r'"api_key"\s*:\s*"([^"]+)"',
        "base_url": r'"base_url"\s*:\s*"([^"]+)"',
        "model": r'"model"\s*:\s*"([^"]+)"',
        "temperature": r'"temperature"\s*:\s*([0-9.]+)',
        "max_tokens": r'"max_tokens"\s*:\s*([0-9]+)',
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        raw = match.group(1)
        if key == "temperature":
            defaults[key] = float(raw)
        elif key == "max_tokens":
            defaults[key] = int(raw)
        else:
            defaults[key] = raw
    return defaults


def get_api_key(defaults: dict[str, Any]) -> str:
    env_name = str(defaults.get("api_key_env") or "DEEPSEEK_API_KEY")
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    api_key = str(defaults.get("api_key") or "")
    if api_key:
        return api_key
    raise ValueError(f"No API key found. Set {env_name} or configure {LLM_CONFIG_PATH}.")


def clean_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:yaml|yml)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_yaml_from_llm(raw: str) -> Any:
    return yaml.load(clean_fence(raw), Loader=yaml.SafeLoader)


def call_llm(system_prompt: str, user_content: str, defaults: dict[str, Any] | None = None) -> str:
    from openai import OpenAI

    resolved = defaults or extract_llm_defaults()
    client = OpenAI(
        api_key=get_api_key(resolved),
        base_url=str(resolved["base_url"]),
        timeout=300.0,
        max_retries=1,
    )
    response = client.chat.completions.create(
        model=str(resolved["model"]),
        temperature=float(resolved["temperature"]),
        max_tokens=max(int(resolved["max_tokens"]), 16000),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM returned empty content.")
    return content


def call_yaml_with_retry(
    system_prompt: str,
    user_content: str,
    validate,
    defaults: dict[str, Any] | None = None,
    attempts: int = 3,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        content = user_content
        if last_error is not None:
            content += (
                "\n\nPrevious output failed validation. Return the full YAML again and fix only "
                f"the structural/coverage issue:\n{last_error}\n"
            )
        try:
            raw = call_llm(system_prompt, content, defaults)
            parsed = parse_yaml_from_llm(raw)
            validate(parsed)
            return parsed
        except Exception as exc:
            last_error = exc
            if attempt == attempts:
                raise
            time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError("unreachable")
