"""Live integration config and SDK code snippet generators."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import LaunchConfig
from core.i18n import tr

PLACEHOLDER_KEY = "strata-local"


def client_host(host: str) -> str:
    h = (host or "127.0.0.1").strip()
    if h in ("0.0.0.0", "::", ""):
        return "127.0.0.1"
    return h


def base_root_url(cfg: LaunchConfig) -> str:
    return f"http://{client_host(cfg.host)}:{cfg.port}"


def openai_base_url(cfg: LaunchConfig) -> str:
    return f"{base_root_url(cfg)}/v1"


def effective_key(cfg: LaunchConfig) -> str:
    return cfg.api_key.strip() or PLACEHOLDER_KEY


def effective_model_id(cfg: LaunchConfig) -> str:
    return cfg.model_id.strip() or "strata-local"


def effective_display_name(cfg: LaunchConfig) -> str:
    return cfg.model_name.strip() or effective_model_id(cfg)


def opencode_limits(max_context: int) -> tuple[int, int, int]:
    """Return (output_cap, input_limit, compaction_buffer) matching Strata harness."""
    output_cap = max(4096, max_context // 8)
    input_limit = max(4096, max_context - output_cap)
    # Compact at ~52% of input limit (same proportion Strata tests on 32K windows)
    compact_at = max(8192, int(input_limit * 0.52))
    buffer_val = max(1024, input_limit - compact_at)
    return output_cap, input_limit, buffer_val


def build_opencode_dict(cfg: LaunchConfig) -> dict[str, Any]:
    model_id = effective_model_id(cfg)
    display = effective_display_name(cfg)
    ctx = max(4096, int(cfg.max_context))
    output_cap, input_limit, buffer_val = opencode_limits(ctx)
    inputs = ["text", "image"] if cfg.vision_gguf.strip() else ["text"]

    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"strata/{model_id}",
        "compaction": {"auto": True, "buffer": buffer_val},
        "share": "disabled",
        "providers": {
            "strata": {
                "package": "@opencode/ai/providers/openai-compatible",
                "name": "Strata (local)",
                "settings": {
                    "baseURL": openai_base_url(cfg),
                    "apiKey": effective_key(cfg),
                },
                "models": {
                    model_id: {
                        "name": display,
                        "type": "chat",
                        "capabilities": {
                            "tools": True,
                            "input": inputs,
                            "output": ["text"],
                            "reasoning": {
                                "supported": True,
                                "effort": ["low", "high", "xhigh"],
                                "toggle": True,
                            },
                        },
                        "compatibility": {"reasoningField": "reasoning_content"},
                        "variants": [
                            {"id": "none", "body": {"reasoning_effort": "none"}},
                            {
                                "id": "low",
                                "settings": {"reasoningEffort": "low"},
                                "body": {"reasoning_budget_tokens": 2048},
                            },
                            {
                                "id": "high",
                                "settings": {"reasoningEffort": "high"},
                                "body": {"reasoning_effort": "high"},
                            },
                            {
                                "id": "xhigh",
                                "settings": {"reasoningEffort": "xhigh"},
                                "body": {"reasoning_effort": "xhigh"},
                            },
                            {
                                "id": "budget",
                                "body": {"reasoning_budget_tokens": 4096},
                            },
                        ],
                        "limit": {
                            "context": ctx,
                            "input": input_limit,
                            "output": output_cap,
                        },
                    }
                },
            }
        },
    }


def opencode_json(cfg: LaunchConfig) -> str:
    return json.dumps(build_opencode_dict(cfg), ensure_ascii=False, indent=2)


def write_opencode_config(
    cfg: LaunchConfig, target: Path | None = None
) -> tuple[Path, Path | None]:
    """Merge the `strata` provider into ~/.config/opencode/opencode.json with backup."""
    dest = target or (Path.home() / ".config" / "opencode" / "opencode.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    existing: dict[str, Any] = {}
    if dest.is_file():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = dest.with_suffix(f".json.{stamp}.bak")
        shutil.copy2(dest, backup)
        raw = json.loads(dest.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            existing = raw

    fresh = build_opencode_dict(cfg)
    existing.setdefault("$schema", fresh["$schema"])
    existing["model"] = fresh["model"]
    existing["compaction"] = fresh["compaction"]
    existing.setdefault("share", "disabled")
    providers = existing.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    providers["strata"] = fresh["providers"]["strata"]
    existing["providers"] = providers

    dest.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest, backup


def custom_provider_text(cfg: LaunchConfig) -> str:
    root = base_root_url(cfg)
    api = openai_base_url(cfg)
    key = effective_key(cfg)
    model_id = effective_model_id(cfg)
    ctx = max(4096, int(cfg.max_context))
    output_cap, input_limit, _ = opencode_limits(ctx)

    payload = {
        "provider_type": "openai-compatible",
        "base_url": api,
        "anthropic_base_url": root,
        "api_key": key,
        "model": model_id,
        "context_window": ctx,
        "max_input_tokens": input_limit,
        "max_output_tokens": output_cap,
        "endpoints": {
            "openai_chat": f"{api}/chat/completions",
            "openai_responses": f"{api}/responses",
            "openai_models": f"{api}/models",
            "anthropic_messages": f"{root}/v1/messages",
            "health": f"{root}/health",
            "web_chat": root,
        },
    }
    return (
        f"{tr('snip.custom_hdr1')}\n"
        f"{tr('snip.custom_hdr2', root=root)}\n"
        f"{tr('snip.custom_hdr3')}\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def python_snippet(cfg: LaunchConfig) -> str:
    api = openai_base_url(cfg)
    key = effective_key(cfg)
    model_id = effective_model_id(cfg)
    return f'''# pip install openai
from openai import OpenAI

client = OpenAI(
    base_url="{api}",
    api_key="{key}",
)

# {tr("snip.c_basic")}
resp = client.chat.completions.create(
    model="{model_id}",
    messages=[
        {{"role": "system", "content": "{tr("snip.sys_prompt")}"}},
        {{"role": "user", "content": "{tr("snip.user_ping")}"}},
    ],
    temperature=0.7,
)
print(resp.choices[0].message.content)

# {tr("snip.c_stream")}
stream = client.chat.completions.create(
    model="{model_id}",
    messages=[{{"role": "user", "content": "{tr("snip.user_py")}"}}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
'''


def typescript_snippet(cfg: LaunchConfig) -> str:
    api = openai_base_url(cfg)
    key = effective_key(cfg)
    model_id = effective_model_id(cfg)
    return f'''// npm install openai
import OpenAI from "openai";

const client = new OpenAI({{
  baseURL: "{api}",
  apiKey: "{key}",
}});

async function main() {{
  // {tr("snip.c_basic")}
  const resp = await client.chat.completions.create({{
    model: "{model_id}",
    messages: [
      {{ role: "system", content: "{tr("snip.sys_prompt")}" }},
      {{ role: "user", content: "{tr("snip.user_ping")}" }},
    ],
    temperature: 0.7,
  }});
  console.log(resp.choices[0]?.message?.content);

  // {tr("snip.c_stream")}
  const stream = await client.chat.completions.create({{
    model: "{model_id}",
    messages: [{{ role: "user", content: "{tr("snip.user_ts")}" }}],
    stream: true,
  }});
  for await (const chunk of stream) {{
    const delta = chunk.choices[0]?.delta?.content;
    if (delta) process.stdout.write(delta);
  }}
  console.log();
}}

main();
'''


def rust_snippet(cfg: LaunchConfig) -> str:
    api = openai_base_url(cfg)
    key = effective_key(cfg)
    model_id = effective_model_id(cfg)
    return f'''// Cargo.toml:
// [dependencies]
// reqwest = {{ version = "0.12", features = ["json"] }}
// serde_json = "1"
// tokio = {{ version = "1", features = ["macros", "rt-multi-thread"] }}

use reqwest::Client;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {{
    let client = Client::new();
    let body = json!({{
        "model": "{model_id}",
        "messages": [
            {{"role": "system", "content": "{tr("snip.sys_prompt")}"}},
            {{"role": "user", "content": "{tr("snip.user_ping")}"}}
        ],
        "temperature": 0.7,
        "stream": false
    }});

    let resp = client
        .post("{api}/chat/completions")
        .bearer_auth("{key}")
        .json(&body)
        .send()
        .await?
        .error_for_status()?
        .json::<serde_json::Value>()
        .await?;

    if let Some(text) = resp["choices"][0]["message"]["content"].as_str() {{
        println!("{{text}}");
    }}
    Ok(())
}}
'''


SNIPPET_BUILDERS = {
    "opencode": opencode_json,
    "custom": custom_provider_text,
    "python": python_snippet,
    "typescript": typescript_snippet,
    "rust": rust_snippet,
}
