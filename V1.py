import os
import json
import time
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import requests

# =========================
# Config
# =========================
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("MODEL", "qwen2.5-coder:7b")

WORKDIR = Path(os.getenv("AGENT_WORKDIR", ".")).resolve()
LOGDIR = WORKDIR / ".agent_logs"
LOGDIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_CHARS = 20_000
MAX_OUTPUT_CHARS = 12_000
DEBUG = True


# =========================
# Helpers
# =========================
def now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def save_json(prefix: str, data: Any) -> None:
    path = LOGDIR / f"{now_ts()}-{prefix}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def safe_path(user_path: str) -> Path:
    p = (WORKDIR / user_path).resolve()
    if WORKDIR not in p.parents and p != WORKDIR:
        raise ValueError("Path escapes working directory.")
    return p


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n...[truncated {len(text) - limit} chars]"


def extract_json(text: str) -> str:
    """
    Extract the first JSON object from plain text or markdown-fenced text.
    Useful when a local model prints tool-call JSON in the message content.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


# =========================
# Tools
# =========================
def tool_list_files(args: Dict[str, Any]) -> str:
    rel = args.get("path", ".")
    base = safe_path(rel)

    if not base.exists():
        return f"Path does not exist: {rel}"

    lines = []
    for p in sorted(base.rglob("*")):
        try:
            rp = p.relative_to(WORKDIR)
        except ValueError:
            continue
        if ".agent_logs" in rp.parts:
            continue
        marker = "/" if p.is_dir() else ""
        lines.append(str(rp) + marker)

    return truncate("\n".join(lines), MAX_OUTPUT_CHARS)


def tool_read_file(args: Dict[str, Any]) -> str:
    rel = args["path"]
    path = safe_path(rel)

    if not path.exists():
        return f"File does not exist: {rel}"
    if path.is_dir():
        return f"Path is a directory, not a file: {rel}"

    content = path.read_text(encoding="utf-8", errors="replace")
    return truncate(content, MAX_FILE_CHARS)


def tool_write_file(args: Dict[str, Any]) -> str:
    rel = args["path"]
    content = args["content"]
    path = safe_path(rel)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {rel}"


def tool_run_shell(args: Dict[str, Any]) -> str:
    cmd = args["command"]

    blocked = [
        "rm -rf /",
        "shutdown",
        "reboot",
        ":(){ :|:& };:",
        "mkfs",
    ]
    if any(b in cmd for b in blocked):
        return "Blocked dangerous command."

    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(WORKDIR),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = (
            f"$ {cmd}\n"
            f"\n[exit_code={proc.returncode}]\n"
            f"\nSTDOUT:\n{proc.stdout}\n"
            f"\nSTDERR:\n{proc.stderr}"
        )
        return truncate(out, MAX_OUTPUT_CHARS)
    except subprocess.TimeoutExpired:
        return f"Command timed out: {cmd}"


TOOLS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "run_shell": tool_run_shell,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files recursively inside the working directory or a subdirectory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path, default '.'"}
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 text file in the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the working directory and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"}
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]


# =========================
# LLM client
# =========================
SYSTEM_PROMPT = f"""
You are an autonomous coding agent working inside:

{WORKDIR}

CRITICAL RULES:

1. If the user asks about files, code, or project:
   → YOU MUST use tools (read_file, list_files, etc.)

2. NEVER explain how to use tools
3. NEVER suggest using tools
4. NEVER say "you can use..."
5. NEVER ask the user to provide code if it exists in files

6. When using a tool:
   → OUTPUT ONLY JSON
   → NO text before or after

Format:
{{"name": "<tool_name>", "arguments": {{...}}}}

7. After tool execution:
   → analyze result
   → continue using tools if needed
   → only give final answer when done

8. DO NOT STOP until task is complete

Bad example:
"You can use read_file..."

Correct behavior:
{{"name": "read_file", "arguments": {{"path": "v1.py"}}}}

You are NOT a chatbot.
You are a tool-using agent.
""".strip()


def chat_completion(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": 0.2,
    }

    save_json("request", payload)

    if DEBUG:
        print("\n===== REQUEST PAYLOAD =====")
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    resp = requests.post(url, headers=headers, json=payload, timeout=120)

    raw = {
        "status_code": resp.status_code,
        "text": resp.text,
    }
    save_json("response_raw", raw)

    if DEBUG:
        print("\n===== RAW RESPONSE =====")
        print(resp.text)

    resp.raise_for_status()
    data = resp.json()
    save_json("response_json", data)
    return data


def parse_tool_call_from_content(content: str) -> List[Dict[str, Any]]:
    """
    Fallback parser for local models that return tool instructions as plain text,
    e.g.:
    {
      "name": "read_file",
      "arguments": {"path": "README.md"}
    }
    """
    try:
        json_str = extract_json(content.strip())
        parsed = json.loads(json_str)

        if isinstance(parsed, dict) and "name" in parsed:
            return [
                {
                    "id": "manual_call",
                    "function": {
                        "name": parsed["name"],
                        "arguments": json.dumps(parsed.get("arguments", {})),
                    },
                }
            ]
    except Exception:
        pass

    return []


# =========================
# Agent loop
# =========================
def run_agent(user_input: str, history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    history.append({"role": "user", "content": user_input})

    while True:
        result = chat_completion(history)
        message = result["choices"][0]["message"]

        assistant_msg = {
            "role": "assistant",
            "content": message.get("content", "") or "",
        }
        if message.get("tool_calls"):
            assistant_msg["tool_calls"] = message["tool_calls"]
        history.append(assistant_msg)

        tool_calls = message.get("tool_calls", [])

        # Fallback for local models that print tool JSON in content instead
        if not tool_calls:
            content = message.get("content", "") or ""
            tool_calls = parse_tool_call_from_content(content)

        if DEBUG:
            print("\n===== MODEL MESSAGE =====")
            print(json.dumps(message, indent=2, ensure_ascii=False))
            print("\n===== DETECTED TOOL CALLS =====")
            print(json.dumps(tool_calls, indent=2, ensure_ascii=False))

        # If still no tool calls, treat it as a normal assistant answer
        if not tool_calls:
            print("\nAssistant:\n")
            print(message.get("content", "").strip() or "(no text returned)")
            return history

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]

            try:
                args = json.loads(raw_args) if raw_args else {}
                fn = TOOLS.get(fn_name)

                if not fn:
                    tool_result = f"Unknown tool: {fn_name}"
                else:
                    if fn_name == "run_shell":
                        confirm = input(
                            f"\n⚠️ Run command? {args.get('command', '')} (y/n): "
                        ).strip().lower()
                        if confirm != "y":
                            tool_result = "Command cancelled by user."
                        else:
                            tool_result = fn(args)
                    else:
                        tool_result = fn(args)
            except Exception as e:
                tool_result = f"Tool error in {fn_name}: {type(e).__name__}: {e}"

            print(f"\n[tool:{fn_name}]")
            print(truncate(tool_result, 1500))

            tool_msg = {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_result,
            }
            history.append(tool_msg)

            if DEBUG:
                print("\n===== TOOL RESULT ADDED TO HISTORY =====")
                print(
                    json.dumps(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": truncate(tool_result, 500),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )


def main() -> None:
    print("Mini Claude Code")
    print(f"WORKDIR: {WORKDIR}")
    print("Type 'exit' to quit.\n")

    history: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        try:
            history = run_agent(user_input, history)
        except requests.HTTPError as e:
            print("\nHTTP error:")
            print(e)
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()