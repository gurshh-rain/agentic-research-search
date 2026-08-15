"""Smoke-test that Ollama is reachable and llama3.2:latest can return JSON."""
from __future__ import annotations

import json
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")


def list_models() -> list[str]:
    try:
        r = requests.get(f"{BASE_URL}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception as exc:
        print(f"ERROR: cannot reach Ollama at {BASE_URL}: {exc}", file=sys.stderr)
        sys.exit(1)


def generate_json() -> dict:
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": 'Return a JSON object {"status": "ok", "model": "' + MODEL + '"}',
            }
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
    }
    try:
        r = requests.post(f"{BASE_URL}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        text = r.json()["message"]["content"]
        return json.loads(text)
    except json.JSONDecodeError as exc:
        print(f"ERROR: model returned invalid JSON: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: generation failed: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> int:
    models = list_models()
    if MODEL not in models:
        print(f"ERROR: {MODEL} not found. Available models: {models}", file=sys.stderr)
        return 1

    print(f"Ollama reachable. {MODEL} is pulled.")
    response = generate_json()
    print(f"JSON smoke test response: {response}")
    if response.get("status") != "ok":
        print("ERROR: unexpected smoke-test response", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
