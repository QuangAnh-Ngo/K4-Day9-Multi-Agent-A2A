"""Central configuration: paths, env loading, model names.

Per assignment rule #4, model names are declared in source code (not .env).
Every agent uses a model <=10B params served by Groq.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INPUT_DIR = ROOT_DIR / "input"
OUTPUT_DIR = ROOT_DIR / "output"
LOGGING_DIR = ROOT_DIR / "logging"
TRACE_PATH = LOGGING_DIR / "trace.jsonl"
METADATA_PATH = LOGGING_DIR / "metadata.json"

load_dotenv(ROOT_DIR / ".env")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Each Groq key has its own separate 6000 TPM cap (see groq_utils.py). Rotating
# across every configured key -- primary plus fallback_1..fallback_5 -- lets the
# pipeline run several agents' worth of tokens per minute instead of being
# capped by a single key.
_FALLBACK_ENV_KEYS = [f"fallback_{i}" for i in range(1, 6)]
GROQ_API_KEYS = [GROQ_API_KEY] + [os.environ.get(name, "") for name in _FALLBACK_ENV_KEYS]
GROQ_API_KEYS = [key for key in GROQ_API_KEYS if key]

# Only production Groq model currently <=10B params (verified 2026-08-05 via
# console.groq.com/docs/models): llama-3.1-8b-instant, 8B, supports tool use.
GROQ_MODEL_8B = "llama-3.1-8b-instant"
MODEL_PARAM_SIZE_B = 8

AGENT_MODELS = {
    "customer_agent": GROQ_MODEL_8B,
    "order_product_agent": GROQ_MODEL_8B,
    "payment_agent": GROQ_MODEL_8B,
    "delivery_agent": GROQ_MODEL_8B,
    "policy_agent": GROQ_MODEL_8B,
}

FRAMEWORK_NAME = "custom-python-orchestrator"
PROVIDER_NAME = "groq"

LLM_TEMPERATURE = 0
POLICY_VERSION = "EC_POLICY_V2"
