"""
AI resolution service.

Consolidates the Gemini prompt + call logic that previously existed in two
slightly different forms (app.py's inline call, agent.py's batch call).
The API key is read ONLY from the GEMINI_API_KEY environment variable.

SECURITY NOTE: the original agent.py had a Gemini API key hardcoded in
source. That key must be treated as compromised and rotated in Google AI
Studio; it is intentionally not carried into this file.
"""
import logging
import os
import re
from . import cache_service, reconciliation_service

logger = logging.getLogger("finance-controller.ai")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
_FALLBACK_ORDER = list(
    dict.fromkeys([MODEL_NAME, "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
)
_RETRYABLE_CODES = {404, 429, 500, 502, 503, 504}


def _get_client():
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or .env file."
        )
    # Fail fast on 503/429 so we can fall back to the next model within the UI timeout.
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


def _build_prompt(exc: dict) -> str:
    return f"""
You are an expert AI FinOps Controller. Analyze this exception and generate an action ticket.

DETAILS:
- Order ID: {exc['order_id']}
- Customer: {exc['customer_name']}
- Issue Type: {exc['issue_type']}
- Priority: {exc['risk_level']}
- Store Amount: ₹{exc.get('store_amount', 0)}
- Gateway Amount: ₹{exc.get('gateway_amount', 0)}
- Bank Amount: ₹{exc.get('bank_amount', 0)}
- Charged Fee: ₹{exc.get('gateway_fee', 0)}
- Discrepancy Amount: ₹{exc['discrepancy_amount']}

INSTRUCTIONS:
1. Provide a "Financial Root-Cause Diagnosis" (2-3 sentences explaining why this variance occurred mathematically).
2. Draft a formal "Vendor Dispute Email" to Razorpay/Bank citing order number, contracted terms, and exact refund claim amounts.
"""


def _split_response(full_text: str) -> tuple[str, str]:
    match = re.search(
        r"(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?(?:\d+\.\s*)?vendor dispute email(?:\*\*)?\s*:?\s*",
        full_text,
        flags=re.IGNORECASE,
    )
    if match:
        diagnosis_raw = full_text[:match.start()]
        diagnosis = re.sub(
            r"(?:#+\s*)?(?:\*\*)?(?:\d+\.\s*)?financial root-cause diagnosis(?:\*\*)?\s*:?\s*",
            "",
            diagnosis_raw,
            flags=re.IGNORECASE,
        ).strip()
        email = full_text[match.end():].strip()
    else:
        diagnosis = email = full_text.strip()
    return diagnosis, email


def _call_gemini(client, prompt: str) -> str:
    from google.genai.errors import APIError

    last_error = None
    for model in _FALLBACK_ORDER:
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text or ""
        except APIError as e:
            last_error = e
            logger.warning("Gemini model '%s' failed (%s): %s", model, e.code, e.message)
            if e.code not in _RETRYABLE_CODES:
                raise RuntimeError(f"Gemini API error ({e.code}): {e.message}") from e

    raise RuntimeError(
        f"All Gemini models unavailable ({last_error.code}): {last_error.message}"
    ) from last_error


def generate_resolution(order_id: str, force_regenerate: bool = False) -> dict:
    """Returns {order_id, diagnosis, email, status, from_cache}. Raises
    FileNotFoundError / ValueError / RuntimeError on bad input or missing key."""
    if not force_regenerate:
        cached = cache_service.get_ticket(order_id)
        if cached:
            return {
                "order_id": order_id,
                "diagnosis": cached["diagnosis"],
                "email": cached["email"],
                "status": cached.get("status", "generated"),
                "from_cache": True,
            }

    exc = reconciliation_service.get_exception_by_order_id(order_id)
    if exc is None:
        raise ValueError(f"No exception found for order_id '{order_id}'")

    client = _get_client()
    prompt = _build_prompt(exc)
    full_text = _call_gemini(client, prompt)
    diagnosis, email = _split_response(full_text)

    saved = cache_service.set_ticket(order_id, diagnosis, email, status="generated")
    return {
        "order_id": order_id,
        "diagnosis": saved["diagnosis"],
        "email": saved["email"],
        "status": saved["status"],
        "from_cache": False,
    }


def approve_resolution(order_id: str) -> dict | None:
    return cache_service.update_status(order_id, "approved")
