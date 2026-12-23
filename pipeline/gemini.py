"""Small Gemini REST client with rate limiting and retries."""

import base64
import json
import logging
import random
import time

import requests

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60

log = logging.getLogger(__name__)


class ModelError(Exception):
    """The model gave no usable answer for one document."""


class FatalModelError(Exception):
    """A configuration problem (bad key, unknown model): no document can succeed."""


class RateLimiter:
    """Spaces requests evenly so that we never exceed the requests-per-minute limit."""

    def __init__(self, requests_per_minute: int):
        self._interval = 60 / requests_per_minute
        self._next_allowed = 0.0

    def wait(self) -> None:
        delay = self._next_allowed - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_allowed = time.monotonic() + self._interval


class GeminiClient:
    def __init__(self, api_key: str, model: str, requests_per_minute: int = 12,
                 max_attempts: int = 6):
        self._url = API_URL.format(model=model)
        self._headers = {"x-goog-api-key": api_key}
        self._limiter = RateLimiter(requests_per_minute)
        self._max_attempts = max_attempts

    def generate_json(self, system: str, prompt: str, pdf: bytes, schema: dict) -> dict:
        """Send one PDF and a prompt, and return the model's JSON answer."""
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [
                {"inlineData": {
                    "mimeType": "application/pdf",
                    "data": base64.b64encode(pdf).decode("ascii"),
                }},
                {"text": prompt},
            ]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            self._limiter.wait()
            retry_after = None
            try:
                response = requests.post(
                    self._url, headers=self._headers, json=body, timeout=90)
            except requests.RequestException as exc:
                error = f"network error ({type(exc).__name__})"
            else:
                if response.ok:
                    try:
                        return _parse_answer(response)
                    except ModelError as exc:
                        error = str(exc)
                elif response.status_code in RETRYABLE_STATUS:
                    error = f"HTTP {response.status_code}"
                    retry_after = _suggested_delay(response)
                elif response.status_code in (401, 403, 404) or "API key" in response.text:
                    raise FatalModelError(
                        f"Gemini refused the request (HTTP {response.status_code}): "
                        f"{response.text[:300]}")
                else:
                    raise ModelError(f"HTTP {response.status_code}: {response.text[:300]}")

            if attempt < self._max_attempts:
                delay = _backoff(attempt, retry_after)
                log.warning("  %s, retry %d/%d in %.0f s",
                            error, attempt, self._max_attempts - 1, delay)
                time.sleep(delay)
        raise ModelError(f"gave up after {self._max_attempts} attempts, last error: {error}")


def _backoff(attempt: int, retry_after: float | None) -> float:
    """Use the server's suggested delay if there is one, otherwise back off exponentially."""
    if retry_after is None:
        retry_after = 2 ** attempt
    return min(retry_after, MAX_BACKOFF_SECONDS) + random.uniform(0, 1)


def _parse_answer(response: requests.Response) -> dict:
    try:
        parts = response.json()["candidates"][0]["content"]["parts"]
        answer = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"invalid model answer ({type(exc).__name__})") from exc
    if not isinstance(answer, dict):
        raise ModelError("model answer is not a JSON object")
    return answer


def _suggested_delay(response: requests.Response) -> float | None:
    """Read the delay from Gemini's RetryInfo, e.g. {"retryDelay": "17s"}."""
    try:
        for detail in response.json()["error"]["details"]:
            if "retryDelay" in detail:
                return float(detail["retryDelay"].rstrip("s"))
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return None
