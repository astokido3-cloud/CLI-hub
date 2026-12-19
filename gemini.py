"""Gemini model backend for CLI Hub.

Install the SDK with ``python -m pip install google-genai``. The menu can use
``has_api_key`` and ``save_api_key`` to ask once, then call ``generate_stream``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

try:
    from google import genai
    from google.genai.errors import APIError
except ImportError:  # Keep the setup error readable when the SDK is missing.
    genai = None
    APIError = None


MODEL = "gemini-3.5-flash-lite"


class GeminiError(RuntimeError):
    """A setup or request error that the menu can display to the user."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _api_key_path() -> Path:
    config_root = Path(
        os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    )
    return config_root / "cli-hub" / "gemini_api_key"


def has_api_key() -> bool:
    """Return whether a key is available without exposing its value."""
    if os.environ.get("GEMINI_API_KEY"):
        return True
    try:
        return bool(_api_key_path().read_text(encoding="utf-8").strip())
    except FileNotFoundError:
        return False
    except OSError as error:
        raise GeminiError("Could not read CLI Hub's saved Gemini API key.") from error


def save_api_key(api_key: str) -> None:
    """Save a key for this OS user so the menu only needs to ask once."""
    api_key = api_key.strip()
    if not api_key:
        raise ValueError("API key cannot be empty.")

    path = _api_key_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(path.parent, 0o700)
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as key_file:
            key_file.write(api_key)
        if os.name != "nt":
            os.chmod(path, 0o600)
        os.environ["GEMINI_API_KEY"] = api_key
    except OSError as error:
        raise GeminiError("Could not save the Gemini API key on this device.") from error


def delete_api_key() -> bool:
    """Delete the saved key and clear it from this CLI Hub process."""
    path = _api_key_path()
    had_environment_key = "GEMINI_API_KEY" in os.environ
    removed_saved_key = False
    try:
        path.unlink()
        removed_saved_key = True
    except FileNotFoundError:
        pass
    except OSError as error:
        raise GeminiError("Could not delete CLI Hub's saved Gemini API key.") from error

    os.environ.pop("GEMINI_API_KEY", None)
    _client_for_key.cache_clear()
    return had_environment_key or removed_saved_key


def _load_api_key() -> str:
    environment_key = os.environ.get("GEMINI_API_KEY")
    if environment_key:
        return environment_key
    try:
        saved_key = _api_key_path().read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise GeminiError(
            "No Gemini API key is configured. Enter one in the CLI Hub menu first."
        ) from error
    except OSError as error:
        raise GeminiError("Could not read CLI Hub's saved Gemini API key.") from error
    if not saved_key:
        raise GeminiError(
            "No Gemini API key is configured. Enter one in the CLI Hub menu first."
        )
    return saved_key


@lru_cache(maxsize=1)
def _client_for_key(api_key: str):
    if genai is None:
        raise GeminiError(
            "Gemini's Python SDK is missing. Install it with: "
            "python -m pip install google-genai"
        )
    return genai.Client(api_key=api_key)


def _get_client():
    return _client_for_key(_load_api_key())


def generate_stream(prompt: str) -> Iterator[str]:
    """Yield Gemini reply text as it arrives for the menu to display live."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    try:
        stream = _get_client().models.generate_content_stream(
            model=MODEL,
            contents=prompt,
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
    except Exception as error:
        if isinstance(error, GeminiError):
            raise
        detail = str(error)
        lowered = detail.lower()
        status = getattr(error, "code", None)
        is_forbidden = (
            status == 403
            or str(status) == "403"
            or "403 permission_denied" in lowered
            or "'code': 403" in lowered
            or '"code": 403' in lowered
        )
        if is_forbidden:
            if "free tier is not available" in lowered or "project-unavailable" in lowered:
                message = (
                    "Google says Gemini's free tier is unavailable for this "
                    "project. Retrying or making another key in the same "
                    "project will not fix it. Use /key with a key from a "
                    "project that has free-tier access. Do not enable billing "
                    "unless you intend to use paid service."
                )
            else:
                message = (
                    "Google denied access for this API key or project. "
                    "Use /key to replace the key or check the project's access."
                )
            raise GeminiError(message) from error

        if APIError is not None and isinstance(error, APIError):
            retryable = status == 429 or (isinstance(status, int) and status >= 500)
            raise GeminiError(
                f"Gemini request failed: {detail}", retryable=retryable
            ) from error
        raise GeminiError(
            "Gemini could not be reached. Check your internet connection and "
            "try again.",
            retryable=True,
        ) from error


def generate(prompt: str) -> str:
    """Send one independent prompt and return its complete Gemini reply.

    This convenience function collects the stream. The menu should use
    ``generate_stream`` to display reply text as it arrives.
    """
    reply = "".join(generate_stream(prompt))
    if not reply:
        raise GeminiError("Gemini returned an empty reply. Try another prompt.")
    return reply.strip()


