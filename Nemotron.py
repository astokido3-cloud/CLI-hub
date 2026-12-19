"""NVIDIA Nemotron backend for CLI Hub."""

from __future__ import annotations

import json
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


class NemotronError(RuntimeError):
    """A setup or request error the menu can show to the user."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _api_key_path() -> Path:
    config_root = Path(
        os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    )
    return config_root / "cli-hub" / "nvidia_api_key"


def has_nvidia_api_key() -> bool:
    if os.environ.get("NVIDIA_API_KEY"):
        return True
    try:
        return bool(_api_key_path().read_text(encoding="utf-8").strip())
    except FileNotFoundError:
        return False
    except OSError as error:
        raise NemotronError("Could not read the saved NVIDIA API key.") from error


def save_nvidia_api_key(api_key: str) -> None:
    api_key = api_key.strip()
    if not api_key:
        raise ValueError("API key cannot be empty.")

    path = _api_key_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(path.parent, 0o700)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as key_file:
            key_file.write(api_key)
        if os.name != "nt":
            os.chmod(path, 0o600)
        os.environ["NVIDIA_API_KEY"] = api_key
    except OSError as error:
        raise NemotronError("Could not save the NVIDIA API key on this device.") from error


def delete_nvidia_api_key() -> bool:
    path = _api_key_path()
    had_environment_key = "NVIDIA_API_KEY" in os.environ
    removed_saved_key = False
    try:
        path.unlink()
        removed_saved_key = True
    except FileNotFoundError:
        pass
    except OSError as error:
        raise NemotronError("Could not delete the saved NVIDIA API key.") from error

    os.environ.pop("NVIDIA_API_KEY", None)
    return had_environment_key or removed_saved_key


def _load_api_key() -> str:
    environment_key = os.environ.get("NVIDIA_API_KEY")
    if environment_key:
        return environment_key
    try:
        saved_key = _api_key_path().read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise NemotronError(
            "No NVIDIA API key is configured. Enter one in the CLI Hub menu first."
        ) from error
    except OSError as error:
        raise NemotronError("Could not read the saved NVIDIA API key.") from error
    if not saved_key:
        raise NemotronError(
            "No NVIDIA API key is configured. Enter one in the CLI Hub menu first."
        )
    return saved_key


def _http_error(error: HTTPError) -> NemotronError:
    try:
        payload = json.loads(error.read().decode("utf-8", errors="replace"))
        detail = payload.get("detail") or payload.get("error") or ""
        if isinstance(detail, dict):
            detail = detail.get("message", "")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        detail = ""

    if error.code in {401, 403}:
        message = "NVIDIA rejected this API key or model access. Check the key and NVIDIA model page."
        return NemotronError(message)

    message = f"NVIDIA request failed (HTTP {error.code})."
    if detail:
        message += f" {detail}"
    return NemotronError(
        message,
        retryable=error.code == 408 or error.code == 429 or error.code >= 500,
    )


def generate_stream(prompt: str) -> Iterator[str]:
    """Yield Nemotron reply text as NVIDIA streams it back."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    request_body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4096,
            "stream": True,
        }
    ).encode("utf-8")
    request = Request(
        API_URL,
        data=request_body,
        headers={
            "Authorization": f"Bearer {_load_api_key()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=90) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as error:
                    raise NemotronError("NVIDIA returned an unreadable response.") from error
                choices = event.get("choices") or []
                if not choices:
                    continue
                content = (choices[0].get("delta") or {}).get("content")
                if isinstance(content, str) and content:
                    yield content
    except HTTPError as error:
        raise _http_error(error) from error
    except (URLError, TimeoutError, socket.timeout, OSError) as error:
        raise NemotronError(
            "Could not reach NVIDIA. Check your internet connection and try again.",
            retryable=True,
        ) from error
