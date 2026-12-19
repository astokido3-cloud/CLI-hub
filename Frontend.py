"""CLI Hub terminal menu. Run with ``python Frontend.py``."""

from __future__ import annotations

import os
import sys
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from gemini import (
    GeminiError,
    delete_api_key as delete_gemini_api_key,
    generate_stream as generate_gemini_stream,
    has_api_key as has_gemini_api_key,
    save_api_key as save_gemini_api_key,
)
from Nemotron import (
    NemotronError,
    delete_nvidia_api_key,
    generate_stream as generate_nemotron_stream,
    has_nvidia_api_key,
    save_nvidia_api_key,
)


BOX_WIDTH = 68
USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
YELLOW = "\033[33m" if USE_COLOR else ""
RESET = "\033[0m" if USE_COLOR else ""

@dataclass(frozen=True)
class ModelProvider:
    name: str
    key_name: str
    has_key: Callable[[], bool]
    save_key: Callable[[str], None]
    delete_key: Callable[[], bool]
    responder: Callable[[str], Iterator[str]]
    errors: tuple[type[Exception], ...]


MODELS = {
    "1": ModelProvider(
        "Google Gemini (Flash-Lite)",
        "Gemini",
        has_gemini_api_key,
        save_gemini_api_key,
        delete_gemini_api_key,
        generate_gemini_stream,
        (GeminiError,),
    ),
    "2": ModelProvider(
        "NVIDIA Nemotron 3.5 Lightning 30B A3B",
        "NVIDIA",
        has_nvidia_api_key,
        save_nvidia_api_key,
        delete_nvidia_api_key,
        generate_nemotron_stream,
        (NemotronError,),
    ),
}

def yellow(text: str) -> str:
    return f"{YELLOW}{text}{RESET}"


def _box(title: str, lines: list[str]) -> None:
    inner_width = BOX_WIDTH - 2
    print(yellow(f"┌{'─' * inner_width}┐"))
    title_padding = " " * max(0, inner_width - 2 - len(title))
    print(f"│ {yellow(title)}{title_padding} │")
    for line in lines:
        wrapped = textwrap.wrap(line, width=inner_width - 4) or [""]
        for part in wrapped:
            print(f"│ {part:<{inner_width - 2}} │")
    print(yellow(f"└{'─' * inner_width}┘"))


def show_home() -> None:
    _box(
        "✳ CLI Hub",
        [
            "Welcome! Choose an AI model, then type a question or task.",
            "The menu sends your prompt to that model and displays its reply.",
        ],
    )
    print(f"\n{yellow('Tips for getting started:')}")
    print("  1. Choose a model from the options below.")
    print("  2. Type a prompt and press Enter to send it; use /multi for multiple lines.")
    print("  3. Use /model to switch, /key to replace, /delete-key to remove your key.")
    print("     Press Ctrl+C to quit.")


def choose_model(current: str | None = None) -> str | None:
    print(f"\n{yellow('Available AI models:')}")
    for number, provider in MODELS.items():
        marker = " (selected)" if number == current else ""
        print(f"  {yellow(number + '.')} {provider.name}{marker}")

    choice = input(yellow("Choose a model number" + (" [1]" if current else "") + ": ")).strip()
    if not choice and current:
        return current
    if choice in MODELS:
        return choice
    print("Please choose one of the listed model numbers.")
    return None


def configure_api_key(model_number: str, *, force: bool = False) -> bool:
    provider = MODELS[model_number]
    if provider.has_key() and not force:
        return True

    print(f"\n> {provider.name} needs an API key to run.")
    print("> CLI Hub will save it for your account so you only enter it once.")
    print("> To remove it later, type /delete-key at the prompt.")
    print("> The key is plain text outside the project, with account-only file permissions.")
    print("> This blocks other local accounts, but not malware running as your account.")
    

    api_key = input(f"{provider.key_name} API key: ").strip()
    if not api_key:
        print("No API key entered.")
        return False

    try:
        provider.save_key(api_key)
    except (GeminiError, NemotronError, ValueError) as error:
        print(f"Could not save the API key: {error}")
        return False

    print("API key saved.\n")
    return True


def read_prompt() -> tuple[str, str | None]:
    top_border = f"┌{'─' * (BOX_WIDTH - 2)}┐"
    prompt_label = "Prompt — press Enter to send; /multi for multiple lines"
    label_padding = " " * max(0, BOX_WIDTH - 4 - len(prompt_label))
    print(f"\n{yellow(top_border)}")
    print(f"│ {yellow(prompt_label)}{label_padding} │")
    line = input(yellow("│ > ")).strip()
    print(yellow(f"└{'─' * (BOX_WIDTH - 2)}┘"))

    if line in {"/model", "/key", "/delete-key"}:
        return "", line
    if line == "/multi":
        print("Enter your prompt one line at a time; press Enter on an empty line to send.")
        lines: list[str] = []
        while True:
            part = input("... ")
            if not part:
                break
            lines.append(part)
        return "\n".join(lines).strip(), None
    return line, None


def stream_answer(model_number: str, prompt: str) -> None:
    provider = MODELS[model_number]
    while True:
        print(f"\n{provider.name} is responding:")
        received_text = False
        try:
            for chunk in provider.responder(prompt):
                print(chunk, end="", flush=True)
                received_text = True
        except provider.errors as error:
            if received_text:
                print()
            print(f"\nGemini error: {error}")
            if not error.retryable:
                print("Returning to the prompt. Use /key if you have another eligible key.")
                return
            if input("Retry this prompt? [y/N] ").strip().lower() not in {"y", "yes"}:
                return
            continue

        if not received_text:
            print("No reply text was returned.")
        print("\n")
        return


def main() -> None:
    show_home()
    selected_model: str | None = None

    while selected_model is None:
        selected_model = choose_model()

    if not configure_api_key(selected_model):
        return

    print(f"API key found for {MODELS[selected_model].name}.")
    print("If it was revoked or replaced, use /key to update it.")
    print(f"\nSelected: {MODELS[selected_model].name}")
    print("Your model stays selected until you type /model.\n")

    while True:
        prompt, command = read_prompt()
        if command == "/model":
            new_model = choose_model(selected_model)
            if new_model and new_model != selected_model:
                if configure_api_key(new_model):
                    selected_model = new_model
                    print(f"Selected: {MODELS[selected_model].name}")
                else:
                    print(f"Keeping {MODELS[selected_model].name} selected.")
            continue
        if command == "/key":
            configure_api_key(selected_model, force=True)
            continue
        if command == "/delete-key":
            confirmation = input(
                f"Delete the saved {MODELS[selected_model].key_name} key? [y/N] "
            ).strip().lower()
            if confirmation != "y":
                print("Key deletion canceled.\n")
                continue
            try:
                was_present = MODELS[selected_model].delete_key()
                if was_present:
                    print("The key was removed from CLI Hub on this device.")
                    print("This does not revoke it at the provider. Remove any shell-config key too.\n")
                else:
                    print("No saved API key was found.\n")
            except (GeminiError, NemotronError) as error:
                print(f"Could not delete the API key: {error}")
            continue
        if not prompt:
            continue
        if not MODELS[selected_model].has_key() and not configure_api_key(selected_model):
            continue
        stream_answer(selected_model, prompt)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
