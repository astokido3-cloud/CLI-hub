## Screenshots

### Menu screen
![CLI Hub menu screen](screenshots/Screenshot_20261219_210146.png)

### Prompt screen
![CLI Hub prompt screen](screenshots/prompt.png)

# CLI Hub

CLI Hub is a Linux command-line app for using AI models from one menu.

Available models:

- Google Gemini Flash-Lite
- NVIDIA Nemotron 3.5 Lightning 30B A3B

## Requirements

- Linux
- Python 3.10 or newer
- Internet access

## Install

Clone the repository and enter its folder:

```sh
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Create a virtual environment and install the Gemini SDK:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install google-genai
```

Nemotron uses Python’s standard library and needs no extra package.

## Run

```sh
python Frontend.py
```

Choose a model from the menu, then enter your prompt.

## API keys

CLI Hub asks for a key the first time you use each model and saves it for your account.

- [Get a Gemini API key](https://aistudio.google.com/apikey)
- [Get an NVIDIA API key](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b)

Free access and usage limits depend on the provider and your account.

## Menu commands

- `/multi` — enter a prompt on multiple lines; submit with an empty line
- `/model` — switch models
- `/key` — replace the selected model’s saved key
- `/delete-key` — remove the selected model’s saved key
- `Ctrl+C` — exit

## API key and prompt safety

API keys are saved outside the project, by default in `~/.config/cli-hub/`. They are stored as plain text with permissions set so other local accounts cannot read them. Programs running as your account may still be able to read them.

Keys are visible while you type them. Do not commit keys to GitHub. Deleting a key in CLI Hub removes its local copy; revoke it with the provider if it has been exposed.

Prompts are sent to the selected model provider. Avoid entering passwords or other private information.
