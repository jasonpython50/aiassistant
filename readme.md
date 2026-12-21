# Genius AI Assistant for NVDA

## Overview

Genius AI Assistant lets you send selected text or focused images to a large language model and get the answer back without leaving whatever you were reading. Select text or focus an image anywhere on Windows or inside WhatsApp, press one keystroke, and hear the answer, read it in a window with follow-up questions, or copy it to the clipboard.

## Features

- Describe the focused image anywhere on your PC or inside WhatsApp with `Control+Shift+J` (single press for focused image or focused audio file, double press for entire screen, triple press for active window only)
- Describe the entire screen directly with `Control+Shift+Alt+J`, or describe only the active window without taskbar/desktop clutter
- Open the **Quick Actions menu** with `Control+Shift+Alt+K` for instant keyboard access to Prompt Presets, Ask a Question About Image/Screen, Quick OCR (verbatim text extraction), Screen Change Comparison ("What changed on screen?"), Audio Transcription, Quick Model Switcher, and Session History
- **Live streaming responses**: answers appear and are spoken sentence-by-sentence as they arrive
- **Separate vision model setting**: use a fast vision model for images, screen, OCR and audio while keeping a deeper model for text, plus a quick model switcher dialog
- **Session history & transcript export**: reopen your last response window (with full follow-up conversation intact), browse recent session answers, and save transcripts to `.txt` files
- **Audio file transcription & summary**: focus an `.mp3`, `.wav`, `.ogg`, `.opus`, `.m4a`, or `.flac` file (including exported WhatsApp voice notes) and press `Control+Shift+J` or the dedicated audio command
- Sign in with subscription plans (no API key needed, fully Terms-of-Service compliant):
    - **Google Antigravity plan**, using the official unmodified Antigravity CLI (`agy`) over Google's official Agent Client Protocol (ACP) and `agy login` sign-in, unlocking Gemini 4 Neon, Gemini 4 Carbon, Gemini Helium and Gemini 4 Hydrogen vision models
    - **ChatGPT plan (Plus, Pro, Team, Enterprise)**, using OpenAI's official "Sign in with ChatGPT" OAuth 2.0 + PKCE flow against the Responses API, with automatic support for the official OpenAI Codex CLI (`codex`) when installed
- Support for six API-key AI services:
    - OpenAI, including GPT-5.6 Sol, Terra and Luna, plus GPT-5.5 and GPT-5.4
    - Anthropic, including Claude Opus 5, Claude Fable 5.1, Claude Sonnet 5 and Claude Haiku 4.5
    - xAI, including Grok 4.6, Grok 4.5 and Grok 4.3
    - Google, including Gemini 3.8 Flash and Gemini 3.1 Pro
    - Cohere, including Command A Plus and Command A
    - OpenRouter, which reaches several hundred models from many companies with a single key, including brand new ones on the day they are released
- Your own custom instructions, prompt template, and image description prompt
- A copy only command that never opens a window
- A model name field, so you can use a model released after this add-on was built
- Answers and image descriptions shown in a window you can read with the caret, or spoken, or both
- Follow-up questions in the answer window, which remember the conversation and described image so far
- A command to type a question about the selected text
- Progress beeps while you wait, and a command to cancel a slow request
- Every setting explains itself when it gets focus
- Adjustable response length, creativity, reasoning effort and request timeout

## Installation

1. Download the latest release from the [Genius AI Assistant releases page](https://github.com/jasonpython50/aiassistant/releases)
2. Open the downloaded file and follow the installation prompts
3. Restart NVDA when prompted

## Commands

| Command | Keystroke |
| --- | --- |
| Send the selected text and show the answer in a window | Control+Shift+K |
| Send the selected text and copy the answer to the clipboard, showing nothing | Control+Shift+L |
| Describe focused image / transcribe focused audio (2x = entire screen, 3x = active window) | Control+Shift+J |
| Describe the entire screen and show the description in a window | Control+Shift+Alt+J |
| Open the Quick Actions menu (presets, OCR, visual questions, diff, models, history) | Control+Shift+Alt+K |
| Describe focused image and copy to clipboard | Not assigned |
| Describe entire screen and copy to clipboard | Not assigned |
| Describe active window only (window or copy) | Not assigned |
| Extract visible text verbatim (OCR) from focused image or active window | Not assigned |
| Ask a typed question about the focused image | Not assigned |
| Ask a typed question about the entire screen | Not assigned |
| Compare screen changes ("What changed on screen?") | Not assigned |
| Transcribe and summarize focused audio file | Not assigned |
| Open Prompt Presets menu for selected text | Not assigned |
| Switch AI service or model quickly | Not assigned |
| Reopen the most recent AI response window | Not assigned |
| Browse session conversation history | Not assigned |
| Type a question about the selected text, then show the answer | Not assigned |
| Cancel the request in progress | Not assigned |
| Copy the most recent answer to the clipboard again | Not assigned |
| Open the AI Assistant settings | Not assigned |

The unassigned commands have no keystroke of their own. Assign one in the NVDA menu, then Preferences, then Input gestures, under the AI Assistant category.

Inside the answer window, Control+C in the answer copies it, and Escape closes the window from any control. To ask a follow-up question, press Alt+F or Tab to the follow-up field, type the question and press Enter. The model sees the whole conversation (including any described image) so far. The follow-up and its answer are added below the earlier answer, and the caret is placed at the start of the new answer.

## Usage

### Asking about text

1. Select the text you want to ask about.
2. Press Control+Shift+K. The add-on says which model it is contacting, then opens a window with the answer.
3. Press Escape to close the window.

To get an answer without a window appearing, press Control+Shift+L instead. The answer goes straight to the clipboard and NVDA reports how many characters were copied, so you can paste it wherever you were typing. This is the quickest way to draft a reply in an email or a chat box.

### Describing focused images (PC & WhatsApp)

1. Move focus to any image on your computer:
    - An image message bubble or opened photo viewer inside WhatsApp Desktop or WhatsApp Web
    - A graphic in a web browser (browse mode or focus mode)
    - An image file in File Explorer or on the Desktop (`.png`, `.jpg`, `.webp`, `.gif`, `.bmp`, `.tiff`)
    - Any visual control or picture in Windows apps, or an image copied to the clipboard when clipboard fallback is enabled
2. Press **Control+Shift+J**. The add-on captures the image and sends it to your chosen vision model.
3. Read or listen to the description, and press **Alt+F** if you want to ask follow-up questions about details or text inside the image.

### Describing the entire screen

1. Press **Control+Shift+Alt+J** anywhere on your PC. The add-on captures the active display and sends it to your chosen vision model.
2. Listen to or read the description of the open application, layout, popups, dialogs, notifications, and visible text, then press **Alt+F** to ask follow-up questions about anything on screen.

If nothing is selected, the add-on uses the text (or image, for Control+Shift+J) on the clipboard instead. Turn that off in settings if you would rather it simply tell you that nothing was focused.

## Configuration

Access the add-on settings through the NVDA menu, then Preferences, then Settings, then AI Assistant.

Each setting has a short explanation that NVDA reads after the setting's name when it gets focus. If you do not hear them, turn on Report object descriptions in NVDA's Object presentation settings. The Explain these settings button at the end of the panel shows every explanation in one window.

### Choosing a service and model

- **AI service.** Which provider to use. Each provider has its own key field, and all of the key fields are always visible, so you can store keys for several providers and switch between them freely.
- **Model.** The models offered by the chosen service, best first. Each service remembers its own model and custom model name, so switching service and back loses neither.
- **Model description.** A read only field describing the model currently chosen.
- **Custom model name.** Type a model name here to use it instead of the one chosen above. This lets you use a model released after this version of the add-on, without waiting for an update. Leave it empty to use the model list. It applies only to the service it was typed for.
- **Fetch the full model list from OpenRouter.** Only available when OpenRouter is chosen. Downloads OpenRouter's current catalogue of several hundred models and adds them to the model list, after the recommended ones, in alphabetical order. Each model's description then gives its price, whether it reasons, and how much text it can read. No key is needed, and nothing about you is sent.

### Using subscription plans (Google Antigravity & ChatGPT)

You do not need a developer API key if you already have a Google Antigravity plan or a ChatGPT plan:

- **Google Antigravity plan.** Select **Google Antigravity plan** as your AI service. Install the official [Google Antigravity CLI (`agy`)](https://antigravity.google/docs/getting-started), then click **Sign in to Google Antigravity** in AI Assistant settings. Authentication is handled exclusively by the official `agy login` browser flow and requests run over Google's officially supported Agent Client Protocol (`agy acp`), without extracting or reusing raw OAuth tokens—keeping your account compliant with Google Antigravity's Terms of Service. Use **Refresh available models for this service** to load the exact models enabled on your plan (such as Gemini 4 Neon, Carbon, Helium and Hydrogen).
- **ChatGPT plan (Plus, Pro, Team, Enterprise).** Select **ChatGPT plan** as your AI service and click **Sign in with ChatGPT** in AI Assistant settings. This uses OpenAI's official "Sign in with ChatGPT" OAuth 2.0 + PKCE flow (`auth.openai.com` with `dynamic_agent_client`) against OpenAI's Responses API (`stream: true`, `store: false`) so usage draws from your ChatGPT plan allowance. If you already use the official OpenAI Codex CLI (`codex login`), **Automatic** mode also supports it directly (or you can select **OpenAI Codex CLI** explicitly).

### Using OpenRouter

OpenRouter is one account that relays your request to the company that makes the model you choose. It is the easiest way to try a model the day it comes out, because OpenRouter handles the differences between companies, such as which settings each model accepts. Model names take the form company/model, for example `anthropic/claude-opus-5.5` or `google/gemini-3.8-flash`. Choose `openrouter/auto` to let OpenRouter pick a model for each request, or `openrouter/free` to use whichever free model is available. If you get a message about no endpoints matching your data policy, check the privacy settings in your OpenRouter account, which can rule out some providers.

### Custom prompts

- **Custom instructions.** Standing instructions sent with every request, as the system prompt. Use this to fix a persona, a language or a house style. For example: `Answer in British English. Be brief. Never use bullet points.`
- **Prompt template.** Wraps the text you selected. Write `{text}` where the selected text should go. For example, `Proofread the following and return only the corrected version: {text}` turns Control+Shift+K into a one keystroke proofreader. If you leave out `{text}`, your template is placed above the selected text instead. Leave the field empty to send the selection on its own.
- **Image description prompt.** Instructions sent with every image captured by Control+Shift+J. Leave empty to use the built-in screen reader description prompt that reads visible text verbatim and describes people, objects, colors and layout.

### Response settings

- **Maximum response length.** The token budget for the answer. Reasoning models are given at least 4096 tokens whatever you set here, because their hidden reasoning is paid for out of the same budget.
- **Creativity.** The sampling temperature, from 0 to 100. Newer reasoning models on OpenAI and Anthropic do not accept a temperature, and the add-on omits it for those automatically.
- **Reasoning effort.** How hard reasoning models think before answering. Low is the default and gives the fastest replies, which is usually what you want from a screen reader command. Providers support different levels, so a level a model does not accept is stepped down to the nearest one it does rather than failing the request.
- **Request timeout.** How long to wait before giving up, in seconds.

### Behaviour

- **Read the response aloud.** Speak the answer as well as showing it.
- **Remove markdown formatting.** Strips headings, asterisks and other markdown noise that is tiring to listen to. Code inside fenced blocks is kept.
- **Remove markdown formatting from the copied response as well.** Off by default, so pasted text keeps its formatting.
- **Use the clipboard when no text is selected.**
- **Also read the response aloud when copying with Control+Shift+L.** Off by default, since the point of that command is to stay quiet.
- **Beep while waiting for an answer.** A short, quiet beep every two seconds while a request runs, so you know it has not stalled. On by default.

## API keys

You will need a key from each provider you want to use:

- [Get an OpenAI API key](https://platform.openai.com/api-keys)
- [Get an Anthropic API key](https://console.anthropic.com/settings/keys)
- [Get an xAI API key](https://console.x.ai/)
- [Get a Google Gemini API key](https://aistudio.google.com/apikey)
- [Get a Cohere API key](https://dashboard.cohere.com/api-keys)
- [Get an OpenRouter API key](https://openrouter.ai/settings/keys)

## Requirements

- NVDA 2024.4.1 or later, tested through NVDA 2026.2
- An internet connection
- A valid API key for at least one of the supported services

## Privacy and security

- Your API keys are stored in NVDA's own configuration on this computer, and the key fields are masked.
- The text you select is sent only to the provider you have chosen, and only when you press one of the commands. With OpenRouter, it is passed on to the company that makes the chosen model.
- Fetching the OpenRouter model list sends no key and no text.
- The add-on keeps the most recent answer in memory so you can copy it again. Nothing is written to disk.
- The Google key is sent in a request header rather than in the address, so it cannot end up in the NVDA log.

## Troubleshooting

- **"The API key was rejected."** The key is wrong, expired, or belongs to a different provider than the one selected.
- **"The model was not found."** The chosen model is not available to your account, or the custom model name has a typo.
- **"Rate limit or quota reached."** Wait a moment, or check that your account still has credit.
- **"Your account does not have enough credit."** Add credit with the provider. On OpenRouter, lowering the maximum response length can also help, because OpenRouter checks that you could pay for the longest possible answer.
- **"The request timed out."** Raise the request timeout in settings, or select less text.
- **"The answer was cut off before any text was produced."** A reasoning model spent the whole budget thinking. Raise the maximum response length, or lower the reasoning effort.
- **Nothing happens.** Check the NVDA log, in the NVDA menu under Tools, for entries beginning "AI Assistant".

## Changes

### Version 29.0.0

- **Live Streaming Responses**: Answers from OpenAI, ChatGPT plan, Anthropic, xAI, Google Gemini, Google Antigravity plan, and OpenRouter now stream live into the response window and speak sentence-by-sentence as they arrive (configurable in settings).
- **Double & Triple-Press `Control+Shift+J`**: Single press describes the focused image (or auto-transcribes a focused audio file), double press describes the entire screen, and triple press describes only the active window.
- **Quick Actions Menu (`Control+Shift+Alt+K`)**: One keyboard menu for Prompt Presets, Ask about Image/Screen, Active Window, Entire Screen, Quick OCR, Compare Screen Changes, Audio Transcription, Quick Model Switcher, Reopen Last Response, and Session History.
- **Describe Active Window Only**: Captures just the foreground window (using DWM extended frame bounds without drop shadows or taskbar clutter).
- **Quick OCR (Extract Text Only)**: Transcribes visible text verbatim from a focused image or active window without extra commentary.
- **Ask a Question About Image or Screen**: Captures the focused image or full screen first, then prompts for a targeted question.
- **Compare Screen Changes ("What Changed on Screen?")**: Saves a baseline screenshot and compares the next capture against it to report popups, dialogs, errors, and UI updates.
- **Prompt Presets Menu & Custom Presets**: Includes 8 built-in presets (*Summarize*, *Proofread*, *Explain simply*, *Draft reply*, *Extract dates/tasks*, *Translate*) plus custom user-defined presets in Settings.
- **Separate Vision Model & Quick Model Switcher**: Configure an optional separate service/model for images, screen, OCR, and audio, or switch text/vision models on the fly without opening NVDA Settings.
- **Session History, Reopen Last Response & Save Transcript**: Reopen closed response windows with follow-up history intact, pick from recent answers in the session, and save transcripts to `.txt` files from the response window.
- **Audio File Transcription & Summary**: Focus an `.mp3`, `.wav`, `.ogg`, `.opus`, `.m4a`, `.flac`, `.aac`, or `.webm` file (including exported WhatsApp voice notes) and press `Control+Shift+J` or the dedicated audio command.

### Version 28.1.0

- Added full-screen description with `Control+Shift+Alt+J` (and an unassigned copy-only screen description command). Captures the entire active monitor with active window context, summarizes the open application, layout, popups, dialogs, notifications, and visible text verbatim, and supports follow-up questions about the screen in the response window.

### Version 28.0.1

- Fixed fetching live models for the **ChatGPT plan** service: OpenAI's Sign in with ChatGPT `/v1/models` endpoint returns a `models` list with `slug`, `display_name`, `visibility`, `input_modalities`, and `supported_reasoning_levels` rather than the legacy API `data`/`id` shape.
- Updated the built-in ChatGPT plan model list to the current ChatGPT plan vision models (`gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6.2-astra`, `gpt-6.1-sol`, `gpt-6-luna`, `gpt-6-astra`, `gpt-6-sol`, `gpt-5.6-luna`), removing legacy models that ChatGPT plans reject.
- Live ChatGPT plan models are now fetched automatically after signing in or opening settings while signed in, preserving OpenAI's recommended ordering, and also supporting Codex CLI's local model cache.

### Version 28.0.0

- Added focused image description with `Control+Shift+J` (and an unassigned copy-only image description command). Works anywhere on Windows—including WhatsApp Desktop chat bubbles and photo viewers, web browsers in browse mode, File Explorer image files, desktop icons, and clipboard images—with follow-up questions about the described image inside the response window.
- Added **Google Antigravity plan** as a ToS-compliant service using the official unmodified Antigravity CLI (`agy login` / `agy logout` / `agy models`) over Google's official Agent Client Protocol (`agy acp`), supporting Gemini 4 Neon, Carbon, Helium and Hydrogen vision models without extracting raw OAuth tokens.
- Added **ChatGPT plan** as a ToS-compliant service using OpenAI's official "Sign in with ChatGPT" OAuth 2.0 + PKCE dynamic client flow against the Responses API (`stream: true`, `store: false`), with automatic support for the official OpenAI Codex CLI (`codex`) when installed.
- Added multimodal image attachment support across all vision-capable providers (OpenAI, ChatGPT plan, Anthropic, xAI, Google Gemini, Google Antigravity plan, Cohere, and OpenRouter).
- Added a customizable **Image description prompt** setting and a **Subscription plan sign-in** section in AI Assistant settings.

### Version 27.0.0

- Added OpenRouter as a sixth service, with a recommended list of models and a button that loads OpenRouter's full catalogue of several hundred models, each with its price and abilities. A model chosen from the full list keeps its correct request settings in later sessions.
- Added follow-up questions to the answer window. The model sees the whole conversation.
- Added a command to type a question about the selected text, and a command to cancel a slow request. Neither has a keystroke until you assign one.
- Added a quiet progress beep while waiting for an answer, which can be turned off.
- Every setting now has a plain language explanation, read by NVDA when the setting gets focus, and an Explain these settings button lists them all.
- Each service now remembers its own model and custom model name. Previously, a custom model name typed for one service was also sent to every other service, which failed.
- Gemini models now get a thinking level from the reasoning effort setting, and the same minimum response length as other reasoning models. Every current Gemini model thinks before answering, so short budgets could come back empty, and the default thinking level was slow.
- Gemini thought summaries are no longer mistaken for the answer.
- Escape now closes the answer window from any control, not only from the answer itself.
- Error messages now include the service's own explanation where it helps, such as which provider failed behind OpenRouter. A new message covers running out of credit.
- Errors reported inside an otherwise successful reply are now spoken, rather than reported as an empty answer.
- Markdown tables are read as comma separated cells, rather than with every border read as "bar".
- When a model does not accept the chosen reasoning effort, it is no longer stepped down to switching reasoning off entirely.

### Version 26.0.0

- Fixed a syntax error that stopped the add-on from loading at all. The previous release was truncated part way through the code that reads a response aloud.
- Added xAI (Grok) as a fifth provider.
- Refreshed every model list against each provider's current documentation: GPT-5.6 Sol, Terra and Luna, GPT-5.5 and GPT-5.4; Claude Opus 5, Fable 5.1, Opus 4.8, Sonnet 5, Sonnet 4.6 and Haiku 4.5; Grok 4.6, 4.5 and 4.3; Gemini 3.8 Flash and 3.1 Pro; Command A Plus.
- Removed every model that has since been retired or scheduled for shutdown, including the GPT-5.1 line, GPT-5, o3, o4-mini, the GPT-4.1 line, Grok 4 and Grok 3, and Gemini 2.x.
- Reasoning effort now offers extra high, and is stepped down automatically for models that accept fewer levels.
- Added custom instructions and a prompt template.
- Added Control+Shift+L, which sends the selection and copies the answer to the clipboard without showing anything.
- Added a command to copy the most recent answer again, and a command to open the settings.
- Added a custom model name field, so a newly released model can be used straight away.
- Fixed answers from reasoning models being lost. The add-on now reads the answer block rather than the first block, which on these models is the model's own reasoning.
- Stopped sending a temperature to models that reject one, which previously made every request to those models fail.
- OpenAI reasoning models now use the output length field they actually require.
- Fenced code blocks are no longer deleted when markdown is stripped. Answers that were entirely code used to come back empty.
- Moved the Google API key out of the request address and into a header, so it cannot be written to the NVDA log.
- Replaced generic failures with messages that say what went wrong and what to do about it.
- Every announcement is now made on NVDA's main thread, rather than from the background request thread.
- Upgraded Cohere to the version 2 chat API.
- Added a settings panel to NVDA's Input gestures, a reasoning effort setting, and a request timeout setting.
- Marked the add-on compatible with NVDA 2026.2.

## Author

Emmanuel Asamoah, [emmanuelasamoah179@gmail.com](mailto:emmanuelasamoah179@gmail.com)

## License

This add-on is distributed under the terms of the GNU General Public License, version 2 or later.

## Acknowledgements

Thanks to the NVDA community for their feedback and support during development.
