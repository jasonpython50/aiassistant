# Genius AI Assistant for NVDA

## Overview

Genius AI Assistant lets you send the text you have selected to a large language model and get the answer back without leaving whatever you were reading. Select some text, press one keystroke, and either hear the answer, read it in a window, or have it placed on the clipboard ready to paste.

## Features

- Support for five AI providers:
    - OpenAI, including GPT-5.6 Sol, Terra and Luna, plus GPT-5.5 and GPT-5.4
    - Anthropic, including Claude Opus 5, Claude Fable 5.1, Claude Sonnet 5 and Claude Haiku 4.5
    - xAI, including Grok 4.6, Grok 4.5 and Grok 4.3
    - Google, including Gemini 3.8 Flash and Gemini 3.1 Pro
    - Cohere, including Command A Plus and Command A
- Your own custom instructions, sent with every request
- Your own prompt template, so one keystroke can always translate, summarise or proofread
- A copy only command that never opens a window
- A model name field, so you can use a model released after this add-on was built
- Answers shown in a window you can read with the caret, or spoken, or both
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
| Copy the most recent answer to the clipboard again | Not assigned |
| Open the AI Assistant settings | Not assigned |

The last two commands have no keystroke of their own. Assign one in the NVDA menu, then Preferences, then Input gestures, under the AI Assistant category.

Inside the answer window, Control+C copies the answer, and Escape closes the window.

## Usage

1. Select the text you want to ask about.
2. Press Control+Shift+K. The add-on says which model it is contacting, then opens a window with the answer.
3. Press Escape to close the window.

To get an answer without a window appearing, press Control+Shift+L instead. The answer goes straight to the clipboard and NVDA reports how many characters were copied, so you can paste it wherever you were typing. This is the quickest way to draft a reply in an email or a chat box.

If nothing is selected, the add-on uses the text on the clipboard instead. Turn that off in settings if you would rather it simply tell you that nothing was selected.

## Configuration

Access the add-on settings through the NVDA menu, then Preferences, then Settings, then AI Assistant.

### Choosing a service and model

- **AI service.** Which provider to use. Each provider has its own key field, and all of the key fields are always visible, so you can store keys for several providers and switch between them freely.
- **Model.** The models offered by the chosen service, best first.
- **Model description.** A read only field describing the model currently chosen.
- **Custom model name.** Type a model name here to use it instead of the one chosen above. This lets you use a model released after this version of the add-on, without waiting for an update. Leave it empty to use the model list.

### Custom prompts

- **Custom instructions.** Standing instructions sent with every request, as the system prompt. Use this to fix a persona, a language or a house style. For example: `Answer in British English. Be brief. Never use bullet points.`
- **Prompt template.** Wraps the text you selected. Write `{text}` where the selected text should go. For example, `Proofread the following and return only the corrected version: {text}` turns Control+Shift+K into a one keystroke proofreader. If you leave out `{text}`, your template is placed above the selected text instead. Leave the field empty to send the selection on its own.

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

## API keys

You will need a key from each provider you want to use:

- [Get an OpenAI API key](https://platform.openai.com/api-keys)
- [Get an Anthropic API key](https://console.anthropic.com/settings/keys)
- [Get an xAI API key](https://console.x.ai/)
- [Get a Google Gemini API key](https://aistudio.google.com/apikey)
- [Get a Cohere API key](https://dashboard.cohere.com/api-keys)

## Requirements

- NVDA 2024.4.1 or later, tested through NVDA 2026.2
- An internet connection
- A valid API key for at least one of the supported services

## Privacy and security

- Your API keys are stored in NVDA's own configuration on this computer, and the key fields are masked.
- The text you select is sent only to the provider you have chosen, and only when you press one of the commands.
- The add-on keeps the most recent answer in memory so you can copy it again. Nothing is written to disk.
- The Google key is sent in a request header rather than in the address, so it cannot end up in the NVDA log.

## Troubleshooting

- **"The API key was rejected."** The key is wrong, expired, or belongs to a different provider than the one selected.
- **"The model was not found."** The chosen model is not available to your account, or the custom model name has a typo.
- **"Rate limit or quota reached."** Wait a moment, or check that your account still has credit.
- **"The request timed out."** Raise the request timeout in settings, or select less text.
- **"The answer was cut off before any text was produced."** A reasoning model spent the whole budget thinking. Raise the maximum response length, or lower the reasoning effort.
- **Nothing happens.** Check the NVDA log, in the NVDA menu under Tools, for entries beginning "AI Assistant".

## Changes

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
