# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""Send selected text or a focused image to an AI model and read, show or copy the reply.

Five default gestures drive the add-on:

* ``control+shift+k`` sends selected text and shows the reply in a window,
  where follow-up questions can be asked.
* ``control+shift+l`` sends selected text and copies the reply to the
  clipboard without showing anything.
* ``control+shift+j`` describes the focused image (or transcribes a focused
  audio file). Press twice quickly to describe the entire screen, or three
  times quickly to describe the active window only.
* ``control+shift+alt+j`` describes the entire screen directly.
* ``control+shift+alt+k`` opens the Quick Actions menu (prompt presets, OCR,
  ask about image/screen, active window, compare screen changes, switch model,
  session history, and audio transcription).

Every network and CLI call happens on a background thread. Everything that
touches NVDA or wx is marshalled back onto the main thread with
:func:`wx.CallAfter`.
"""

import json
import os
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import addonHandler
import api
import config
import globalPluginHandler
import globalVars
import gui
import scriptHandler
import speech
import textInfos
import tones
import ui
import wx
from gui import guiHelper, settingsDialogs
from logHandler import log

from . import features, imageCapture, planAuth, streaming

try:
	# Installs the gettext lookup as _ in this module's globals.
	addonHandler.initTranslation()
except Exception:  # pragma: no cover - only reached outside a running NVDA.
	log.debugWarning("AI Assistant: translations unavailable", exc_info=True)

if "_" not in globals():
	# Keep the add-on usable even when the translation catalogue is missing,
	# rather than failing to import with a NameError on the first _() call.
	def _(text):
		return text


#: Name of the section this add-on owns inside NVDA's configuration.
CONFIG_SECTION = "aiAssistant"

#: Category shown in NVDA's Input gestures dialog.
SCRIPT_CATEGORY = _("AI Assistant")

#: Placeholder replaced by the selected text inside a user supplied template.
TEXT_PLACEHOLDER = "{text}"

#: Hard ceiling for the text we are willing to send in a single request.
MAX_INPUT_CHARACTERS = 100000

#: Identifies the add-on to services that ask for one. Deliberately generic.
USER_AGENT = "GeniusAssistant-NVDA"

#: Public address of the add-on, sent to OpenRouter for its app attribution.
ADDON_URL = "https://github.com/jasonpython50/aiassistant"

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
#: Public catalogue of every OpenRouter model. Needs no key.
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

#: Milliseconds between progress beeps while a request is running.
BEEP_INTERVAL = 2000

#: Default instruction used by Control+Shift+J when the user has not set one.
DEFAULT_IMAGE_PROMPT = _(
	"Describe this image clearly and concisely for a blind screen reader user. "
	"Include any visible text verbatim, the main subjects or people, important details, "
	"colors, and layout so the user can fully understand what is shown."
)

#: Default instruction used by Control+Shift+Alt+J for full-screen descriptions.
DEFAULT_SCREEN_PROMPT = _(
	"Describe the entire computer screen clearly and concisely for a blind screen reader user. "
	"Start by stating which application or window is open, then summarize the overall layout, "
	"main content, any popups, dialogs, error messages, notifications, and important visible text verbatim."
)

#: Options for how the ChatGPT plan provider authenticates.
CHATGPT_AUTH_MODES = ("auto", "oauth", "codex")

CONFIG_SPEC = {
	"openaiApiKey": 'string(default="")',
	"anthropicApiKey": 'string(default="")',
	"geminiApiKey": 'string(default="")',
	"cohereApiKey": 'string(default="")',
	"xaiApiKey": 'string(default="")',
	"openrouterApiKey": 'string(default="")',
	"apiService": 'string(default="openai")',
	# The model and custom model of the active service. The request path reads
	# these two, so they stay even though serviceModels also records them.
	"selectedModel": 'string(default="")',
	"customModel": 'string(default="")',
	# JSON object remembering the chosen and custom model of every service, so
	# switching service and back does not lose either.
	"serviceModels": 'string(default="")',
	"systemPrompt": 'string(default="")',
	"promptTemplate": 'string(default="")',
	"imagePrompt": 'string(default="")',
	"customPresets": 'string(default="")',
	"visionService": 'string(default="")',
	"visionModel": 'string(default="")',
	"chatgptAuthMode": 'option("auto", "oauth", "codex", default="auto")',
	"chatgptHostId": 'string(default="")',
	"antigravityCliPath": 'string(default="")',
	"codexCliPath": 'string(default="")',
	"maxTokens": "integer(default=2048, min=64, max=32000)",
	"temperature": "float(default=0.7, min=0.0, max=1.0)",
	"reasoningEffort": 'option("low", "medium", "high", "xhigh", default="low")',
	"requestTimeout": "integer(default=60, min=10, max=300)",
	"read_response": "boolean(default=True)",
	"streamResponses": "boolean(default=True)",
	"cleanMarkdown": "boolean(default=True)",
	"useClipboardFallback": "boolean(default=True)",
	"speakOnCopy": "boolean(default=False)",
	"cleanMarkdownOnCopy": "boolean(default=False)",
	"beepWhileWaiting": "boolean(default=True)",
}

#: Reasoning effort values offered in the settings panel, in ascending order.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh")

#: Every effort value any provider understands, weakest first. Used to step a
#: request down to the strongest level the chosen model actually accepts.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: What the GPT-5.6 family accepts.
_OPENAI_FULL_EFFORT = ("none", "low", "medium", "high", "xhigh", "max")
#: What the GPT-5.5 and GPT-5.4 families accept.
_OPENAI_BASIC_EFFORT = ("low", "medium", "high")
#: What current Claude models accept.
_ANTHROPIC_EFFORT = ("low", "medium", "high", "xhigh", "max")
#: What current Grok models accept.
_XAI_EFFORT = ("low", "medium", "high", "xhigh")
#: What Gemini 3 models accept as a thinking level.
_GEMINI_EFFORT = ("low", "medium", "high")
#: What Antigravity Gemini 4 models accept as a thinking level.
_ANTIGRAVITY_XHIGH_EFFORT = ("low", "medium", "high", "xhigh")
_ANTIGRAVITY_BASIC_EFFORT = ("low", "medium", "high")


class AiAssistantError(Exception):
	"""Raised for any failure the user should be told about in plain language."""


def _model(
	identifier: str,
	description: str,
	tokenParam: str = "max_tokens",
	temperature: bool = True,
	effort: Optional[str] = None,
	effortValues: tuple = (),
	minTokens: int = 0,
	known: bool = True,
) -> Dict[str, Any]:
	"""Describe one model together with the request quirks it needs."""
	return {
		"id": identifier,
		"description": description,
		"tokenParam": tokenParam,
		"temperature": temperature,
		"effort": effort,
		"effortValues": tuple(effortValues),
		"minTokens": minTokens,
		"known": known,
	}


def resolveEffort(modelInfo: Dict[str, Any], requested: str) -> Optional[str]:
	"""Return the effort to send, stepped down to what this model accepts."""
	allowed = [value for value in (modelInfo.get("effortValues") or ()) if value in EFFORT_LADDER]
	if not allowed:
		return None
	if requested in allowed:
		return requested
	wanted = EFFORT_LADDER.index(requested) if requested in EFFORT_LADDER else EFFORT_LADDER.index("high")
	atOrBelow = [
		value for value in allowed if value != "none" and EFFORT_LADDER.index(value) <= wanted
	]
	if atOrBelow:
		return max(atOrBelow, key=EFFORT_LADDER.index)
	above = [value for value in allowed if value != "none"]
	if above:
		return min(above, key=EFFORT_LADDER.index)
	return None


def getChatGptTokenPath() -> str:
	"""Return the local file path storing Sign in with ChatGPT OAuth tokens."""
	configDir = getattr(getattr(globalVars, "appArgs", None), "configPath", "") or ""
	if not configDir:
		configDir = os.path.join(os.path.expanduser("~"), ".genius_ai_assistant")
	return os.path.join(configDir, "aiAssistant_chatgpt_auth.json")


# Reasoning models spend part of the output budget on hidden reasoning tokens,
# so they get a floor well above the visible reply.
_REASONING_FLOOR = 4096

PROVIDERS: Dict[str, Dict[str, Any]] = {
	"openai": {
		"label": _("OpenAI (GPT, API key)"),
		"keyOption": "openaiApiKey",
		"keyLabel": _("Open&AI API key:"),
		"models": [
			_model(
				"gpt-5.6-sol",
				_("GPT-5.6 Sol. OpenAI's flagship. The deepest reasoning, and the slowest."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.6-terra",
				_("GPT-5.6 Terra. The balanced tier, and the best choice for most work."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.6-luna",
				_("GPT-5.6 Luna. The fastest and cheapest tier, for short everyday questions."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.5",
				_("GPT-5.5. The previous generation flagship."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.5-pro",
				_("GPT-5.5 Pro. Slower and more precise than GPT-5.5."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.4",
				_("GPT-5.4. An older and more affordable reasoning model."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.4-mini",
				_("GPT-5.4 mini. A small reasoning model."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.4-nano",
				_("GPT-5.4 nano. The cheapest option, for simple high volume tasks."),
				tokenParam="max_completion_tokens",
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model("gpt-4o", _("GPT-4o. An older model that does not reason, and accepts a temperature.")),
			_model("gpt-4o-mini", _("GPT-4o mini. A compact and inexpensive GPT-4o.")),
		],
	},
	"chatgpt": {
		"label": _("ChatGPT plan (Sign in with ChatGPT, no API key)"),
		"authType": "plan",
		"models": [
			_model(
				"gpt-6.3-astra",
				_(
					"GPT-6.3-Astra via your ChatGPT plan. OpenAI's most capable and intuitive "
					"model, supporting text, images and audio."
				),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6.2-sol",
				_(
					"GPT-6.2-Sol via your ChatGPT plan. Fast, go-to model for everyday questions "
					"and image descriptions."
				),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6.1-terra",
				_(
					"GPT-6.1 Terra via your ChatGPT plan. Efficient model that excels at visual "
					"understanding and image description."
				),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6.2-astra",
				_(
					"GPT-6.2-Astra via your ChatGPT plan. Previous generation model for complex "
					"reasoning and vision tasks."
				),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6.1-sol",
				_("GPT-6.1-Sol via your ChatGPT plan. Previous generation everyday model with vision."),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6-luna",
				_("GPT-6-Luna via your ChatGPT plan. Fast and lightweight model for quick tasks."),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6-astra",
				_("GPT-6-Astra via your ChatGPT plan. Earlier GPT-6 model for complex work."),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-6-sol",
				_("GPT-6-Sol via your ChatGPT plan. Earlier GPT-6 everyday model."),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gpt-5.6-luna",
				_("GPT-5.6-Luna via your ChatGPT plan. Legacy fast model for simpler tasks."),
				temperature=False,
				effort="openai",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
		],
	},
	"anthropic": {
		"label": _("Anthropic (Claude, API key)"),
		"keyOption": "anthropicApiKey",
		"keyLabel": _("Ant&hropic API key:"),
		"models": [
			_model(
				"claude-opus-5",
				_("Claude Opus 5. The recommended Claude for most work."),
				temperature=False,
				effort="anthropic",
				effortValues=_ANTHROPIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"claude-fable-5-1",
				_("Claude Fable 5.1. The most capable Claude, and the slowest."),
				temperature=False,
				effort="anthropic",
				effortValues=_ANTHROPIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"claude-opus-4-8",
				_("Claude Opus 4.8. The previous Opus generation."),
				temperature=False,
				effort="anthropic",
				effortValues=_ANTHROPIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"claude-sonnet-5",
				_("Claude Sonnet 5. A good balance of speed, cost and quality."),
				temperature=False,
				effort="anthropic",
				effortValues=_ANTHROPIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model("claude-sonnet-4-6", _("Claude Sonnet 4.6. Fast, and accepts a temperature.")),
			_model("claude-haiku-4-5", _("Claude Haiku 4.5. The fastest and cheapest Claude.")),
		],
	},
	"xai": {
		"label": _("xAI (Grok, API key)"),
		"keyOption": "xaiApiKey",
		"keyLabel": _("&xAI API key:"),
		"models": [
			_model(
				"grok-4.6",
				_("Grok 4.6. The current flagship, for coding and knowledge work."),
				effort="openai",
				effortValues=_XAI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"grok-4.5",
				_("Grok 4.5. The recommended Grok for general chat and coding."),
				effort="openai",
				effortValues=_XAI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"grok-4.3",
				_("Grok 4.3. An older and quicker Grok."),
				effort="openai",
				effortValues=_XAI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model("grok-build-0.1", _("A Grok tuned for reading and writing code.")),
		],
	},
	"gemini": {
		"label": _("Google (Gemini, API key)"),
		"keyOption": "geminiApiKey",
		"keyLabel": _("Google &Gemini API key:"),
		"models": [
			_model(
				"gemini-3.8-flash",
				_("The newest Gemini. Fast, and strong on most tasks including vision."),
				effort="gemini",
				effortValues=_GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.7-flash",
				_("The previous Gemini Flash release."),
				effort="gemini",
				effortValues=_GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.6-flash",
				_("An older Gemini Flash release."),
				effort="gemini",
				effortValues=("minimal",) + _GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.5-flash-lite",
				_("The cheapest and fastest Gemini."),
				effort="gemini",
				effortValues=("minimal",) + _GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.1-pro-preview",
				_("Gemini Pro preview. The most capable Gemini, for complex reasoning and vision."),
				effort="gemini",
				effortValues=_GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
		],
	},
	"antigravity": {
		"label": _("Google Antigravity plan (Sign in with Google, no API key)"),
		"authType": "plan",
		"models": [
			_model(
				"gemini-4-neon",
				_(
					"Gemini 4 Neon via your Google Antigravity plan. Google's flagship vision "
					"and reasoning model. Requires a paid Google AI Pro, Ultra, Team or Enterprise plan."
				),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_XHIGH_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-4-carbon",
				_(
					"Gemini 4 Carbon via your Google Antigravity plan. Frontier Google vision "
					"model on paid Google AI Pro, Ultra, Team and Enterprise plans."
				),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-helium",
				_(
					"Gemini Helium via your Google Antigravity plan. Fast, high-efficiency "
					"Google vision model available on all plans including Free and Plus."
				),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_XHIGH_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-4-hydrogen",
				_(
					"Gemini 4 Hydrogen via your Google Antigravity plan. Fast everyday Google "
					"vision model available on all plans."
				),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_XHIGH_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.8-flash",
				_("Gemini 3.8 Flash via your Google Antigravity plan, where enabled for your account."),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"gemini-3.1-pro",
				_("Gemini 3.1 Pro via your Google Antigravity plan, where enabled for your account."),
				temperature=False,
				effort="antigravity",
				effortValues=_ANTIGRAVITY_BASIC_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
		],
	},
	"cohere": {
		"label": _("Cohere (Command, API key)"),
		"keyOption": "cohereApiKey",
		"keyLabel": _("&Cohere API key:"),
		"models": [
			_model("command-a-plus-05-2026", _("Command A Plus. Cohere's most capable Command model.")),
			_model("command-a-03-2025", _("Command A. The previous flagship, and still fast.")),
			_model("command-r-plus-08-2024", _("Command R Plus, tuned for retrieval and reasoning.")),
			_model("command-r-08-2024", _("A smaller and faster Command R.")),
		],
	},
	"openrouter": {
		"label": _("OpenRouter (models from many companies, one API key)"),
		"keyOption": "openrouterApiKey",
		"keyLabel": _("Ope&nRouter API key:"),
		"models": [
			_model(
				"openrouter/auto",
				_("Auto Router. OpenRouter picks a suitable model for each request. A good choice if unsure."),
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"anthropic/claude-opus-5.5",
				_("Claude Opus 5.5 from Anthropic, through OpenRouter."),
				temperature=False,
				effort="openrouter",
				effortValues=("low", "medium", "high", "xhigh", "max"),
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"anthropic/claude-sonnet-5.5",
				_("Claude Sonnet 5.5 from Anthropic, through OpenRouter. Quicker and cheaper than Opus."),
				temperature=False,
				effort="openrouter",
				effortValues=("low", "medium", "high", "xhigh", "max"),
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"openai/gpt-5.6-terra",
				_("GPT-5.6 Terra from OpenAI, through OpenRouter."),
				temperature=False,
				effort="openrouter",
				effortValues=_OPENAI_FULL_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"google/gemini-3.8-flash",
				_("Gemini 3.8 Flash from Google, through OpenRouter. Fast and inexpensive."),
				effort="openrouter",
				effortValues=_GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"x-ai/grok-4.7",
				_("Grok 4.7 from xAI, through OpenRouter."),
				effort="openrouter",
				effortValues=_XAI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"deepseek/deepseek-v4.1-flash",
				_("DeepSeek V4.1 Flash, through OpenRouter. Very cheap, and good at reasoning."),
				effort="openrouter",
				effortValues=("none", "low", "high", "max"),
				minTokens=_REASONING_FLOOR,
			),
			_model(
				"meta-llama/llama-4-maverick",
				_("Llama 4 Maverick from Meta, through OpenRouter. Does not reason, so answers quickly."),
			),
			_model(
				"openrouter/free",
				_("Free Models Router. Uses whichever free model is available. Costs nothing, but is slower and limited."),
				minTokens=_REASONING_FLOOR,
			),
		],
	},
}

#: Fixed ordering for the service list, so the panel never reshuffles itself.
PROVIDER_ORDER: List[str] = [
	"openai",
	"chatgpt",
	"anthropic",
	"xai",
	"gemini",
	"antigravity",
	"cohere",
	"openrouter",
]

#: Dynamic catalogues downloaded at runtime for OpenRouter, Antigravity and ChatGPT.
_openRouterCatalog: Dict[str, Dict[str, Any]] = {}
_antigravityCatalog: Dict[str, Dict[str, Any]] = {}
_chatGptCatalog: Dict[str, Dict[str, Any]] = {}


def getProvider(serviceId: str) -> Dict[str, Any]:
	"""Return the provider record for ``serviceId``, falling back to OpenAI."""
	return PROVIDERS.get(serviceId) or PROVIDERS["openai"]


def isPlanProvider(serviceId: str) -> bool:
	"""Whether ``serviceId`` authenticates through a subscription plan rather than an API key."""
	return getProvider(serviceId).get("authType") == "plan"


def _getDynamicCatalog(serviceId: str) -> Dict[str, Dict[str, Any]]:
	if serviceId == "openrouter":
		return _openRouterCatalog
	if serviceId == "antigravity":
		return _antigravityCatalog
	if serviceId == "chatgpt":
		return _chatGptCatalog
	return {}


def getModelIds(serviceId: str) -> List[str]:
	"""Return the identifiers of every model offered by ``serviceId``.

	For plan services (ChatGPT and Antigravity), once the live list for the
	user's account has been loaded, show that exact live list in server order
	so retired or ineligible models are never picked ahead of live ones.
	"""
	catalog = _getDynamicCatalog(serviceId)
	if serviceId in ("chatgpt", "antigravity") and catalog:
		return list(catalog.keys())
	ids = [entry["id"] for entry in getProvider(serviceId)["models"]]
	if catalog:
		ids.extend(sorted(identifier for identifier in catalog if identifier not in ids))
	return ids


def findModel(serviceId: str, modelId: str) -> Dict[str, Any]:
	"""Look ``modelId`` up in ``serviceId``."""
	catalog = _getDynamicCatalog(serviceId)
	if serviceId in ("chatgpt", "antigravity") and modelId in catalog:
		return catalog[modelId]
	for entry in getProvider(serviceId)["models"]:
		if entry["id"] == modelId:
			return entry
	if modelId in catalog:
		return catalog[modelId]
	if serviceId == "openrouter":
		return _model(
			modelId,
			_("A model the add-on has no details for yet. Load the full model list to see a description."),
			effort="openrouter",
			effortValues=EFFORT_LEVELS,
			known=False,
		)
	if serviceId == "antigravity":
		return _model(
			modelId,
			_("A Google Antigravity model selected for your plan."),
			temperature=False,
			effort="antigravity",
			effortValues=_ANTIGRAVITY_XHIGH_EFFORT,
			known=False,
		)
	if serviceId == "chatgpt":
		return _model(
			modelId,
			_("A ChatGPT plan model."),
			temperature=False,
			effort="openai",
			effortValues=_OPENAI_BASIC_EFFORT,
			known=False,
		)
	return _model(modelId, _("A custom model. The add-on has no description for it."), known=False)


def _formatPrice(perToken: Any) -> Optional[str]:
	"""Turn OpenRouter's price per token into dollars per million tokens."""
	try:
		value = float(perToken) * 1000000
	except (TypeError, ValueError):
		return None
	if value < 0:
		return None
	if value == 0:
		return "0"
	return ("{0:.2f}" if value >= 0.1 else "{0:.3f}").format(value)


def _describeCatalogEntry(entry: Dict[str, Any], reasons: bool) -> str:
	"""Write a one paragraph description of an OpenRouter catalogue entry."""
	parts = [str(entry.get("name") or entry.get("id") or "").strip() + "."]
	pricing = entry.get("pricing") or {}
	inputPrice = _formatPrice(pricing.get("prompt"))
	outputPrice = _formatPrice(pricing.get("completion"))
	if inputPrice == "0" and outputPrice == "0":
		parts.append(_("Free to use."))
	elif inputPrice is not None and outputPrice is not None:
		parts.append(
			_("Costs {input} dollars per million tokens read and {output} per million written.").format(
				input=inputPrice, output=outputPrice
			)
		)
	if reasons:
		parts.append(_("Reasons before answering."))
	context = entry.get("context_length")
	if isinstance(context, int) and context > 0:
		parts.append(
			_("Reads up to {count} tokens at once.").format(count="{0:,}".format(context))
		)
	summary = str(entry.get("description") or "").strip()
	if summary:
		firstSentence = re.split(r"(?<=[.!?])\s", summary, maxsplit=1)[0]
		if len(firstSentence) > 240:
			firstSentence = firstSentence[:237].rstrip() + "..."
		parts.append(firstSentence)
	return " ".join(part for part in parts if part)


def catalogEntryToModel(entry: Any) -> Optional[Dict[str, Any]]:
	"""Convert one OpenRouter catalogue entry into the add-on's model record."""
	if not isinstance(entry, dict):
		return None
	identifier = entry.get("id")
	if not isinstance(identifier, str) or not identifier or identifier.endswith(":batch"):
		return None
	architecture = entry.get("architecture") or {}
	outputs = architecture.get("output_modalities")
	if isinstance(outputs, list) and "text" not in outputs:
		return None
	endpoints = entry.get("endpoints")
	if isinstance(endpoints, list) and endpoints and "/api/v1/chat/completions" not in endpoints:
		return None
	parameters = entry.get("supported_parameters") or []
	reasoning = entry.get("reasoning") if isinstance(entry.get("reasoning"), dict) else {}
	reasons = bool(reasoning) or "reasoning" in parameters
	efforts = tuple(
		value for value in EFFORT_LADDER if value in (reasoning.get("supported_efforts") or ())
	)
	if reasons and not efforts:
		efforts = ("low", "medium", "high")
	return _model(
		identifier,
		_describeCatalogEntry(entry, reasons),
		temperature=("temperature" in parameters) if parameters else True,
		effort="openrouter" if reasons else None,
		effortValues=efforts,
		minTokens=_REASONING_FLOOR if reasons else 0,
	)


def fetchOpenRouterCatalog(timeout: int) -> Dict[str, Dict[str, Any]]:
	"""Download OpenRouter's public model list and remember it for this session."""
	global _openRouterCatalog
	response = getJson(OPENROUTER_MODELS_URL, {}, timeout)
	entries = response.get("data") if isinstance(response, dict) else None
	if not isinstance(entries, list):
		raise AiAssistantError(_("OpenRouter sent a model list that could not be understood."))
	catalog: Dict[str, Dict[str, Any]] = {}
	for entry in entries:
		model = catalogEntryToModel(entry)
		if model:
			catalog[model["id"]] = model
	if not catalog:
		raise AiAssistantError(_("OpenRouter sent an empty model list."))
	_openRouterCatalog = catalog
	return catalog


def fetchAntigravityCatalog(configuredPath: str, timeout: int) -> Dict[str, Dict[str, Any]]:
	"""Fetch the models enabled on the user's signed-in Antigravity plan."""
	global _antigravityCatalog
	try:
		entries = planAuth.fetchAntigravityModels(configuredPath, timeout=timeout)
	except planAuth.PlanAuthError as e:
		raise AiAssistantError(str(e))
	catalog: Dict[str, Dict[str, Any]] = {}
	for slug, label in entries:
		catalog[slug] = _model(
			slug,
			_("{label}. Available on your signed-in Google Antigravity plan.").format(label=label),
			temperature=False,
			effort="antigravity",
			effortValues=_ANTIGRAVITY_XHIGH_EFFORT,
			minTokens=_REASONING_FLOOR,
		)
	_antigravityCatalog = catalog
	return catalog


def fetchChatGptCatalog(
	tokenPath: str,
	timeout: int,
	authMode: str = "auto",
	codexPath: str = "",
) -> Dict[str, Dict[str, Any]]:
	"""Fetch the models available to the signed-in ChatGPT plan account."""
	global _chatGptCatalog
	try:
		entries = planAuth.fetchChatGptPlanModels(
			tokenPath,
			authMode=authMode,
			codexPath=codexPath,
			timeout=timeout,
		)
	except planAuth.PlanAuthError as e:
		raise AiAssistantError(str(e))
	if not entries:
		raise AiAssistantError(_("ChatGPT returned no models for this account."))
	catalog: Dict[str, Dict[str, Any]] = {}
	for entry in entries:
		modelId = entry["id"]
		display = entry.get("displayName") or modelId
		descText = entry.get("description") or ""
		modalities = entry.get("modalities") or ()
		parts = ["{0}.".format(display)]
		if descText:
			parts.append(descText)
		if "image" in modalities:
			parts.append(_("Supports images."))
		parts.append(_("Available on your signed-in ChatGPT plan."))
		efforts = tuple(v for v in (entry.get("efforts") or ()) if v in EFFORT_LADDER)
		if not efforts:
			efforts = _OPENAI_FULL_EFFORT
		catalog[modelId] = _model(
			modelId,
			" ".join(parts),
			temperature=False,
			effort="openai",
			effortValues=efforts,
			minTokens=_REASONING_FLOOR,
		)
	_chatGptCatalog = catalog
	return catalog


def resolveOpenRouterModel(modelInfo: Dict[str, Any], timeout: int) -> Dict[str, Any]:
	"""Fill in what the add-on knows about an OpenRouter model typed by hand."""
	if modelInfo.get("known"):
		return modelInfo
	if not _openRouterCatalog:
		try:
			fetchOpenRouterCatalog(min(timeout, 30))
		except AiAssistantError:
			log.debugWarning("AI Assistant: could not load the OpenRouter catalogue", exc_info=True)
			return modelInfo
	return _openRouterCatalog.get(modelInfo["id"]) or modelInfo


def cleanMarkdown(text: str) -> str:
	"""Strip markdown syntax while keeping the words a screen reader must read."""
	if not text:
		return ""
	text = re.sub(r"```[^\n`]*\n(.*?)```", r"\1", text, flags=re.DOTALL)
	text = text.replace("```", "")
	text = re.sub(r"`([^`]*)`", r"\1", text)
	text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
	text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
	text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
	text = re.sub(r"^\s{0,3}>\s?", "", text, flags=re.MULTILINE)
	text = re.sub(r"^\s{0,3}([*_-])(\s*\1){2,}\s*$", "", text, flags=re.MULTILINE)
	text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"___(.+?)___", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"^(\s*)[*+-]\s+", r"\1", text, flags=re.MULTILINE)
	text = re.sub(r"^\s*\|?[\s:|-]{5,}\|?\s*$", "", text, flags=re.MULTILINE)
	text = re.sub(r"^[ \t]*\|(.*?)\|?[ \t]*$", lambda m: ", ".join(
		cell.strip() for cell in m.group(1).split("|")
	), text, flags=re.MULTILINE)
	return text


def tidyWhitespace(text: str) -> str:
	"""Collapse the runs of blank lines and spaces that make speech drag."""
	text = text.replace("\r\n", "\n").replace("\r", "\n")
	text = re.sub(r"[ \t]+\n", "\n", text)
	text = re.sub(r"\n{3,}", "\n\n", text)
	text = re.sub(r"[ \t]{3,}", "  ", text)
	return text.strip()


def buildPrompt(template: str, text: str) -> str:
	"""Combine the user's prompt template with the text they selected."""
	template = (template or "").strip()
	if not template:
		return text
	if TEXT_PLACEHOLDER in template:
		return template.replace(TEXT_PLACEHOLDER, text)
	return "{0}\n\n{1}".format(template, text)


def buildQuestionPrompt(question: str, text: Optional[str]) -> str:
	"""Combine a typed question with the text it is about, if there is any."""
	question = question.strip()
	if not text:
		return question
	return '{0}\n\n"""\n{1}\n"""'.format(question, text)


def buildImagePrompt(customImagePrompt: str, sourceLabel: str = "") -> str:
	"""Build the prompt sent alongside a captured focused image."""
	base = (customImagePrompt or "").strip() or DEFAULT_IMAGE_PROMPT
	label = (sourceLabel or "").strip()
	if label and label.lower() not in ("focused image", "focused item", "displayed image", "clipboard image"):
		return _("{prompt}\n\nContext label from screen reader: {label}").format(
			prompt=base, label=label
		)
	return base


def buildScreenPrompt(customImagePrompt: str, sourceLabel: str = "") -> str:
	"""Build the prompt sent alongside a full-screen screenshot."""
	base = (customImagePrompt or "").strip() or DEFAULT_SCREEN_PROMPT
	label = (sourceLabel or "").strip()
	if label and label.lower() != "full screen":
		return _("{prompt}\n\nActive window context: {label}").format(
			prompt=base, label=label
		)
	return base


def resolveOutputTokens(modelInfo: Dict[str, Any], configured: int) -> int:
	"""Raise the configured budget to the model's floor when it has one."""
	return max(int(configured), int(modelInfo.get("minTokens") or 0))


def _extractErrorMessage(payload: Any) -> str:
	"""Pull a human readable message out of an error body from any provider."""
	if isinstance(payload, (dict, list)):
		parsed = payload
		raw = json.dumps(payload)
	else:
		raw = str(payload or "")
		try:
			parsed = json.loads(raw)
		except (ValueError, TypeError):
			return raw.strip()
	if isinstance(parsed, list) and parsed:
		parsed = parsed[0]
	if not isinstance(parsed, dict):
		return raw.strip()
	error = parsed.get("error")
	if isinstance(error, dict):
		message = str(error.get("message") or error.get("status") or "")
		metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
		upstream = metadata.get("raw")
		if upstream:
			inner = _extractErrorMessage(upstream) if not isinstance(upstream, str) else upstream
			try:
				inner = _extractErrorMessage(json.loads(inner))
			except (ValueError, TypeError):
				pass
			if inner and inner.strip():
				message = inner.strip()
		provider = metadata.get("provider_name")
		if message and provider:
			message = _("{message} (reported by {provider})").format(message=message, provider=provider)
		if message:
			return message
	elif isinstance(error, str) and error:
		return error
	for key in ("message", "detail", "reason"):
		value = parsed.get(key)
		if isinstance(value, str) and value:
			return value
	return raw.strip()


def _withDetail(sentence: str, detail: str) -> str:
	"""Append the service's own explanation to one of our sentences."""
	detail = (detail or "").strip()
	if not detail:
		return sentence
	if len(detail) > 300:
		detail = detail[:297].rstrip() + "..."
	return "{0} {1}".format(sentence, detail)


def _raiseForHttpError(code: int, message: str):
	"""Translate an HTTP failure into a sentence worth speaking aloud."""
	if code == 401:
		raise AiAssistantError(
			_("The API key was rejected. Check it in the AI Assistant settings.")
		)
	if code == 402:
		raise AiAssistantError(_withDetail(
			_("Your account does not have enough credit. Add credit, or lower the maximum response length."),
			message,
		))
	if code == 403:
		raise AiAssistantError(_withDetail(
			_("Access denied. This key may not be allowed to use the selected model."),
			message,
		))
	if code == 404:
		raise AiAssistantError(_withDetail(
			_("The model was not found. Choose another model, or check the custom model name."),
			message,
		))
	if code == 408:
		raise AiAssistantError(
			_("The request timed out. Try a longer timeout in settings, or a shorter selection.")
		)
	if code == 429:
		raise AiAssistantError(_withDetail(
			_("Rate limit or quota reached. Wait a moment, or check your account credit."),
			message,
		))
	if code >= 500:
		raise AiAssistantError(_withDetail(
			_("The AI service reported a server error. Please try again shortly."),
			message,
		))
	raise AiAssistantError(
		_("The AI service returned an error {code}. {message}").format(
			code=code, message=message or _("No further detail was given.")
		)
	)


def _sendRequest(request: urllib.request.Request, timeout: int) -> Any:
	"""Send ``request`` and decode the JSON reply."""
	request.add_header("Accept", "application/json")
	request.add_header("User-Agent", USER_AGENT)
	try:
		with urllib.request.urlopen(request, timeout=timeout) as response:
			raw = response.read()
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		_raiseForHttpError(e.code, _extractErrorMessage(detail) if detail else "")
	except (socket.timeout, TimeoutError):
		raise AiAssistantError(
			_("The request timed out. Try a longer timeout in settings, or a shorter selection.")
		)
	except urllib.error.URLError as e:
		reason = getattr(e, "reason", e)
		if isinstance(reason, (socket.timeout, TimeoutError)):
			raise AiAssistantError(
				_("The request timed out. Try a longer timeout in settings, or a shorter selection.")
			)
		raise AiAssistantError(
			_("Could not reach the AI service. Check your internet connection. {reason}").format(
				reason=reason
			)
		)
	try:
		return json.loads(raw.decode("utf-8", "replace"))
	except ValueError:
		raise AiAssistantError(_("The AI service sent a reply that could not be understood."))


def postJson(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
	"""POST ``payload`` as JSON and return the decoded reply."""
	body = json.dumps(payload).encode("utf-8")
	requestHeaders = dict(headers)
	requestHeaders.setdefault("Content-Type", "application/json")
	request = urllib.request.Request(url, data=body, headers=requestHeaders, method="POST")
	response = _sendRequest(request, timeout)
	if not isinstance(response, dict):
		raise AiAssistantError(_("The AI service sent a reply that could not be understood."))
	if response.get("error") and not (response.get("choices") or response.get("content")):
		raise AiAssistantError(_withDetail(
			_("The AI service could not answer."),
			_extractErrorMessage(response),
		))
	return response


def postStream(
	url: str,
	headers: Dict[str, str],
	payload: Dict[str, Any],
	timeout: int,
	parser: Callable,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
	"""POST ``payload`` and parse an SSE stream via ``parser``."""
	body = json.dumps(payload).encode("utf-8")
	requestHeaders = dict(headers)
	requestHeaders.setdefault("Content-Type", "application/json")
	requestHeaders["Accept"] = "text/event-stream"
	requestHeaders["User-Agent"] = USER_AGENT
	request = urllib.request.Request(url, data=body, headers=requestHeaders, method="POST")
	try:
		with urllib.request.urlopen(request, timeout=timeout) as response:
			return parser(response, onDelta=onDelta, isCancelled=isCancelled)
	except InterruptedError:
		raise AiAssistantError(_("Request cancelled."))
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		_raiseForHttpError(e.code, _extractErrorMessage(detail) if detail else "")
	except (socket.timeout, TimeoutError):
		raise AiAssistantError(
			_("The request timed out. Try a longer timeout in settings, or a shorter selection.")
		)
	except urllib.error.URLError as e:
		reason = getattr(e, "reason", e)
		if isinstance(reason, (socket.timeout, TimeoutError)):
			raise AiAssistantError(
				_("The request timed out. Try a longer timeout in settings, or a shorter selection.")
			)
		raise AiAssistantError(
			_("Could not reach the AI service. Check your internet connection. {reason}").format(
				reason=reason
			)
		)


def getJson(url: str, headers: Dict[str, str], timeout: int) -> Any:
	"""GET ``url`` and return the decoded reply."""
	request = urllib.request.Request(url, headers=dict(headers), method="GET")
	return _sendRequest(request, timeout)


def _joinTextParts(parts: List[str]) -> str:
	"""Join the non empty fragments of a multi block reply."""
	return "\n".join(part for part in parts if part and part.strip()).strip()


def _readChatCompletion(response: Dict[str, Any]) -> str:
	"""Extract the answer from an OpenAI style chat completions reply."""
	choices = response.get("choices") or []
	if not choices:
		raise AiAssistantError(_("The AI service returned no answer."))
	choice = choices[0]
	message = choice.get("message") or {}
	content = message.get("content")
	if isinstance(content, list):
		content = _joinTextParts([
			block.get("text", "") for block in content if isinstance(block, dict)
		])
	content = (content or "").strip()
	if not content:
		if choice.get("error"):
			raise AiAssistantError(_withDetail(
				_("The AI service could not answer."),
				_extractErrorMessage({"error": choice["error"]}),
			))
		if choice.get("finish_reason") == "length":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		refusal = message.get("refusal")
		if refusal:
			raise AiAssistantError(
				_("The model declined to answer. {reason}").format(reason=refusal)
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	return content


def _hasAudioAttachment(messages: List[Dict[str, Any]]) -> bool:
	return any(bool(m.get("audio")) for m in messages)


def _openAiMessages(systemPrompt: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	"""Format text, image and audio messages in OpenAI chat completions shape."""
	result: List[Dict[str, Any]] = []
	if systemPrompt:
		result.append({"role": "system", "content": systemPrompt})
	for message in messages:
		images = message.get("images") or []
		audio = message.get("audio") or []
		if not images and not audio:
			result.append({"role": message["role"], "content": message["content"]})
			continue
		contentParts: List[Dict[str, Any]] = []
		if message.get("content"):
			contentParts.append({"type": "text", "text": message["content"]})
		for img in images:
			if isinstance(img, dict) and img.get("data"):
				mime = img.get("mimeType") or "image/png"
				contentParts.append({
					"type": "image_url",
					"image_url": {"url": "data:{0};base64,{1}".format(mime, img["data"])},
				})
		for clip in audio:
			if isinstance(clip, dict) and clip.get("data"):
				contentParts.append({
					"type": "input_audio",
					"input_audio": {
						"data": clip["data"],
						"format": clip.get("format") or "mp3",
					},
				})
		result.append({"role": message["role"], "content": contentParts})
	return result


def callOpenAiCompatible(
	url: str,
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call any service that speaks the OpenAI chat completions protocol."""
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"messages": _openAiMessages(systemPrompt, messages),
		modelInfo["tokenParam"]: resolveOutputTokens(modelInfo, settings["maxTokens"]),
	}
	if modelInfo["temperature"]:
		payload["temperature"] = settings["temperature"]
	if modelInfo["effort"] == "openai":
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			payload["reasoning_effort"] = effort
	headers = {"Authorization": "Bearer {0}".format(apiKey)}
	if onDelta is not None:
		payload["stream"] = True
		streamed = postStream(
			url,
			headers,
			payload,
			settings["requestTimeout"],
			streaming.parseOpenAiChatSseStream,
			onDelta=onDelta,
			isCancelled=isCancelled,
		)
		if streamed["error"]:
			raise AiAssistantError(_withDetail(
				_("The AI service could not answer."),
				_extractErrorMessage({"error": streamed["error"]}),
			))
		if streamed["text"]:
			return streamed["text"]
		if streamed["finishReason"] == "length":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	response = postJson(url, headers, payload, settings["requestTimeout"])
	return _readChatCompletion(response)


def callOpenRouter(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call OpenRouter, which relays the request to the model's own provider."""
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"messages": _openAiMessages(systemPrompt, messages),
		"max_tokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
	}
	if modelInfo["temperature"]:
		payload["temperature"] = settings["temperature"]
	if modelInfo["effort"] == "openrouter":
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			payload["reasoning"] = {"effort": effort, "exclude": True}
	headers = {
		"Authorization": "Bearer {0}".format(apiKey),
		"HTTP-Referer": ADDON_URL,
		"X-Title": "Genius AI Assistant for NVDA",
	}
	if onDelta is not None:
		payload["stream"] = True
		streamed = postStream(
			OPENROUTER_CHAT_URL,
			headers,
			payload,
			settings["requestTimeout"],
			streaming.parseOpenAiChatSseStream,
			onDelta=onDelta,
			isCancelled=isCancelled,
		)
		if streamed["error"]:
			raise AiAssistantError(_withDetail(
				_("The AI service could not answer."),
				_extractErrorMessage({"error": streamed["error"]}),
			))
		if streamed["text"]:
			return streamed["text"]
		if streamed["finishReason"] == "length":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	response = postJson(OPENROUTER_CHAT_URL, headers, payload, settings["requestTimeout"])
	return _readChatCompletion(response)


def _anthropicMessages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	"""Format text and image messages for Anthropic's messages API."""
	if _hasAudioAttachment(messages):
		raise AiAssistantError(
			_(
				"Anthropic does not accept audio files directly. Switch to Google Antigravity, "
				"Google Gemini, ChatGPT plan (gpt-6.3-astra), OpenAI, or OpenRouter for audio."
			)
		)
	formatted: List[Dict[str, Any]] = []
	for message in messages:
		images = message.get("images") or []
		if not images:
			formatted.append({"role": message["role"], "content": message["content"]})
			continue
		blocks: List[Dict[str, Any]] = []
		for img in images:
			if isinstance(img, dict) and img.get("data"):
				blocks.append({
					"type": "image",
					"source": {
						"type": "base64",
						"media_type": img.get("mimeType") or "image/png",
						"data": img["data"],
					},
				})
		if message.get("content"):
			blocks.append({"type": "text", "text": message["content"]})
		formatted.append({"role": message["role"], "content": blocks})
	return formatted


def callAnthropic(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call the Anthropic messages API."""
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"max_tokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
		"messages": _anthropicMessages(messages),
	}
	if systemPrompt:
		payload["system"] = systemPrompt
	if modelInfo["temperature"]:
		payload["temperature"] = settings["temperature"]
	if modelInfo["effort"] == "anthropic":
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			payload["output_config"] = {"effort": effort}
	headers = {"x-api-key": apiKey, "anthropic-version": "2023-06-01"}
	if onDelta is not None:
		payload["stream"] = True
		streamed = postStream(
			"https://api.anthropic.com/v1/messages",
			headers,
			payload,
			settings["requestTimeout"],
			streaming.parseAnthropicSseStream,
			onDelta=onDelta,
			isCancelled=isCancelled,
		)
		if streamed["error"]:
			raise AiAssistantError(_withDetail(
				_("The AI service could not answer."),
				_extractErrorMessage({"error": streamed["error"]}),
			))
		if streamed["stopReason"] == "refusal":
			raise AiAssistantError(_("The model declined to answer this request."))
		if streamed["text"]:
			return streamed["text"]
		if streamed["stopReason"] == "max_tokens":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	response = postJson("https://api.anthropic.com/v1/messages", headers, payload, settings["requestTimeout"])
	if response.get("stop_reason") == "refusal":
		raise AiAssistantError(_("The model declined to answer this request."))
	blocks = response.get("content") or []
	if isinstance(blocks, str):
		return blocks.strip()
	text = _joinTextParts([
		block.get("text", "")
		for block in blocks
		if isinstance(block, dict) and block.get("type") == "text"
	])
	if not text:
		if response.get("stop_reason") == "max_tokens":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	return text


def _geminiContents(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	"""Format text, image and audio messages for Gemini generateContent."""
	contents: List[Dict[str, Any]] = []
	for message in messages:
		parts: List[Dict[str, Any]] = []
		if message.get("content"):
			parts.append({"text": message["content"]})
		for img in message.get("images") or ():
			if isinstance(img, dict) and img.get("data"):
				parts.append({
					"inline_data": {
						"mime_type": img.get("mimeType") or "image/png",
						"data": img["data"],
					}
				})
		for clip in message.get("audio") or ():
			if isinstance(clip, dict) and clip.get("data"):
				parts.append({
					"inline_data": {
						"mime_type": clip.get("mimeType") or "audio/mpeg",
						"data": clip["data"],
					}
				})
		contents.append({
			"role": "model" if message["role"] == "assistant" else "user",
			"parts": parts or [{"text": ""}],
		})
	return contents


def callGemini(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call the Google Gemini generateContent or streamGenerateContent endpoint."""
	generationConfig: Dict[str, Any] = {
		"temperature": settings["temperature"],
		"maxOutputTokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
	}
	if modelInfo["effort"] == "gemini":
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			generationConfig["thinkingConfig"] = {"thinkingLevel": effort}
	payload: Dict[str, Any] = {
		"contents": _geminiContents(messages),
		"generationConfig": generationConfig,
	}
	if systemPrompt:
		payload["systemInstruction"] = {"parts": [{"text": systemPrompt}]}
	quotedModel = urllib.parse.quote(modelInfo["id"], safe="")
	headers = {"x-goog-api-key": apiKey}
	if onDelta is not None:
		streamUrl = "https://generativelanguage.googleapis.com/v1beta/models/{0}:streamGenerateContent?alt=sse".format(
			quotedModel
		)
		streamed = postStream(
			streamUrl,
			headers,
			payload,
			settings["requestTimeout"],
			streaming.parseGeminiSseStream,
			onDelta=onDelta,
			isCancelled=isCancelled,
		)
		if streamed["blockReason"]:
			raise AiAssistantError(
				_("Google blocked this request. Reason: {reason}").format(reason=streamed["blockReason"])
			)
		if streamed["text"]:
			return streamed["text"]
		if streamed["finishReason"] == "SAFETY":
			raise AiAssistantError(_("Google blocked the answer for safety reasons."))
		if streamed["finishReason"] == "MAX_TOKENS":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	url = "https://generativelanguage.googleapis.com/v1beta/models/{0}:generateContent".format(quotedModel)
	response = postJson(url, headers, payload, settings["requestTimeout"])
	feedback = response.get("promptFeedback") or {}
	if feedback.get("blockReason"):
		raise AiAssistantError(
			_("Google blocked this request. Reason: {reason}").format(reason=feedback["blockReason"])
		)
	candidates = response.get("candidates") or []
	if not candidates:
		raise AiAssistantError(_("The AI service returned no answer."))
	candidate = candidates[0]
	parts = (candidate.get("content") or {}).get("parts") or []
	text = _joinTextParts([
		part.get("text", "") for part in parts if isinstance(part, dict) and not part.get("thought")
	])
	if not text:
		finishReason = candidate.get("finishReason")
		if finishReason == "SAFETY":
			raise AiAssistantError(_("Google blocked the answer for safety reasons."))
		if finishReason == "MAX_TOKENS":
			raise AiAssistantError(
				_("The answer was cut off before any text was produced. Raise the maximum response length.")
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	return text


def callCohere(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
) -> str:
	"""Call the Cohere version 2 chat API."""
	if _hasAudioAttachment(messages):
		raise AiAssistantError(
			_(
				"Cohere does not accept audio files directly. Switch to Google Antigravity, "
				"Google Gemini, ChatGPT plan (gpt-6.3-astra), OpenAI, or OpenRouter for audio."
			)
		)
	payload = {
		"model": modelInfo["id"],
		"messages": _openAiMessages(systemPrompt, messages),
		"max_tokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
		"temperature": settings["temperature"],
	}
	response = postJson(
		"https://api.cohere.com/v2/chat",
		{"Authorization": "Bearer {0}".format(apiKey)},
		payload,
		settings["requestTimeout"],
	)
	message = response.get("message") or {}
	content = message.get("content")
	if isinstance(content, list):
		text = _joinTextParts([
			block.get("text", "") for block in content if isinstance(block, dict)
		])
	elif isinstance(content, str):
		text = content.strip()
	else:
		text = str(response.get("text") or "").strip()
	if not text:
		raise AiAssistantError(_("The AI service returned an empty answer."))
	return text


def callAntigravity(
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call the user's Google Antigravity plan via official ``agy acp``."""
	effort = resolveEffort(modelInfo, settings["reasoningEffort"])
	try:
		return planAuth.callAntigravityAcp(
			modelId=modelInfo["id"],
			effort=effort,
			systemPrompt=systemPrompt,
			messages=messages,
			timeout=settings["requestTimeout"],
			configuredPath=settings.get("antigravityCliPath") or "",
			isCancelled=isCancelled,
			onDelta=onDelta,
		)
	except planAuth.PlanAuthError as e:
		raise AiAssistantError(str(e))


def callChatGpt(
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Call the user's ChatGPT plan via Sign in with ChatGPT OAuth or Codex CLI."""
	effort = resolveEffort(modelInfo, settings["reasoningEffort"])
	try:
		return planAuth.callChatGptPlan(
			tokenPath=settings.get("chatgptTokenPath") or getChatGptTokenPath(),
			authMode=settings.get("chatgptAuthMode") or "auto",
			modelId=modelInfo["id"],
			effort=effort,
			systemPrompt=systemPrompt,
			messages=messages,
			timeout=settings["requestTimeout"],
			codexPath=settings.get("codexCliPath") or "",
			isCancelled=isCancelled,
			onDelta=onDelta,
		)
	except planAuth.PlanAuthError as e:
		raise AiAssistantError(str(e))


def requestCompletion(
	serviceId: str,
	modelInfo: Dict[str, Any],
	apiKey: str,
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	settings: Dict[str, Any],
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Dispatch one text or multimodal completion request to the configured provider."""
	if serviceId == "openai":
		return callOpenAiCompatible(
			"https://api.openai.com/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			messages,
			settings,
			isCancelled=isCancelled,
			onDelta=onDelta,
		)
	if serviceId == "chatgpt":
		return callChatGpt(
			modelInfo, systemPrompt, messages, settings, isCancelled=isCancelled, onDelta=onDelta
		)
	if serviceId == "xai":
		return callOpenAiCompatible(
			"https://api.x.ai/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			messages,
			settings,
			isCancelled=isCancelled,
			onDelta=onDelta,
		)
	if serviceId == "openrouter":
		return callOpenRouter(
			apiKey, modelInfo, systemPrompt, messages, settings, isCancelled=isCancelled, onDelta=onDelta
		)
	if serviceId == "anthropic":
		return callAnthropic(
			apiKey, modelInfo, systemPrompt, messages, settings, isCancelled=isCancelled, onDelta=onDelta
		)
	if serviceId == "gemini":
		return callGemini(
			apiKey, modelInfo, systemPrompt, messages, settings, isCancelled=isCancelled, onDelta=onDelta
		)
	if serviceId == "antigravity":
		return callAntigravity(
			modelInfo, systemPrompt, messages, settings, isCancelled=isCancelled, onDelta=onDelta
		)
	if serviceId == "cohere":
		return callCohere(apiKey, modelInfo, systemPrompt, messages, settings)
	raise AiAssistantError(_("No AI service is configured."))


class Conversation:
	"""One exchange with a model, kept so follow-up questions have context."""

	def __init__(self, serviceId: str, modelInfo: Dict[str, Any], apiKey: str, settings: Dict[str, Any]):
		self.serviceId = serviceId
		self.modelInfo = modelInfo
		self.apiKey = apiKey
		self.settings = settings
		self.messages: List[Dict[str, Any]] = []


def _isAlive(window: Optional[wx.Window]) -> bool:
	"""Whether a wx window still exists. Destroyed wx objects are falsy."""
	try:
		return bool(window)
	except RuntimeError:
		return False


class ResponseWindow(wx.Frame):
	"""A window showing an answer, with a field for follow-up questions."""

	def __init__(self, conversation: Conversation, text: str, onFollowUp: Callable, title: str):
		super(ResponseWindow, self).__init__(
			gui.mainFrame,
			title=title,
			size=(760, 600),
			style=wx.DEFAULT_FRAME_STYLE,
		)
		self.conversation = conversation
		self._onFollowUp = onFollowUp
		self.latestAnswer = text
		panel = wx.Panel(self)
		sizer = wx.BoxSizer(wx.VERTICAL)
		self.outputCtrl = wx.TextCtrl(
			panel,
			value=text,
			style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2,
		)
		self.outputCtrl.SetName(_("AI response"))
		self.outputCtrl.Bind(wx.EVT_KEY_DOWN, self.onOutputKeyDown)
		sizer.Add(self.outputCtrl, proportion=1, flag=wx.EXPAND | wx.ALL, border=8)

		followUpSizer = wx.BoxSizer(wx.HORIZONTAL)
		followUpLabel = wx.StaticText(panel, label=_("Ask a &follow-up question, then press Enter:"))
		self.followUpEdit = wx.TextCtrl(panel, style=wx.TE_PROCESS_ENTER)
		self.followUpEdit.Bind(wx.EVT_TEXT_ENTER, self.onSend)
		self.sendButton = wx.Button(panel, label=_("&Send"))
		self.sendButton.Bind(wx.EVT_BUTTON, self.onSend)
		followUpSizer.Add(followUpLabel, flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=8)
		followUpSizer.Add(self.followUpEdit, proportion=1, flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=8)
		followUpSizer.Add(self.sendButton, flag=wx.ALIGN_CENTER_VERTICAL)
		sizer.Add(followUpSizer, flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=8)

		buttons = wx.BoxSizer(wx.HORIZONTAL)
		self.copyButton = wx.Button(panel, label=_("&Copy answer to clipboard"))
		self.copyButton.Bind(wx.EVT_BUTTON, self.onCopy)
		self.saveButton = wx.Button(panel, label=_("Sa&ve transcript..."))
		self.saveButton.Bind(wx.EVT_BUTTON, self.onSaveTranscript)
		self.closeButton = wx.Button(panel, wx.ID_CLOSE, label=_("Cl&ose"))
		self.closeButton.Bind(wx.EVT_BUTTON, lambda evt: self.Close())
		buttons.Add(self.copyButton, flag=wx.RIGHT, border=8)
		buttons.Add(self.saveButton, flag=wx.RIGHT, border=8)
		buttons.Add(self.closeButton)
		sizer.Add(buttons, flag=wx.ALL | wx.ALIGN_RIGHT, border=8)
		panel.SetSizer(sizer)
		self.Bind(wx.EVT_CHAR_HOOK, self.onCharHook)
		self.Bind(wx.EVT_CLOSE, self.onClose)
		self._streamAnswerStart: Optional[int] = None
		self.outputCtrl.SetInsertionPoint(0)
		self.Centre()
		self.Show()
		self.Raise()
		self.outputCtrl.SetFocus()

	def onCharHook(self, event: wx.KeyEvent):
		if event.GetKeyCode() == wx.WXK_ESCAPE:
			self.Close()
			return
		event.Skip()

	def onOutputKeyDown(self, event: wx.KeyEvent):
		if event.GetKeyCode() == ord("C") and event.ControlDown() and not event.ShiftDown():
			self.onCopy(event)
			return
		event.Skip()

	def onCopy(self, event):
		selectionStart, selectionEnd = self.outputCtrl.GetSelection()
		toCopy = (
			self.outputCtrl.GetStringSelection()
			if selectionEnd > selectionStart
			else self.latestAnswer
		)
		copyToClipboard(toCopy)

	def onSaveTranscript(self, event):
		dialog = wx.FileDialog(
			self,
			message=_("Save AI transcript"),
			defaultFile="ai-response.txt",
			wildcard=_("Text files (*.txt)|*.txt|All files (*.*)|*.*"),
			style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
		)
		try:
			if dialog.ShowModal() != wx.ID_OK:
				return
			path = dialog.GetPath()
		finally:
			dialog.Destroy()
		content = features.formatTranscriptForSave(
			self.GetTitle(),
			self.conversation.modelInfo["id"],
			self.outputCtrl.GetValue(),
		)
		try:
			with open(path, "w", encoding="utf-8") as handle:
				handle.write(content)
		except Exception as e:
			log.error("AI Assistant: could not save transcript", exc_info=True)
			ui.message(_("Could not save transcript. {error}").format(error=e))
			return
		ui.message(_("Transcript saved to {filename}.").format(filename=os.path.basename(path)))

	def onSend(self, event):
		question = self.followUpEdit.GetValue().strip()
		if not question:
			ui.message(_("Type a question first."))
			self.followUpEdit.SetFocus()
			return
		if self._onFollowUp(self, question):
			self.followUpEdit.SetValue("")

	def beginStreamTurn(self, question: Optional[str] = None):
		"""Prepare the output box to receive streamed chunks for a new or follow-up turn."""
		if question:
			heading = _("You asked: {question}").format(question=question)
			self.outputCtrl.AppendText("\n\n{0}\n\n".format(heading))
		self._streamAnswerStart = self.outputCtrl.GetLastPosition()

	def appendStreamChunk(self, chunk: str):
		"""Append one live chunk during streaming."""
		if not chunk:
			return
		if self._streamAnswerStart is None:
			self._streamAnswerStart = self.outputCtrl.GetLastPosition()
		self.outputCtrl.AppendText(chunk)

	def finishStreamTurn(self, finalAnswer: str):
		"""Replace the streamed turn slice with the cleaned final answer and position caret."""
		self.latestAnswer = finalAnswer
		start = self._streamAnswerStart if self._streamAnswerStart is not None else 0
		end = self.outputCtrl.GetLastPosition()
		self.outputCtrl.Replace(start, end, finalAnswer)
		self._streamAnswerStart = None
		self.outputCtrl.SetFocus()
		self.outputCtrl.SetInsertionPoint(start)
		self.outputCtrl.ShowPosition(start)

	def appendAnswer(self, question: str, answer: str):
		"""Add a follow-up and its answer, and move the caret to the answer."""
		self.latestAnswer = answer
		heading = _("You asked: {question}").format(question=question)
		self.outputCtrl.AppendText("\n\n{0}\n\n".format(heading))
		answerStart = self.outputCtrl.GetLastPosition()
		self.outputCtrl.AppendText(answer)
		self.outputCtrl.SetFocus()
		self.outputCtrl.SetInsertionPoint(answerStart)
		self.outputCtrl.ShowPosition(answerStart)

	def onClose(self, event):
		self.Destroy()


class QuickModelDialog(wx.Dialog):
	"""Lightweight dialog to switch text or vision service and model on the fly."""

	def __init__(self, parent: wx.Window, conf):
		super(QuickModelDialog, self).__init__(
			parent,
			title=_("Switch AI service and model"),
			size=(520, 260),
			style=wx.DEFAULT_DIALOG_STYLE,
		)
		self._conf = conf
		self._serviceModels = loadServiceModels(conf)
		sizer = wx.BoxSizer(wx.VERTICAL)
		helper = guiHelper.BoxSizerHelper(self, sizer=sizer)

		self.targetChoice = helper.addLabeledControl(
			_("&Apply to:"),
			wx.Choice,
			choices=[
				_("Text and default service"),
				_("Images, screen and audio (vision service)"),
			],
		)
		self.targetChoice.SetSelection(0)
		self.targetChoice.Bind(wx.EVT_CHOICE, self.onTargetChange)

		self.serviceChoice = helper.addLabeledControl(
			_("AI &service:"),
			wx.Choice,
			choices=[],
		)
		self.serviceChoice.Bind(wx.EVT_CHOICE, self.onServiceChange)

		self.modelChoice = helper.addLabeledControl(
			_("&Model:"),
			wx.Choice,
			choices=[],
		)

		btnSizer = self.CreateButtonSizer(wx.OK | wx.CANCEL)
		if btnSizer:
			sizer.Add(btnSizer, flag=wx.ALL | wx.ALIGN_RIGHT, border=8)
		self.SetSizerAndFit(sizer)
		self._serviceKeys: List[str] = []
		self._modelIds: List[str] = []
		self._reloadForTarget()
		self.CentreOnParent()
		self.serviceChoice.SetFocus()

	def _isVisionTarget(self) -> bool:
		return self.targetChoice.GetSelection() == 1

	def _reloadForTarget(self):
		if self._isVisionTarget():
			self._serviceKeys = [""] + list(PROVIDER_ORDER)
			labels = [_("Same as text service")] + [PROVIDERS[k]["label"] for k in PROVIDER_ORDER]
			current = self._conf["visionService"] if self._conf["visionService"] in PROVIDER_ORDER else ""
		else:
			self._serviceKeys = list(PROVIDER_ORDER)
			labels = [PROVIDERS[k]["label"] for k in PROVIDER_ORDER]
			current = self._conf["apiService"] if self._conf["apiService"] in PROVIDER_ORDER else "openai"
		self.serviceChoice.Set(labels)
		self.serviceChoice.SetSelection(self._serviceKeys.index(current))
		self._reloadModels()

	def _reloadModels(self):
		idx = self.serviceChoice.GetSelection()
		serviceKey = self._serviceKeys[idx] if 0 <= idx < len(self._serviceKeys) else ""
		if not serviceKey:
			self._modelIds = []
			self.modelChoice.Set([_("Uses the main text model")])
			self.modelChoice.SetSelection(0)
			self.modelChoice.Enable(False)
			return
		self.modelChoice.Enable(True)
		self._modelIds = getModelIds(serviceKey)
		self.modelChoice.Set(self._modelIds)
		if self._isVisionTarget():
			saved = self._conf["visionModel"]
		else:
			saved = (self._serviceModels.get(serviceKey) or {}).get("model") or self._conf["selectedModel"]
		if self._modelIds:
			self.modelChoice.SetSelection(self._modelIds.index(saved) if saved in self._modelIds else 0)

	def onTargetChange(self, event):
		self._reloadForTarget()

	def onServiceChange(self, event):
		self._reloadModels()

	def applySelection(self) -> str:
		idx = self.serviceChoice.GetSelection()
		serviceKey = self._serviceKeys[idx] if 0 <= idx < len(self._serviceKeys) else ""
		mIdx = self.modelChoice.GetSelection()
		modelId = self._modelIds[mIdx] if 0 <= mIdx < len(self._modelIds) else ""
		if self._isVisionTarget():
			self._conf["visionService"] = serviceKey
			self._conf["visionModel"] = modelId if serviceKey else ""
			if not serviceKey:
				return _("Vision commands now use the same service and model as text.")
			return _("Vision model set to {model} on {service}.").format(
				model=modelId, service=PROVIDERS[serviceKey]["label"]
			)
		self._conf["apiService"] = serviceKey
		self._conf["selectedModel"] = modelId
		self._conf["customModel"] = ""
		self._serviceModels[serviceKey] = {"model": modelId, "custom": ""}
		self._conf["serviceModels"] = json.dumps(self._serviceModels, sort_keys=True)
		return _("Active model set to {model} on {service}.").format(
			model=modelId, service=PROVIDERS[serviceKey]["label"]
		)


class TextDialog(wx.Dialog):
	"""A plain read only text window, used for the settings explanations."""

	def __init__(self, parent: wx.Window, title: str, text: str):
		super(TextDialog, self).__init__(
			parent, title=title, size=(700, 520), style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER
		)
		sizer = wx.BoxSizer(wx.VERTICAL)
		self.textCtrl = wx.TextCtrl(self, value=text, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2)
		self.textCtrl.SetName(title)
		sizer.Add(self.textCtrl, proportion=1, flag=wx.EXPAND | wx.ALL, border=8)
		closeButton = wx.Button(self, wx.ID_CLOSE, label=_("&Close"))
		closeButton.Bind(wx.EVT_BUTTON, lambda evt: self.EndModal(wx.ID_CLOSE))
		self.SetEscapeId(wx.ID_CLOSE)
		sizer.Add(closeButton, flag=wx.ALL | wx.ALIGN_RIGHT, border=8)
		self.SetSizer(sizer)
		self.textCtrl.SetInsertionPoint(0)
		self.textCtrl.SetFocus()
		self.CentreOnParent()


def copyToClipboard(text: str) -> bool:
	"""Put ``text`` on the clipboard from the main thread and announce the result."""
	if not text:
		ui.message(_("Nothing to copy."))
		return False
	try:
		api.copyToClip(text)
	except Exception:
		log.error("AI Assistant: could not copy the response to the clipboard", exc_info=True)
		ui.message(_("Could not copy to the clipboard."))
		return False
	ui.message(
		_("Response copied to clipboard, {count} characters.").format(count=len(text))
	)
	return True


if hasattr(wx, "Accessible"):

	class _DescribedAccessible(wx.Accessible):
		"""Give a control an accessible description and leave the rest native."""

		def __init__(self, window: wx.Window, description: str):
			super(_DescribedAccessible, self).__init__(window)
			self._description = description

		def GetDescription(self, childId):
			if childId == wx.ACC_SELF:
				return (wx.ACC_OK, self._description)
			return (wx.ACC_NOT_IMPLEMENTED, "")

else:  # pragma: no cover
	_DescribedAccessible = None


def loadServiceModels(conf) -> Dict[str, Dict[str, str]]:
	"""Read the per service model memory, seeding it from older settings."""
	try:
		stored = json.loads(conf["serviceModels"] or "{}")
	except (ValueError, TypeError):
		stored = {}
	result: Dict[str, Dict[str, str]] = {}
	if isinstance(stored, dict):
		for serviceId, entry in stored.items():
			if serviceId in PROVIDERS and isinstance(entry, dict):
				result[serviceId] = {
					"model": str(entry.get("model") or ""),
					"custom": str(entry.get("custom") or ""),
				}
	current = conf["apiService"]
	if current in PROVIDERS and current not in result:
		result[current] = {"model": conf["selectedModel"], "custom": conf["customModel"]}
	return result


class AiAssistantSettingsPanel(settingsDialogs.SettingsPanel):
	"""The AI Assistant category of NVDA's settings dialog."""

	title = _("AI Assistant")
	panelDescription = _(
		"Most settings are explained when they get focus. "
		"Use the Explain these settings button at the end for all the explanations at once."
	)

	def makeSettings(self, settingsSizer):
		helper = guiHelper.BoxSizerHelper(self, sizer=settingsSizer)
		conf = config.conf[CONFIG_SECTION]
		self.modelIds: List[str] = []
		self._explanations: List[Tuple[str, str]] = []
		self._serviceModels = loadServiceModels(conf)
		self._fetching = False
		self._authBusy = False

		serviceLabel = _("AI &service:")
		self.serviceChoice = helper.addLabeledControl(
			serviceLabel,
			wx.Choice,
			choices=[PROVIDERS[key]["label"] for key in PROVIDER_ORDER],
		)
		currentService = conf["apiService"] if conf["apiService"] in PROVIDER_ORDER else "openai"
		self.serviceChoice.SetSelection(PROVIDER_ORDER.index(currentService))
		self.serviceChoice.Bind(wx.EVT_CHOICE, self.onServiceChange)
		self._shownService = currentService
		self._explain(self.serviceChoice, serviceLabel, _(
			"The company or subscription plan whose AI answers your questions and describes images. "
			"Choose Google Antigravity plan or ChatGPT plan to sign in with your subscription without "
			"an API key, or choose an API key provider such as OpenAI, Anthropic, Google, xAI, Cohere "
			"or OpenRouter."
		))

		modelLabel = _("&Model:")
		self.modelChoice = helper.addLabeledControl(modelLabel, wx.Choice, choices=[])
		self.modelChoice.Bind(wx.EVT_CHOICE, self.onModelChange)
		self._explain(self.modelChoice, modelLabel, _(
			"Which model answers. Each service remembers its own model, so switching service and back "
			"keeps your choice. The description field below says what the highlighted model is good at."
		))

		self.modelDescription = helper.addLabeledControl(
			_("Model &description:"),
			wx.TextCtrl,
			style=wx.TE_READONLY | wx.TE_MULTILINE,
			size=(-1, 64),
		)

		fetchLabel = _("&Refresh available models for this service")
		self.fetchButton = helper.addItem(wx.Button(self, label=fetchLabel))
		self.fetchButton.Bind(wx.EVT_BUTTON, self.onFetchModels)
		self._explain(self.fetchButton, fetchLabel, _(
			"Available for OpenRouter, Google Antigravity plan, and ChatGPT plan. Downloads or queries "
			"the live list of models available for the chosen service and adds them to the model list."
		))

		customLabel = _("C&ustom model name for this service (leave empty to use the model above):")
		self.customModelEdit = helper.addLabeledControl(customLabel, wx.TextCtrl)
		self._explain(self.customModelEdit, customLabel, _(
			"Type the exact name of a model to use it instead of the one chosen above, for example a model "
			"released after this version of the add-on. It applies only to the service chosen above."
		))

		self._makeVisionModelControls(helper, conf)
		self._makePlanAccountControls(helper, conf)
		self._makeApiKeyControls(helper, conf)
		self._makePromptControls(helper, conf)
		self._makeGenerationControls(helper, conf)
		self._makeBehaviourControls(helper, conf)

		self.explainButton = helper.addItem(wx.Button(self, label=_("&Explain these settings")))
		self.explainButton.Bind(wx.EVT_BUTTON, self.onExplain)

		self.refreshModels()
		self.refreshPlanStatusesAsync()

	def _explain(self, control: wx.Window, label: str, text: str):
		"""Attach a plain language explanation to ``control``."""
		self._explanations.append((label, text))
		try:
			control.SetToolTip(text)
		except Exception:
			log.debugWarning("AI Assistant: could not set a tooltip", exc_info=True)
		if _DescribedAccessible is not None:
			try:
				control.SetAccessible(_DescribedAccessible(control, text))
			except Exception:
				log.debugWarning("AI Assistant: could not set an accessible description", exc_info=True)

	def _makeVisionModelControls(self, helper, conf):
		"""Build optional separate service/model selectors for image, screen and audio tasks."""
		visSizer = wx.StaticBoxSizer(
			wx.VERTICAL, self, label=_("Separate model for images, screen and audio (optional)")
		)
		visBox = visSizer.GetStaticBox()
		visHelper = guiHelper.BoxSizerHelper(visBox, sizer=visSizer)
		helper.addItem(visSizer, flag=wx.EXPAND)

		self._visionServiceKeys = [""] + list(PROVIDER_ORDER)
		self._visionModelIds: List[str] = []
		visServiceLabel = _("&Vision service (images, screen, OCR and audio):")
		self.visionServiceChoice = visHelper.addLabeledControl(
			visServiceLabel,
			wx.Choice,
			choices=[_("Same as main AI service")] + [PROVIDERS[k]["label"] for k in PROVIDER_ORDER],
		)
		savedVisService = conf["visionService"] if conf["visionService"] in PROVIDER_ORDER else ""
		self.visionServiceChoice.SetSelection(self._visionServiceKeys.index(savedVisService))
		self.visionServiceChoice.Bind(wx.EVT_CHOICE, self.onVisionServiceChange)
		self._explain(self.visionServiceChoice, visServiceLabel, _(
			"Optionally use a faster or specialized service for image descriptions, full-screen "
			"descriptions, OCR and audio transcription while keeping another service for text."
		))

		visModelLabel = _("Vision m&odel:")
		self.visionModelChoice = visHelper.addLabeledControl(visModelLabel, wx.Choice, choices=[])
		self._explain(self.visionModelChoice, visModelLabel, _(
			"The model used for images, screen and audio when a separate vision service is selected."
		))
		self._refreshVisionModels(conf["visionModel"])

	def _getSelectedVisionService(self) -> str:
		idx = self.visionServiceChoice.GetSelection()
		if 0 <= idx < len(self._visionServiceKeys):
			return self._visionServiceKeys[idx]
		return ""

	def _refreshVisionModels(self, preferredModel: str = ""):
		serviceId = self._getSelectedVisionService()
		if not serviceId:
			self._visionModelIds = []
			self.visionModelChoice.Set([_("Uses the main model above")])
			self.visionModelChoice.SetSelection(0)
			self.visionModelChoice.Enable(False)
			return
		self.visionModelChoice.Enable(True)
		self._visionModelIds = getModelIds(serviceId)
		self.visionModelChoice.Set(self._visionModelIds)
		if self._visionModelIds:
			self.visionModelChoice.SetSelection(
				self._visionModelIds.index(preferredModel) if preferredModel in self._visionModelIds else 0
			)

	def onVisionServiceChange(self, event):
		self._refreshVisionModels()
		event.Skip()

	def _makePlanAccountControls(self, helper, conf):
		"""Build sign-in controls for Google Antigravity and ChatGPT plans."""
		planSizer = wx.StaticBoxSizer(
			wx.VERTICAL, self, label=_("Subscription plan sign-in (no API key needed)")
		)
		planBox = planSizer.GetStaticBox()
		planHelper = guiHelper.BoxSizerHelper(planBox, sizer=planSizer)
		helper.addItem(planSizer, flag=wx.EXPAND)

		# Google Antigravity plan section.
		agyStatusLabel = _("Google Antigravity plan status:")
		self.agyStatusCtrl = planHelper.addLabeledControl(
			agyStatusLabel,
			wx.TextCtrl,
			style=wx.TE_READONLY,
		)
		self.agyStatusCtrl.SetValue(_("Checking status..."))
		self._explain(self.agyStatusCtrl, agyStatusLabel, _(
			"Shows whether you are signed in to the official Google Antigravity CLI (agy). "
			"This add-on connects to the unmodified Antigravity CLI over Google's official Agent Client "
			"Protocol (ACP) so your Google Antigravity plan works without breaking Google's Terms of Service."
		))

		agyBtnSizer = wx.BoxSizer(wx.HORIZONTAL)
		agySignInLabel = _("Sign in to Google &Antigravity")
		self.agySignInBtn = wx.Button(planBox, label=agySignInLabel)
		self.agySignInBtn.Bind(wx.EVT_BUTTON, self.onAntigravitySignIn)
		self._explain(self.agySignInBtn, agySignInLabel, _(
			"Opens Google's official sign-in flow through the Antigravity CLI so you can use Gemini 4 "
			"Neon, Carbon, Helium and Hydrogen vision models with your Antigravity plan."
		))
		agySignOutLabel = _("Sign out of Google Antigravity")
		self.agySignOutBtn = wx.Button(planBox, label=agySignOutLabel)
		self.agySignOutBtn.Bind(wx.EVT_BUTTON, self.onAntigravitySignOut)
		self._explain(self.agySignOutBtn, agySignOutLabel, _(
			"Signs out of Google Antigravity on this computer via the official agy logout command."
		))
		agyBtnSizer.Add(self.agySignInBtn, flag=wx.RIGHT, border=8)
		agyBtnSizer.Add(self.agySignOutBtn)
		planHelper.addItem(agyBtnSizer)

		# ChatGPT plan section.
		modeLabel = _("ChatGPT plan connection method:")
		self.chatgptModeChoice = planHelper.addLabeledControl(
			modeLabel,
			wx.Choice,
			choices=[
				_("Automatic (Sign in with ChatGPT browser OAuth, or Codex CLI)"),
				_("Sign in with ChatGPT (Browser OAuth)"),
				_("OpenAI Codex CLI (codex login)"),
			],
		)
		currentMode = conf["chatgptAuthMode"] if conf["chatgptAuthMode"] in CHATGPT_AUTH_MODES else "auto"
		self.chatgptModeChoice.SetSelection(CHATGPT_AUTH_MODES.index(currentMode))
		self.chatgptModeChoice.Bind(wx.EVT_CHOICE, lambda evt: self.refreshPlanStatusesAsync())
		self._explain(self.chatgptModeChoice, modeLabel, _(
			"How the add-on connects to your ChatGPT Plus, Pro, Team or Enterprise plan. Automatic uses "
			"OpenAI's official Sign in with ChatGPT browser OAuth if signed in, or your official OpenAI "
			"Codex CLI login if installed."
		))

		chatgptStatusLabel = _("ChatGPT plan status:")
		self.chatgptStatusCtrl = planHelper.addLabeledControl(
			chatgptStatusLabel,
			wx.TextCtrl,
			style=wx.TE_READONLY,
		)
		self.chatgptStatusCtrl.SetValue(_("Checking status..."))
		self._explain(self.chatgptStatusCtrl, chatgptStatusLabel, _(
			"Shows whether you are connected to your ChatGPT subscription plan via Sign in with ChatGPT "
			"or the official OpenAI Codex CLI."
		))

		cgBtnSizer = wx.BoxSizer(wx.HORIZONTAL)
		cgSignInLabel = _("Sign in with Chat&GPT")
		self.chatgptSignInBtn = wx.Button(planBox, label=cgSignInLabel)
		self.chatgptSignInBtn.Bind(wx.EVT_BUTTON, self.onChatGptSignIn)
		self._explain(self.chatgptSignInBtn, cgSignInLabel, _(
			"Opens OpenAI's official Sign in with ChatGPT page in your browser (or Codex CLI login when "
			"Codex CLI mode is chosen) so you can use your ChatGPT subscription without an API key."
		))
		cgSignOutLabel = _("Sign out of ChatGPT")
		self.chatgptSignOutBtn = wx.Button(planBox, label=cgSignOutLabel)
		self.chatgptSignOutBtn.Bind(wx.EVT_BUTTON, self.onChatGptSignOut)
		self._explain(self.chatgptSignOutBtn, cgSignOutLabel, _(
			"Revokes and removes your saved Sign in with ChatGPT credentials on this computer."
		))
		cgBtnSizer.Add(self.chatgptSignInBtn, flag=wx.RIGHT, border=8)
		cgBtnSizer.Add(self.chatgptSignOutBtn)
		planHelper.addItem(cgBtnSizer)

	def _getSelectedChatGptMode(self) -> str:
		idx = self.chatgptModeChoice.GetSelection()
		if 0 <= idx < len(CHATGPT_AUTH_MODES):
			return CHATGPT_AUTH_MODES[idx]
		return "auto"

	def refreshPlanStatusesAsync(self):
		"""Query Antigravity and ChatGPT sign-in status off the UI thread."""
		conf = config.conf[CONFIG_SECTION]
		agyPath = conf["antigravityCliPath"]
		codexPath = conf["codexCliPath"]
		tokenPath = getChatGptTokenPath()
		mode = self._getSelectedChatGptMode()

		def _check():
			_, agyMsg = planAuth.getAntigravityStatus(agyPath)
			_, cgMsg = planAuth.getChatGptPlanStatus(tokenPath, mode, codexPath)
			wx.CallAfter(self._applyPlanStatuses, agyMsg, cgMsg)

		threading.Thread(target=_check, name="AiAssistantPlanStatus", daemon=True).start()

	def _applyPlanStatuses(self, agyMsg: str, cgMsg: str):
		if not _isAlive(self):
			return
		self.agyStatusCtrl.SetValue(agyMsg)
		self.chatgptStatusCtrl.SetValue(cgMsg)
		# Automatically populate the live ChatGPT plan catalog on first open when signed in.
		if (
			self.getSelectedService() == "chatgpt"
			and not _chatGptCatalog
			and not self._fetching
			and cgMsg.startswith("Signed in")
		):
			self._fetchModelsInBackground("chatgpt", announce=False)

	def _runAuthTask(self, startMessage: str, task: Callable[[], str]):
		if self._authBusy:
			ui.message(_("A sign-in or sign-out action is already in progress. Please wait."))
			return
		self._authBusy = True
		ui.message(startMessage)

		def _worker():
			try:
				resultMsg = task()
				wx.CallAfter(self._finishAuthTask, resultMsg, None)
			except planAuth.PlanAuthError as e:
				wx.CallAfter(self._finishAuthTask, "", str(e))
			except Exception as e:
				log.error("AI Assistant: plan authentication error", exc_info=True)
				wx.CallAfter(self._finishAuthTask, "", str(e))

		threading.Thread(target=_worker, name="AiAssistantPlanAuth", daemon=True).start()

	def _finishAuthTask(self, successMsg: str, errorMsg: Optional[str]):
		if not _isAlive(self):
			return
		self._authBusy = False
		if errorMsg:
			ui.message(errorMsg)
		elif successMsg:
			ui.message(successMsg)
		if self.getSelectedService() in ("chatgpt", "antigravity"):
			self.refreshModels()
		self.refreshPlanStatusesAsync()

	def onAntigravitySignIn(self, event):
		agyPath = config.conf[CONFIG_SECTION]["antigravityCliPath"]
		self._runAuthTask(
			_("Opening Google Antigravity sign-in in your browser. Complete sign-in there."),
			lambda: planAuth.signInAntigravity(agyPath),
		)

	def onAntigravitySignOut(self, event):
		agyPath = config.conf[CONFIG_SECTION]["antigravityCliPath"]

		def _logout() -> str:
			planAuth.signOutAntigravity(agyPath)
			return _("Signed out of Google Antigravity.")

		self._runAuthTask(_("Signing out of Google Antigravity."), _logout)

	def onChatGptSignIn(self, event):
		conf = config.conf[CONFIG_SECTION]
		mode = self._getSelectedChatGptMode()
		codexPath = conf["codexCliPath"]
		tokenPath = getChatGptTokenPath()
		hostId = planAuth.ensureHostId(conf["chatgptHostId"])
		if hostId != conf["chatgptHostId"]:
			conf["chatgptHostId"] = hostId

		if mode == "codex":
			self._runAuthTask(
				_("Opening OpenAI Codex CLI sign-in in your browser. Complete sign-in there."),
				lambda: planAuth.signInCodex(codexPath),
			)
			return

		def _oauthLogin() -> str:
			record = planAuth.signInChatGptOAuth(tokenPath, hostId)
			try:
				fetchChatGptCatalog(tokenPath, 20, authMode="oauth", codexPath=codexPath)
			except AiAssistantError:
				log.debugWarning("AI Assistant: could not pre-load ChatGPT models after sign-in", exc_info=True)
			label = record.get("email") or record.get("name") or _("your ChatGPT account")
			return _("Signed in with ChatGPT ({account}).").format(account=label)

		self._runAuthTask(
			_("Opening Sign in with ChatGPT in your browser. Approve access there to return to NVDA."),
			_oauthLogin,
		)

	def onChatGptSignOut(self, event):
		mode = self._getSelectedChatGptMode()
		codexPath = config.conf[CONFIG_SECTION]["codexCliPath"]
		tokenPath = getChatGptTokenPath()

		def _logout() -> str:
			if mode == "codex":
				planAuth.signOutCodex(codexPath)
			else:
				planAuth.signOutChatGptOAuth(tokenPath)
			return _("Signed out of ChatGPT.")

		self._runAuthTask(_("Signing out of ChatGPT."), _logout)

	def _makeApiKeyControls(self, helper, conf):
		"""Build one masked field per API-key provider, all visible at once."""
		keysSizer = wx.StaticBoxSizer(wx.VERTICAL, self, label=_("API keys"))
		keysBox = keysSizer.GetStaticBox()
		keysHelper = guiHelper.BoxSizerHelper(keysBox, sizer=keysSizer)
		helper.addItem(keysSizer, flag=wx.EXPAND)
		self.apiKeyEdits: Dict[str, wx.TextCtrl] = {}
		for serviceId in PROVIDER_ORDER:
			provider = PROVIDERS[serviceId]
			keyOption = provider.get("keyOption")
			if not keyOption:
				continue
			control = keysHelper.addLabeledControl(
				provider["keyLabel"],
				wx.TextCtrl,
				style=wx.TE_PASSWORD,
			)
			control.SetValue(conf[keyOption])
			self.apiKeyEdits[serviceId] = control
			self._explain(control, provider["keyLabel"], _(
				"The secret key from your {service} account. Only needed if you use {service}. "
				"It is stored in NVDA's settings on this computer and sent only to {service}."
			).format(service=provider["label"]))

	def _makePromptControls(self, helper, conf):
		"""Build the free text fields that steer text and image responses."""
		promptSizer = wx.StaticBoxSizer(wx.VERTICAL, self, label=_("Custom prompts"))
		promptBox = promptSizer.GetStaticBox()
		promptHelper = guiHelper.BoxSizerHelper(promptBox, sizer=promptSizer)
		helper.addItem(promptSizer, flag=wx.EXPAND)

		systemLabel = _("Custom &instructions, sent with every request:")
		self.systemPromptEdit = promptHelper.addLabeledControl(
			systemLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 80),
		)
		self.systemPromptEdit.SetValue(conf["systemPrompt"])
		self._explain(self.systemPromptEdit, systemLabel, _(
			"Standing instructions the model follows every time, such as which language to answer in, "
			"how long answers should be, or to avoid tables and bullet points. Leave empty for none."
		))

		templateLabel = _("&Prompt template. Use {text} where the selected text should go:")
		self.promptTemplateEdit = promptHelper.addLabeledControl(
			templateLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 80),
		)
		self.promptTemplateEdit.SetValue(conf["promptTemplate"])
		self._explain(self.promptTemplateEdit, templateLabel, _(
			"Turns control+shift+k into a fixed task. The words {text} are replaced by the text you "
			"selected. Leave empty to send the selection as it is."
		))

		imagePromptLabel = _("Image description &prompt for control+shift+j (leave empty for default):")
		self.imagePromptEdit = promptHelper.addLabeledControl(
			imagePromptLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 80),
		)
		self.imagePromptEdit.SetValue(conf["imagePrompt"])
		self._explain(self.imagePromptEdit, imagePromptLabel, _(
			"Instructions sent with every image captured by control+shift+j. Leave empty to use the "
			"built-in screen reader description prompt that reads visible text verbatim and describes "
			"people, objects, colors and layout."
		))

		presetsLabel = _("Custom prompt presets (one per line as Name | Prompt with {text}):")
		self.customPresetsEdit = promptHelper.addLabeledControl(
			presetsLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 80),
		)
		self.customPresetsEdit.SetValue(conf["customPresets"])
		self._explain(self.customPresetsEdit, presetsLabel, _(
			"Add your own reusable actions to the Prompt Presets menu, one per line. Example: "
			"Bullet summary | Summarize in 3 short bullets: {text}."
		))

	def _makeGenerationControls(self, helper, conf):
		"""Build the numeric controls that shape the answer."""
		tokensLabel = _("Maximum response &length in tokens (a token is about three quarters of a word):")
		self.maxTokensEdit = helper.addLabeledControl(
			tokensLabel,
			wx.SpinCtrl,
			min=64,
			max=32000,
			initial=conf["maxTokens"],
		)
		self._explain(self.maxTokensEdit, tokensLabel, _(
			"The longest answer allowed. 2048 tokens is roughly 1500 words. Models that reason are "
			"always given at least 4096, because their hidden thinking uses the same allowance."
		))

		creativityLabel = _("&Creativity, from 0 to 100:")
		self.temperatureSlider = helper.addLabeledControl(
			creativityLabel,
			wx.Slider,
			value=int(round(conf["temperature"] * 100)),
			minValue=0,
			maxValue=100,
			style=wx.SL_HORIZONTAL | wx.SL_LABELS,
		)
		self._explain(self.temperatureSlider, creativityLabel, _(
			"Also called temperature. Low values give focused, consistent answers. High values give "
			"more varied wording. Many newer reasoning models ignore this setting."
		))

		effortLabel = _("&Reasoning effort, where the model supports it:")
		self.effortChoice = helper.addLabeledControl(
			effortLabel,
			wx.Choice,
			choices=[
				_("Low, fastest replies"),
				_("Medium"),
				_("High"),
				_("Extra high, slowest and most thorough"),
			],
		)
		currentEffort = conf["reasoningEffort"]
		self.effortChoice.SetSelection(
			EFFORT_LEVELS.index(currentEffort) if currentEffort in EFFORT_LEVELS else 0
		)
		self._explain(self.effortChoice, effortLabel, _(
			"Many newer models think privately before they answer. Low answers quickly and suits "
			"everyday questions and image descriptions. Higher levels help with hard problems."
		))

		timeoutLabel = _("Request &timeout in seconds:")
		self.timeoutEdit = helper.addLabeledControl(
			timeoutLabel,
			wx.SpinCtrl,
			min=10,
			max=300,
			initial=conf["requestTimeout"],
		)
		self._explain(self.timeoutEdit, timeoutLabel, _(
			"How long to wait for an answer before giving up. Raise it if large images or high "
			"reasoning effort keep timing out."
		))

	def _makeBehaviourControls(self, helper, conf):
		"""Build the check boxes controlling what happens to an answer."""

		def addCheckBox(label: str, value: bool, explanation: str) -> wx.CheckBox:
			checkBox = helper.addItem(wx.CheckBox(self, label=label))
			checkBox.SetValue(value)
			self._explain(checkBox, label, explanation)
			return checkBox

		self.readResponseCheckbox = addCheckBox(
			_("&Read the response aloud"),
			conf["read_response"],
			_("Speaks the answer as soon as it arrives, as well as showing it in the window."),
		)
		self.streamResponsesCheckbox = addCheckBox(
			_("S&tream answers live as they arrive"),
			conf["streamResponses"],
			_(
				"Shows and speaks answers sentence by sentence as the AI writes them, rather than "
				"waiting for the entire reply to finish."
			),
		)
		self.cleanMarkdownCheckbox = addCheckBox(
			_("Remove &markdown formatting from the displayed and spoken response"),
			conf["cleanMarkdown"],
			_("Removes markdown symbols such as asterisks, hash marks and table borders. Code is kept."),
		)
		self.cleanMarkdownOnCopyCheckbox = addCheckBox(
			_("Remove markdown formatting from the co&pied response as well"),
			conf["cleanMarkdownOnCopy"],
			_("Applies the same clean up to text copied to the clipboard."),
		)
		self.clipboardFallbackCheckbox = addCheckBox(
			_("Use the clipboard &when no text or image is focused"),
			conf["useClipboardFallback"],
			_(
				"When nothing is selected or no focused image is found, use text or an image on the "
				"clipboard instead."
			),
		)
		self.speakOnCopyCheckbox = addCheckBox(
			_("Also read the response aloud when copying with control+shift+l"),
			conf["speakOnCopy"],
			_("Control+shift+l normally copies the answer silently. Turn this on to hear it as well."),
		)
		self.beepCheckbox = addCheckBox(
			_("&Beep while waiting for an answer"),
			conf["beepWhileWaiting"],
			_("Plays a short low beep every two seconds while a request is running."),
		)

	def getSelectedService(self) -> str:
		index = self.serviceChoice.GetSelection()
		if 0 <= index < len(PROVIDER_ORDER):
			return PROVIDER_ORDER[index]
		return "openai"

	def _rememberShownService(self):
		"""Record the model and custom model shown for the current service."""
		index = self.modelChoice.GetSelection()
		model = self.modelIds[index] if 0 <= index < len(self.modelIds) else ""
		self._serviceModels[self._shownService] = {
			"model": model,
			"custom": self.customModelEdit.GetValue().strip(),
		}

	def refreshModels(self):
		"""Repopulate the model list for the chosen service, restoring its choice."""
		serviceId = self.getSelectedService()
		remembered = self._serviceModels.get(serviceId) or {}
		savedModel = remembered.get("model") or ""
		self.modelIds = getModelIds(serviceId)
		if serviceId == "openrouter" and savedModel and savedModel not in self.modelIds:
			self.modelIds.append(savedModel)
		self.modelChoice.Set(self.modelIds)
		if self.modelIds:
			self.modelChoice.SetSelection(
				self.modelIds.index(savedModel) if savedModel in self.modelIds else 0
			)
		self.customModelEdit.SetValue(remembered.get("custom") or "")
		self.fetchButton.Enable(serviceId in ("openrouter", "antigravity", "chatgpt"))
		self.refreshModelDescription()

	def refreshModelDescription(self):
		"""Show the description of the highlighted model."""
		index = self.modelChoice.GetSelection()
		if 0 <= index < len(self.modelIds):
			description = findModel(self.getSelectedService(), self.modelIds[index])["description"]
		else:
			description = ""
		self.modelDescription.SetValue(description)

	def onServiceChange(self, event):
		self._rememberShownService()
		self._shownService = self.getSelectedService()
		self.refreshModels()
		if self._shownService == "chatgpt" and not _chatGptCatalog and not self._fetching:
			if self.chatgptStatusCtrl.GetValue().startswith("Signed in"):
				self._fetchModelsInBackground("chatgpt", announce=False)
		event.Skip()

	def onModelChange(self, event):
		self.refreshModelDescription()
		event.Skip()

	def onFetchModels(self, event):
		if self._fetching:
			ui.message(_("Still getting the model list. Please wait."))
			return
		serviceId = self.getSelectedService()
		if serviceId not in ("openrouter", "antigravity", "chatgpt"):
			return
		self._fetchModelsInBackground(serviceId, announce=True)

	def _fetchModelsInBackground(self, serviceId: str, announce: bool):
		self._fetching = True
		if announce:
			ui.message(
				_("Getting the model list for {service}.").format(service=PROVIDERS[serviceId]["label"])
			)
		timeout = min(self.timeoutEdit.GetValue(), 60)
		conf = config.conf[CONFIG_SECTION]
		agyPath = conf["antigravityCliPath"]
		codexPath = conf["codexCliPath"]
		chatgptMode = self._getSelectedChatGptMode()
		tokenPath = getChatGptTokenPath()

		def fetch():
			try:
				if serviceId == "openrouter":
					catalog = fetchOpenRouterCatalog(timeout)
				elif serviceId == "antigravity":
					catalog = fetchAntigravityCatalog(agyPath, timeout)
				else:
					catalog = fetchChatGptCatalog(
						tokenPath, timeout, authMode=chatgptMode, codexPath=codexPath
					)
				wx.CallAfter(self._onModelsFetched, serviceId, len(catalog), None, announce)
			except AiAssistantError as e:
				wx.CallAfter(self._onModelsFetched, serviceId, 0, str(e), announce)
			except Exception as e:
				log.error("AI Assistant: could not load the model catalogue", exc_info=True)
				wx.CallAfter(self._onModelsFetched, serviceId, 0, str(e), announce)

		threading.Thread(target=fetch, name="AiAssistantCatalog", daemon=True).start()

	def _onModelsFetched(self, serviceId: str, count: int, error: Optional[str], announce: bool = True):
		if not _isAlive(self):
			return
		self._fetching = False
		if error:
			if announce:
				ui.message(error)
			return
		if self.getSelectedService() == serviceId:
			self._rememberShownService()
			self.refreshModels()
		if self._getSelectedVisionService() == serviceId:
			curVisModel = (
				self._visionModelIds[self.visionModelChoice.GetSelection()]
				if 0 <= self.visionModelChoice.GetSelection() < len(self._visionModelIds)
				else ""
			)
			self._refreshVisionModels(curVisModel)
		if announce:
			ui.message(
				_("{count} models loaded. They are now in the model list.").format(count=count)
			)

	def onExplain(self, event):
		text = "\n\n".join(
			"{0}\n{1}".format(label.replace("&", "").rstrip(":"), explanation)
			for label, explanation in self._explanations
		)
		dialog = TextDialog(self, _("AI Assistant settings explained"), text)
		try:
			dialog.ShowModal()
		finally:
			dialog.Destroy()

	def isValid(self) -> bool:
		template = self.promptTemplateEdit.GetValue()
		if template.count("{") != template.count("}"):
			gui.messageBox(
				_("The prompt template has mismatched braces. Use {text} for the selected text."),
				_("AI Assistant"),
				wx.OK | wx.ICON_ERROR,
				self,
			)
			self.promptTemplateEdit.SetFocus()
			return False
		return True

	def onSave(self):
		conf = config.conf[CONFIG_SECTION]
		for serviceId, control in self.apiKeyEdits.items():
			conf[PROVIDERS[serviceId]["keyOption"]] = control.GetValue().strip()
		self._rememberShownService()
		serviceId = self.getSelectedService()
		conf["apiService"] = serviceId
		chosen = self._serviceModels.get(serviceId) or {}
		conf["selectedModel"] = chosen.get("model") or ""
		conf["customModel"] = chosen.get("custom") or ""
		conf["serviceModels"] = json.dumps(self._serviceModels, sort_keys=True)
		conf["chatgptAuthMode"] = self._getSelectedChatGptMode()
		conf["systemPrompt"] = self.systemPromptEdit.GetValue().strip()
		conf["promptTemplate"] = self.promptTemplateEdit.GetValue().strip()
		conf["imagePrompt"] = self.imagePromptEdit.GetValue().strip()
		conf["customPresets"] = self.customPresetsEdit.GetValue().strip()
		visService = self._getSelectedVisionService()
		conf["visionService"] = visService
		visIdx = self.visionModelChoice.GetSelection()
		conf["visionModel"] = (
			self._visionModelIds[visIdx] if visService and 0 <= visIdx < len(self._visionModelIds) else ""
		)
		conf["maxTokens"] = self.maxTokensEdit.GetValue()
		conf["temperature"] = self.temperatureSlider.GetValue() / 100.0
		effortIndex = self.effortChoice.GetSelection()
		conf["reasoningEffort"] = (
			EFFORT_LEVELS[effortIndex] if 0 <= effortIndex < len(EFFORT_LEVELS) else "low"
		)
		conf["requestTimeout"] = self.timeoutEdit.GetValue()
		conf["read_response"] = self.readResponseCheckbox.IsChecked()
		conf["streamResponses"] = self.streamResponsesCheckbox.IsChecked()
		conf["cleanMarkdown"] = self.cleanMarkdownCheckbox.IsChecked()
		conf["cleanMarkdownOnCopy"] = self.cleanMarkdownOnCopyCheckbox.IsChecked()
		conf["useClipboardFallback"] = self.clipboardFallbackCheckbox.IsChecked()
		conf["speakOnCopy"] = self.speakOnCopyCheckbox.IsChecked()
		conf["beepWhileWaiting"] = self.beepCheckbox.IsChecked()


class _ProgressBeeper(wx.Timer):
	"""Beeps quietly at a fixed interval while a request is running."""

	def Notify(self):
		try:
			tones.beep(330, 40, left=20, right=20)
		except Exception:
			log.debugWarning("AI Assistant: could not beep", exc_info=True)


#: What to do with an answer once it arrives.
MODE_WINDOW = "window"
MODE_COPY = "copy"
MODE_FOLLOW_UP = "followUp"


#: Delay in milliseconds to distinguish single, double, and triple presses of Control+Shift+J.
_MULTI_PRESS_DELAY_MS = 350


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
	"""Wires the gestures, the settings panel and the request thread together."""

	scriptCategory = SCRIPT_CATEGORY

	def __init__(self):
		super(GlobalPlugin, self).__init__()
		config.conf.spec[CONFIG_SECTION] = CONFIG_SPEC
		self._activeToken: Optional[int] = None
		self._tokenCounter = 0
		self._lastResponse = ""
		self._history = features.SessionHistory(maxItems=15)
		self._lastScreenSnapshot: Optional[imageCapture.CapturedImage] = None
		self._visionPressTimer = None
		self._streamWindows: Dict[int, ResponseWindow] = {}
		self._streamBuffers: Dict[int, streaming.SentenceSpeechBuffer] = {}
		self._streamSpokenCount: Dict[int, int] = {}
		self._beeper = _ProgressBeeper()
		self._panelRegistered = False
		if not globalVars.appArgs.secure:
			gui.settingsDialogs.NVDASettingsDialog.categoryClasses.append(AiAssistantSettingsPanel)
			self._panelRegistered = True

	def terminate(self):
		self._activeToken = None
		self._cancelVisionPressTimer()
		try:
			self._beeper.Stop()
		except Exception:
			pass
		if self._panelRegistered:
			try:
				gui.settingsDialogs.NVDASettingsDialog.categoryClasses.remove(AiAssistantSettingsPanel)
			except ValueError:
				pass
			self._panelRegistered = False
		super(GlobalPlugin, self).terminate()

	def _cancelVisionPressTimer(self):
		if self._visionPressTimer is not None:
			try:
				self._visionPressTimer.Stop()
			except Exception:
				pass
			self._visionPressTimer = None

	@scriptHandler.script(
		description=_("Sends the selected text to the AI model and shows the response in a window"),
		gesture="kb:control+shift+k",
		category=SCRIPT_CATEGORY,
	)
	def script_processWithAI(self, gesture):
		self.startRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_(
			"Sends the selected text to the AI model and copies the response to the clipboard "
			"without showing it"
		),
		gesture="kb:control+shift+l",
		category=SCRIPT_CATEGORY,
	)
	def script_processAndCopy(self, gesture):
		self.startRequest(MODE_COPY)

	@scriptHandler.script(
		description=_(
			"Describes the focused image (or transcribes a focused audio file). "
			"Press twice quickly for the entire screen, or three times for the active window"
		),
		gesture="kb:control+shift+j",
		category=SCRIPT_CATEGORY,
	)
	def script_describeFocusedImage(self, gesture):
		repeats = scriptHandler.getLastScriptRepeatCount() if hasattr(scriptHandler, "getLastScriptRepeatCount") else 0
		self._cancelVisionPressTimer()
		if repeats >= 2:
			self.startActiveWindowRequest(MODE_WINDOW)
			return
		action = self.startScreenRequest if repeats == 1 else self.startImageOrAudioRequest
		self._visionPressTimer = wx.CallLater(_MULTI_PRESS_DELAY_MS, self._runDeferredVision, action)

	def _runDeferredVision(self, action: Callable[[str], None]):
		self._visionPressTimer = None
		action(MODE_WINDOW)

	@scriptHandler.script(
		description=_(
			"Describes the image that has focus and copies the description to the clipboard "
			"without showing it"
		),
		category=SCRIPT_CATEGORY,
	)
	def script_describeFocusedImageAndCopy(self, gesture):
		self.startImageRequest(MODE_COPY)

	@scriptHandler.script(
		description=_("Describes the entire screen and shows the description in a window"),
		gesture="kb:control+shift+alt+j",
		category=SCRIPT_CATEGORY,
	)
	def script_describeScreen(self, gesture):
		self.startScreenRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_(
			"Describes the entire screen and copies the description to the clipboard without showing it"
		),
		category=SCRIPT_CATEGORY,
	)
	def script_describeScreenAndCopy(self, gesture):
		self.startScreenRequest(MODE_COPY)

	@scriptHandler.script(
		description=_("Describes only the active application window and shows the description in a window"),
		category=SCRIPT_CATEGORY,
	)
	def script_describeActiveWindow(self, gesture):
		self.startActiveWindowRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_(
			"Describes only the active application window and copies the description to the clipboard"
		),
		category=SCRIPT_CATEGORY,
	)
	def script_describeActiveWindowAndCopy(self, gesture):
		self.startActiveWindowRequest(MODE_COPY)

	@scriptHandler.script(
		description=_("Extracts visible text verbatim (OCR) from the focused image or active window"),
		category=SCRIPT_CATEGORY,
	)
	def script_ocrFocusedImage(self, gesture):
		self.startOcrRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_("Asks a typed question about the focused image"),
		category=SCRIPT_CATEGORY,
	)
	def script_askAboutImage(self, gesture):
		self.startAskAboutVisual(captureKind="image")

	@scriptHandler.script(
		description=_("Asks a typed question about the entire screen"),
		category=SCRIPT_CATEGORY,
	)
	def script_askAboutScreen(self, gesture):
		self.startAskAboutVisual(captureKind="screen")

	@scriptHandler.script(
		description=_("Compares the current screen with the previous screen capture to report what changed"),
		category=SCRIPT_CATEGORY,
	)
	def script_compareScreenChanges(self, gesture):
		self.startScreenDiffRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_("Transcribes and summarizes the focused audio file or voice note"),
		category=SCRIPT_CATEGORY,
	)
	def script_transcribeFocusedAudio(self, gesture):
		self.startAudioRequest(MODE_WINDOW)

	@scriptHandler.script(
		description=_("Opens the Prompt Presets menu to run a preset task on the selected text"),
		category=SCRIPT_CATEGORY,
	)
	def script_promptPresetsMenu(self, gesture):
		self.openPromptPresetsMenu()

	@scriptHandler.script(
		description=_("Opens the Quick Actions menu for presets, OCR, visual questions, models and history"),
		gesture="kb:control+shift+alt+k",
		category=SCRIPT_CATEGORY,
	)
	def script_quickActionsMenu(self, gesture):
		self.openQuickActionsMenu()

	@scriptHandler.script(
		description=_("Opens a quick dialog to switch the active text or vision AI model"),
		category=SCRIPT_CATEGORY,
	)
	def script_quickModelSwitcher(self, gesture):
		wx.CallAfter(self._showQuickModelSwitcher)

	@scriptHandler.script(
		description=_("Reopens the most recent AI response window and its follow-up conversation"),
		category=SCRIPT_CATEGORY,
	)
	def script_reopenLastResponse(self, gesture):
		entry = self._history.latest()
		if entry is None:
			ui.message(_("There is no AI response from this session to reopen yet."))
			return
		wx.CallAfter(self._openHistoryEntry, entry)

	@scriptHandler.script(
		description=_("Opens a list of recent AI answers from this session so you can reopen one"),
		category=SCRIPT_CATEGORY,
	)
	def script_conversationHistory(self, gesture):
		entries = self._history.items()
		if not entries:
			ui.message(_("No AI responses have been recorded in this session yet."))
			return
		wx.CallAfter(self._showHistoryDialog, entries)

	@scriptHandler.script(
		description=_(
			"Asks the AI model a question you type. The selected text, if any, is sent with it"
		),
		category=SCRIPT_CATEGORY,
	)
	def script_askQuestion(self, gesture):
		if self._isBusy():
			return
		conf = config.conf[CONFIG_SECTION]
		text = self.getInputText(conf["useClipboardFallback"])
		if text and len(text) > MAX_INPUT_CHARACTERS:
			self._reportTooLong()
			return
		conversation = self._newConversation()
		if conversation is None:
			return
		wx.CallAfter(self._askQuestion, conversation, text)

	@scriptHandler.script(
		description=_("Cancels the AI request that is in progress"),
		category=SCRIPT_CATEGORY,
	)
	def script_cancelRequest(self, gesture):
		if self._activeToken is None:
			ui.message(_("No AI request is in progress."))
			return
		oldToken = self._activeToken
		self._activeToken = None
		self._cleanupStreamState(oldToken)
		self._beeper.Stop()
		ui.message(_("Request cancelled."))

	@scriptHandler.script(
		description=_("Copies the most recent AI response to the clipboard again"),
		category=SCRIPT_CATEGORY,
	)
	def script_copyLastResponse(self, gesture):
		if not self._lastResponse:
			ui.message(_("There is no AI response to copy yet."))
			return
		copyToClipboard(self._lastResponse)

	@scriptHandler.script(
		description=_("Opens the AI Assistant settings"),
		category=SCRIPT_CATEGORY,
	)
	def script_openSettings(self, gesture):
		wx.CallAfter(
			gui.mainFrame.popupSettingsDialog,
			gui.settingsDialogs.NVDASettingsDialog,
			AiAssistantSettingsPanel,
		)

	def getInputText(self, allowClipboard: bool) -> Optional[str]:
		"""Return the selected text, or the clipboard when nothing is selected."""
		try:
			obj = api.getCaretObject()
			if obj:
				info = obj.makeTextInfo(textInfos.POSITION_SELECTION)
				if info and not info.isCollapsed and info.text.strip():
					return info.text
		except (RuntimeError, NotImplementedError, LookupError):
			pass
		except Exception:
			log.debugWarning("AI Assistant: could not read the selection", exc_info=True)
		if allowClipboard:
			try:
				clipboard = api.getClipData()
			except Exception:
				clipboard = ""
			if clipboard and clipboard.strip():
				return clipboard
		return None

	def readSettings(self) -> Dict[str, Any]:
		"""Snapshot the configuration so the worker thread never touches it."""
		conf = config.conf[CONFIG_SECTION]
		return {
			"maxTokens": conf["maxTokens"],
			"temperature": conf["temperature"],
			"reasoningEffort": conf["reasoningEffort"],
			"requestTimeout": conf["requestTimeout"],
			"readResponse": conf["read_response"],
			"streamResponses": conf.get("streamResponses", True),
			"cleanMarkdown": conf["cleanMarkdown"],
			"cleanMarkdownOnCopy": conf["cleanMarkdownOnCopy"],
			"speakOnCopy": conf["speakOnCopy"],
			"beepWhileWaiting": conf["beepWhileWaiting"],
			"systemPrompt": conf["systemPrompt"],
			"promptTemplate": conf["promptTemplate"],
			"imagePrompt": conf["imagePrompt"],
			"chatgptAuthMode": conf["chatgptAuthMode"],
			"chatgptTokenPath": getChatGptTokenPath(),
			"antigravityCliPath": conf["antigravityCliPath"],
			"codexCliPath": conf["codexCliPath"],
		}

	def _isBusy(self) -> bool:
		"""Say so and return ``True`` when a request is already running."""
		if self._activeToken is not None:
			ui.message(_("A request is already in progress. Please wait, or cancel it."))
			return True
		return False

	def _reportTooLong(self):
		ui.message(
			_("The selection is too long. Select at most {limit} characters.").format(
				limit=MAX_INPUT_CHARACTERS
			)
		)

	def _newConversation(self, forVision: bool = False) -> Optional[Conversation]:
		"""Check the service, credentials and model, and start a conversation."""
		conf = config.conf[CONFIG_SECTION]
		visConf = conf.get("visionService", "")
		visService = visConf if forVision and visConf in PROVIDERS else ""
		if visService:
			serviceId = visService
			customModel = ""
			modelId = (conf.get("visionModel", "") or "").strip()
		else:
			serviceId = conf["apiService"] if conf["apiService"] in PROVIDERS else "openai"
			customModel = (conf["customModel"] or "").strip()
			modelId = customModel or conf["selectedModel"]
		provider = getProvider(serviceId)
		apiKey = ""
		if not isPlanProvider(serviceId):
			apiKey = (conf[provider["keyOption"]] or "").strip()
			if not apiKey:
				ui.message(
					_("No API key is set for {service}. Add one in the AI Assistant settings.").format(
						service=provider["label"]
					)
				)
				return None
		available = getModelIds(serviceId)
		if not modelId or (serviceId == "chatgpt" and not customModel and modelId not in available):
			modelId = available[0]
		return Conversation(serviceId, findModel(serviceId, modelId), apiKey, self.readSettings())

	def startRequest(self, mode: str):
		"""Validate selected text on the main thread, then hand off to a worker."""
		if self._isBusy():
			return
		conf = config.conf[CONFIG_SECTION]
		text = self.getInputText(conf["useClipboardFallback"])
		if not text:
			ui.message(_("No text selected. Select some text, then try again."))
			return
		if len(text) > MAX_INPUT_CHARACTERS:
			self._reportTooLong()
			return
		conversation = self._newConversation(forVision=False)
		if conversation is None:
			return
		prompt = buildPrompt(conversation.settings["promptTemplate"], text)
		self._send(conversation, prompt, prompt, mode)

	def startImageOrAudioRequest(self, mode: str):
		"""Auto-transcribe if focused on an audio file, otherwise describe the focused image."""
		if self._isBusy():
			return
		try:
			audio = imageCapture.tryCaptureFocusedAudio(allowClipboardFallback=False)
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		if audio is not None:
			self._sendCapturedAudio(audio, mode)
			return
		self.startImageRequest(mode)

	def startImageRequest(self, mode: str):
		"""Capture the focused image on the main thread, then describe it in a worker."""
		if self._isBusy():
			return
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		conf = config.conf[CONFIG_SECTION]
		try:
			captured = imageCapture.captureFocusedImage(
				allowClipboardFallback=conf["useClipboardFallback"]
			)
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: image capture failed", exc_info=True)
			ui.message(_("Could not capture the focused image. {error}").format(error=e))
			return

		prompt = buildImagePrompt(conversation.settings["imagePrompt"], captured.sourceLabel)
		self._send(
			conversation,
			prompt,
			_("Describe image"),
			mode,
			images=[captured.toAttachmentDict()],
			windowTitle=_("Image description"),
		)

	def startScreenRequest(self, mode: str):
		"""Capture the entire active screen on the main thread, then describe it."""
		if self._isBusy():
			return
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		try:
			captured = imageCapture.captureFullScreen()
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: full-screen capture failed", exc_info=True)
			ui.message(_("Could not capture the screen. {error}").format(error=e))
			return

		self._lastScreenSnapshot = captured
		prompt = buildScreenPrompt(conversation.settings["imagePrompt"], captured.sourceLabel)
		self._send(
			conversation,
			prompt,
			_("Describe screen"),
			mode,
			images=[captured.toAttachmentDict()],
			windowTitle=_("Screen description"),
			progressMessage=_("Describing the screen with {model}, please wait."),
		)

	def startActiveWindowRequest(self, mode: str):
		"""Capture only the foreground window, then describe it."""
		if self._isBusy():
			return
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		try:
			captured = imageCapture.captureActiveWindow()
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: active window capture failed", exc_info=True)
			ui.message(_("Could not capture the active window. {error}").format(error=e))
			return

		custom = (conversation.settings["imagePrompt"] or "").strip()
		base = custom or features.DEFAULT_WINDOW_PROMPT
		prompt = "{0}\n\nWindow context: {1}".format(base, captured.sourceLabel) if captured.sourceLabel else base
		self._send(
			conversation,
			prompt,
			_("Describe active window"),
			mode,
			images=[captured.toAttachmentDict()],
			windowTitle=_("Active window description"),
			progressMessage=_("Describing the active window with {model}, please wait."),
		)

	def startOcrRequest(self, mode: str):
		"""Extract verbatim text from the focused image, falling back to the active window."""
		if self._isBusy():
			return
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		conf = config.conf[CONFIG_SECTION]
		try:
			captured = imageCapture.captureFocusedImage(
				allowClipboardFallback=conf["useClipboardFallback"]
			)
		except imageCapture.ImageCaptureError:
			try:
				captured = imageCapture.captureActiveWindow()
			except Exception as e:
				ui.message(_("Could not capture an image for text extraction. {error}").format(error=e))
				return
		except Exception as e:
			log.error("AI Assistant: OCR capture failed", exc_info=True)
			ui.message(_("Could not capture an image for text extraction. {error}").format(error=e))
			return

		self._send(
			conversation,
			features.DEFAULT_OCR_PROMPT,
			_("Extract text (OCR)"),
			mode,
			images=[captured.toAttachmentDict()],
			windowTitle=_("Extracted text (OCR)"),
			progressMessage=_("Reading text from image with {model}, please wait."),
		)

	def startAskAboutVisual(self, captureKind: str = "image"):
		"""Capture the image or screen BEFORE opening the question prompt dialog."""
		if self._isBusy():
			return
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		conf = config.conf[CONFIG_SECTION]
		try:
			if captureKind == "screen":
				captured = imageCapture.captureFullScreen()
				self._lastScreenSnapshot = captured
				dialogPrompt = _("Type your question about the screen:")
				title = _("Screen answer")
			else:
				captured = imageCapture.captureFocusedImage(
					allowClipboardFallback=conf["useClipboardFallback"]
				)
				dialogPrompt = _("Type your question about the focused image:")
				title = _("Image answer")
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: visual question capture failed", exc_info=True)
			ui.message(_("Could not capture image. {error}").format(error=e))
			return
		wx.CallAfter(self._askAboutCapturedVisual, conversation, captured, dialogPrompt, title)

	def _askAboutCapturedVisual(
		self,
		conversation: Conversation,
		captured: imageCapture.CapturedImage,
		dialogPrompt: str,
		windowTitle: str,
	):
		dialog = wx.TextEntryDialog(gui.mainFrame, dialogPrompt, _("Ask about visual"))
		gui.mainFrame.prePopup()
		try:
			result = dialog.ShowModal()
			question = dialog.GetValue().strip()
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()
		if result != wx.ID_OK or not question:
			return
		self._send(
			conversation,
			question,
			question,
			MODE_WINDOW,
			images=[captured.toAttachmentDict()],
			windowTitle=windowTitle,
			progressMessage=_("Asking {model} about the image, please wait."),
		)

	def startScreenDiffRequest(self, mode: str):
		"""Compare the current screen against the previous full-screen capture."""
		if self._isBusy():
			return
		try:
			current = imageCapture.captureFullScreen()
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: screen diff capture failed", exc_info=True)
			ui.message(_("Could not capture the screen. {error}").format(error=e))
			return

		previous = self._lastScreenSnapshot
		self._lastScreenSnapshot = current
		if previous is None:
			ui.message(
				_(
					"Baseline screen snapshot saved. Perform your action, then run Compare screen "
					"changes again to hear what changed."
				)
			)
			return

		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		self._send(
			conversation,
			features.DEFAULT_SCREEN_DIFF_PROMPT,
			_("What changed on screen?"),
			mode,
			images=[previous.toAttachmentDict(), current.toAttachmentDict()],
			windowTitle=_("Screen changes"),
			progressMessage=_("Comparing screen changes with {model}, please wait."),
		)

	def startAudioRequest(self, mode: str):
		"""Capture a focused audio file in Explorer or clipboard, then transcribe/summarize."""
		if self._isBusy():
			return
		conf = config.conf[CONFIG_SECTION]
		try:
			audio = imageCapture.captureFocusedAudio(
				allowClipboardFallback=conf["useClipboardFallback"]
			)
		except imageCapture.ImageCaptureError as e:
			ui.message(str(e))
			return
		except Exception as e:
			log.error("AI Assistant: audio capture failed", exc_info=True)
			ui.message(_("Could not read the audio file. {error}").format(error=e))
			return
		self._sendCapturedAudio(audio, mode)

	def _sendCapturedAudio(self, audio: imageCapture.CapturedAudio, mode: str):
		conversation = self._newConversation(forVision=True)
		if conversation is None:
			return
		prompt = features.DEFAULT_AUDIO_PROMPT
		if audio.sourceLabel:
			prompt = "{0}\n\nFile name: {1}".format(prompt, audio.sourceLabel)
		self._send(
			conversation,
			prompt,
			_("Transcribe {name}").format(name=audio.sourceLabel or _("audio")),
			mode,
			audio=[audio.toAttachmentDict()],
			windowTitle=_("Audio transcription"),
			progressMessage=_("Transcribing audio with {model}, please wait."),
		)

	def openPromptPresetsMenu(self):
		"""Read selected text before opening the Prompt Presets chooser dialog."""
		if self._isBusy():
			return
		conf = config.conf[CONFIG_SECTION]
		text = self.getInputText(conf["useClipboardFallback"])
		if not text:
			ui.message(_("No text selected. Select some text, then try again."))
			return
		if len(text) > MAX_INPUT_CHARACTERS:
			self._reportTooLong()
			return
		conversation = self._newConversation(forVision=False)
		if conversation is None:
			return
		presets = features.getAllPresets(conf["customPresets"])
		wx.CallAfter(self._showPromptPresetsDialog, conversation, text, presets)

	def _showPromptPresetsDialog(
		self,
		conversation: Conversation,
		text: str,
		presets: List[Tuple[str, str]],
	):
		labels = [name for name, _ in presets]
		dialog = wx.SingleChoiceDialog(
			gui.mainFrame,
			_("Choose a prompt preset to run on the selected text:"),
			_("AI Prompt Presets"),
			labels,
		)
		gui.mainFrame.prePopup()
		try:
			result = dialog.ShowModal()
			idx = dialog.GetSelection()
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()
		if result != wx.ID_OK or not (0 <= idx < len(presets)):
			return
		name, template = presets[idx]
		prompt = buildPrompt(template, text)
		self._send(conversation, prompt, name, MODE_WINDOW, windowTitle=name)

	def openQuickActionsMenu(self):
		"""Snapshot selection/screen context first, then open the Quick Actions menu."""
		conf = config.conf[CONFIG_SECTION]
		# Capture current visual/text context before the menu steals focus!
		snapText = self.getInputText(conf["useClipboardFallback"])
		snapImage = None
		snapWindow = None
		snapScreen = None
		snapAudio = None
		try:
			snapAudio = imageCapture.tryCaptureFocusedAudio(allowClipboardFallback=False)
		except Exception:
			pass
		try:
			snapImage = imageCapture.captureFocusedImage(allowClipboardFallback=conf["useClipboardFallback"])
		except Exception:
			pass
		try:
			snapWindow = imageCapture.captureActiveWindow()
		except Exception:
			pass
		try:
			snapScreen = imageCapture.captureFullScreen()
		except Exception:
			pass
		wx.CallAfter(
			self._showQuickActionsDialog,
			snapText,
			snapImage,
			snapWindow,
			snapScreen,
			snapAudio,
		)

	def _showQuickActionsDialog(self, snapText, snapImage, snapWindow, snapScreen, snapAudio):
		actions = [
			_("Prompt presets for selected text..."),
			_("Ask a question about the focused image..."),
			_("Ask a question about the entire screen..."),
			_("Describe active window only"),
			_("Describe entire screen"),
			_("Extract text only (OCR) from focused image or window"),
			_("Compare screen changes (what changed on screen?)"),
			_("Transcribe focused audio file"),
			_("Switch AI service or model..."),
			_("Reopen last AI response"),
			_("Session conversation history..."),
		]
		dialog = wx.SingleChoiceDialog(
			gui.mainFrame,
			_("Choose an AI Assistant action:"),
			_("Genius AI Assistant Quick Actions"),
			actions,
		)
		gui.mainFrame.prePopup()
		try:
			result = dialog.ShowModal()
			idx = dialog.GetSelection()
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()
		if result != wx.ID_OK or idx < 0:
			return
		self._dispatchQuickAction(idx, snapText, snapImage, snapWindow, snapScreen, snapAudio)

	def _dispatchQuickAction(self, idx: int, snapText, snapImage, snapWindow, snapScreen, snapAudio):
		conf = config.conf[CONFIG_SECTION]
		if idx == 0:
			if not snapText:
				ui.message(_("No text selected. Select some text, then try again."))
				return
			conv = self._newConversation(forVision=False)
			if conv:
				self._showPromptPresetsDialog(conv, snapText, features.getAllPresets(conf["customPresets"]))
			return
		if idx == 1:
			if snapImage is None:
				ui.message(_("No focused image was found."))
				return
			conv = self._newConversation(forVision=True)
			if conv:
				self._askAboutCapturedVisual(
					conv, snapImage, _("Type your question about the focused image:"), _("Image answer")
				)
			return
		if idx == 2:
			if snapScreen is None:
				ui.message(_("Could not capture the screen."))
				return
			self._lastScreenSnapshot = snapScreen
			conv = self._newConversation(forVision=True)
			if conv:
				self._askAboutCapturedVisual(
					conv, snapScreen, _("Type your question about the screen:"), _("Screen answer")
				)
			return
		if idx == 3:
			if snapWindow is None:
				ui.message(_("Could not capture the active window."))
				return
			conv = self._newConversation(forVision=True)
			if conv:
				base = (conv.settings["imagePrompt"] or "").strip() or features.DEFAULT_WINDOW_PROMPT
				self._send(
					conv,
					base,
					_("Describe active window"),
					MODE_WINDOW,
					images=[snapWindow.toAttachmentDict()],
					windowTitle=_("Active window description"),
					progressMessage=_("Describing the active window with {model}, please wait."),
				)
			return
		if idx == 4:
			if snapScreen is None:
				ui.message(_("Could not capture the screen."))
				return
			self._lastScreenSnapshot = snapScreen
			conv = self._newConversation(forVision=True)
			if conv:
				prompt = buildScreenPrompt(conv.settings["imagePrompt"], snapScreen.sourceLabel)
				self._send(
					conv,
					prompt,
					_("Describe screen"),
					MODE_WINDOW,
					images=[snapScreen.toAttachmentDict()],
					windowTitle=_("Screen description"),
					progressMessage=_("Describing the screen with {model}, please wait."),
				)
			return
		if idx == 5:
			target = snapImage or snapWindow
			if target is None:
				ui.message(_("Could not capture an image for text extraction."))
				return
			conv = self._newConversation(forVision=True)
			if conv:
				self._send(
					conv,
					features.DEFAULT_OCR_PROMPT,
					_("Extract text (OCR)"),
					MODE_WINDOW,
					images=[target.toAttachmentDict()],
					windowTitle=_("Extracted text (OCR)"),
					progressMessage=_("Reading text from image with {model}, please wait."),
				)
			return
		if idx == 6:
			if snapScreen is None:
				ui.message(_("Could not capture the screen."))
				return
			previous = self._lastScreenSnapshot
			self._lastScreenSnapshot = snapScreen
			if previous is None:
				ui.message(
					_(
						"Baseline screen snapshot saved. Perform your action, then run Compare screen "
						"changes again to hear what changed."
					)
				)
				return
			conv = self._newConversation(forVision=True)
			if conv:
				self._send(
					conv,
					features.DEFAULT_SCREEN_DIFF_PROMPT,
					_("What changed on screen?"),
					MODE_WINDOW,
					images=[previous.toAttachmentDict(), snapScreen.toAttachmentDict()],
					windowTitle=_("Screen changes"),
					progressMessage=_("Comparing screen changes with {model}, please wait."),
				)
			return
		if idx == 7:
			if snapAudio is not None:
				self._sendCapturedAudio(snapAudio, MODE_WINDOW)
			else:
				self.startAudioRequest(MODE_WINDOW)
			return
		if idx == 8:
			self._showQuickModelSwitcher()
			return
		if idx == 9:
			entry = self._history.latest()
			if entry is None:
				ui.message(_("There is no AI response from this session to reopen yet."))
			else:
				self._openHistoryEntry(entry)
			return
		if idx == 10:
			entries = self._history.items()
			if not entries:
				ui.message(_("No AI responses have been recorded in this session yet."))
			else:
				self._showHistoryDialog(entries)

	def _showQuickModelSwitcher(self):
		conf = config.conf[CONFIG_SECTION]
		dialog = QuickModelDialog(gui.mainFrame, conf)
		gui.mainFrame.prePopup()
		try:
			if dialog.ShowModal() == wx.ID_OK:
				msg = dialog.applySelection()
				ui.message(msg)
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()

	def _openHistoryEntry(self, entry: features.HistoryEntry):
		try:
			ResponseWindow(entry.conversation, entry.displayText, self._followUp, entry.title)
		except Exception:
			log.error("AI Assistant: could not reopen response window", exc_info=True)
			ui.browseableMessage(entry.displayText, entry.title)

	def _showHistoryDialog(self, entries: List[features.HistoryEntry]):
		dialog = wx.SingleChoiceDialog(
			gui.mainFrame,
			_("Select a previous AI response from this session to reopen:"),
			_("AI Assistant Session History"),
			[e.label() for e in entries],
		)
		gui.mainFrame.prePopup()
		try:
			result = dialog.ShowModal()
			idx = dialog.GetSelection()
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()
		if result == wx.ID_OK and 0 <= idx < len(entries):
			self._openHistoryEntry(entries[idx])

	def _askQuestion(self, conversation: Conversation, text: Optional[str]):
		"""Show the question dialog, then send the question."""
		if text:
			message = _("Type your question about the selected text:")
		else:
			message = _("Nothing is selected. Type your question:")
		dialog = wx.TextEntryDialog(gui.mainFrame, message, _("Ask the AI"))
		gui.mainFrame.prePopup()
		try:
			result = dialog.ShowModal()
			question = dialog.GetValue().strip()
		finally:
			dialog.Destroy()
			gui.mainFrame.postPopup()
		if result != wx.ID_OK or not question:
			return
		self._send(conversation, buildQuestionPrompt(question, text), question, MODE_WINDOW)

	def _followUp(self, window: ResponseWindow, question: str) -> bool:
		"""Send a follow-up question from an answer window."""
		if self._isBusy():
			return False
		return self._send(window.conversation, question, question, MODE_FOLLOW_UP, window)

	def _cleanupStreamState(self, token: int):
		self._streamWindows.pop(token, None)
		self._streamBuffers.pop(token, None)
		self._streamSpokenCount.pop(token, None)

	def _send(
		self,
		conversation: Conversation,
		prompt: str,
		question: str,
		mode: str,
		window: Optional[ResponseWindow] = None,
		images: Optional[List[Dict[str, Any]]] = None,
		audio: Optional[List[Dict[str, Any]]] = None,
		windowTitle: Optional[str] = None,
		progressMessage: Optional[str] = None,
	) -> bool:
		"""Start one request in the background. Returns ``False`` if busy."""
		if self._isBusy():
			return False
		self._tokenCounter += 1
		token = self._tokenCounter
		self._activeToken = token
		userMsg: Dict[str, Any] = {"role": "user", "content": prompt}
		if images:
			userMsg["images"] = images
		if audio:
			userMsg["audio"] = audio
		messages = conversation.messages + [userMsg]
		if progressMessage:
			ui.message(progressMessage.format(model=conversation.modelInfo["id"]))
		elif images:
			ui.message(
				_("Describing image with {model}, please wait.").format(
					model=conversation.modelInfo["id"]
				)
			)
		elif audio:
			ui.message(
				_("Transcribing audio with {model}, please wait.").format(
					model=conversation.modelInfo["id"]
				)
			)
		else:
			ui.message(
				_("Sending to {model}, please wait.").format(model=conversation.modelInfo["id"])
			)
		if conversation.settings["beepWhileWaiting"]:
			self._beeper.Start(BEEP_INTERVAL)

		useStream = bool(conversation.settings.get("streamResponses")) and mode in (
			MODE_WINDOW,
			MODE_FOLLOW_UP,
		)
		if useStream:
			cleaner = cleanMarkdown if conversation.settings["cleanMarkdown"] else None
			self._streamBuffers[token] = streaming.SentenceSpeechBuffer(cleaner=cleaner)
			self._streamSpokenCount[token] = 0
			if mode == MODE_FOLLOW_UP and _isAlive(window):
				window.beginStreamTurn(question)
				self._streamWindows[token] = window

		threading.Thread(
			target=self.worker,
			args=(token, conversation, messages, question, mode, window, windowTitle, useStream),
			name="AiAssistantRequest",
			daemon=True,
		).start()
		return True

	def _onStreamDeltaMain(
		self,
		token: int,
		conversation: Conversation,
		mode: str,
		windowTitle: Optional[str],
		delta: str,
	):
		"""Handle one streamed chunk on NVDA's main thread."""
		if token != self._activeToken or not delta:
			return
		# Stop progress beeps as soon as live text begins arriving.
		self._beeper.Stop()
		win = self._streamWindows.get(token)
		if win is None and mode == MODE_WINDOW:
			title = windowTitle or _("AI response")
			try:
				win = ResponseWindow(conversation, "", self._followUp, title)
				win.beginStreamTurn()
				self._streamWindows[token] = win
			except Exception:
				log.debugWarning("AI Assistant: could not open streaming window", exc_info=True)
		if _isAlive(win):
			win.appendStreamChunk(delta)
		buf = self._streamBuffers.get(token)
		if buf is not None and conversation.settings["readResponse"]:
			for sentence in buf.feed(delta):
				self._streamSpokenCount[token] = self._streamSpokenCount.get(token, 0) + 1
				speech.speakMessage(sentence)

	def worker(
		self,
		token: int,
		conversation: Conversation,
		messages: List[Dict[str, Any]],
		question: str,
		mode: str,
		window: Optional[ResponseWindow],
		windowTitle: Optional[str] = None,
		useStream: bool = False,
	):
		"""Run one request off the main thread and post the outcome back."""
		try:
			if conversation.serviceId == "openrouter":
				conversation.modelInfo = resolveOpenRouterModel(
					conversation.modelInfo, conversation.settings["requestTimeout"]
				)
			onDelta = None
			if useStream:
				onDelta = lambda chunk: wx.CallAfter(
					self._onStreamDeltaMain, token, conversation, mode, windowTitle, chunk
				)
			result = requestCompletion(
				conversation.serviceId,
				conversation.modelInfo,
				conversation.apiKey,
				conversation.settings["systemPrompt"],
				messages,
				conversation.settings,
				isCancelled=lambda: token != self._activeToken,
				onDelta=onDelta,
			)
			outcome = (
				self.presentResult,
				(token, conversation, messages, question, result, mode, window, windowTitle),
			)
		except AiAssistantError as e:
			log.warning("AI Assistant: {0}".format(e))
			outcome = (self.presentError, (str(e),))
		except Exception as e:
			log.error("AI Assistant: unexpected failure", exc_info=True)
			outcome = (self.presentError, (_("Something went wrong. {error}").format(error=e),))
		wx.CallAfter(self._deliver, token, *outcome)

	def _deliver(self, token: int, handler: Callable, args: tuple):
		"""Hand an outcome to ``handler`` unless its request was cancelled."""
		if token != self._activeToken:
			self._cleanupStreamState(token)
			log.debug("AI Assistant: dropping the outcome of a cancelled request")
			return
		self._activeToken = None
		self._beeper.Stop()
		try:
			handler(*args)
		finally:
			self._cleanupStreamState(token)

	def presentError(self, message: str):
		"""Speak a failure on the main thread."""
		ui.message(message)

	def presentResult(
		self,
		token: int,
		conversation: Conversation,
		messages: List[Dict[str, Any]],
		question: str,
		result: str,
		mode: str,
		window: Optional[ResponseWindow],
		windowTitle: Optional[str] = None,
	):
		"""Show, speak or copy one answer. Always called on the main thread."""
		settings = conversation.settings
		raw = tidyWhitespace(result)
		self._lastResponse = raw
		conversation.messages = messages + [{"role": "assistant", "content": raw}]
		readable = tidyWhitespace(cleanMarkdown(raw)) if settings["cleanMarkdown"] else raw

		streamWin = self._streamWindows.get(token)
		streamBuf = self._streamBuffers.get(token)
		spokenSentences = self._streamSpokenCount.get(token, 0)
		title = windowTitle or _("AI response")

		if mode == MODE_FOLLOW_UP:
			targetWin = streamWin if _isAlive(streamWin) else window
			if not _isAlive(targetWin):
				ui.message(
					_("The answer arrived after its window was closed. Use the copy last response command.")
				)
				return
			if streamWin is not None:
				targetWin.finishStreamTurn(readable)
			else:
				targetWin.appendAnswer(question, readable)
			self._history.add(
				features.HistoryEntry(
					title=targetWin.GetTitle(),
					questionSummary=question,
					serviceId=conversation.serviceId,
					modelId=conversation.modelInfo["id"],
					conversation=conversation,
					displayText=targetWin.outputCtrl.GetValue(),
				)
			)
			if settings["readResponse"]:
				if streamBuf is not None and spokenSentences > 0:
					tail = streamBuf.flush()
					if tail:
						speech.speakMessage(tail)
				else:
					wx.CallLater(150, speech.speakMessage, readable)
			return

		if mode == MODE_WINDOW:
			openedWin = None
			if _isAlive(streamWin):
				streamWin.finishStreamTurn(readable)
				openedWin = streamWin
			else:
				try:
					openedWin = ResponseWindow(conversation, readable, self._followUp, title)
				except Exception:
					log.error("AI Assistant: could not open the response window", exc_info=True)
					ui.browseableMessage(readable, title)
			self._history.add(
				features.HistoryEntry(
					title=title,
					questionSummary=question,
					serviceId=conversation.serviceId,
					modelId=conversation.modelInfo["id"],
					conversation=conversation,
					displayText=openedWin.outputCtrl.GetValue() if _isAlive(openedWin) else readable,
				)
			)
			if settings["readResponse"]:
				if streamBuf is not None and spokenSentences > 0:
					tail = streamBuf.flush()
					if tail:
						speech.speakMessage(tail)
				else:
					wx.CallLater(150, speech.speakMessage, readable)
			return

		self._history.add(
			features.HistoryEntry(
				title=title,
				questionSummary=question,
				serviceId=conversation.serviceId,
				modelId=conversation.modelInfo["id"],
				conversation=conversation,
				displayText=readable,
			)
		)
		toCopy = (
			tidyWhitespace(cleanMarkdown(raw)) if settings["cleanMarkdownOnCopy"] else raw
		)
		copied = copyToClipboard(toCopy)
		if copied and settings["speakOnCopy"]:
			speech.speakMessage(readable)
