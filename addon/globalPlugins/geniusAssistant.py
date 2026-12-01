# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""Send selected text to a large language model and read, show or copy the reply.

Two gestures drive the add-on:

* ``control+shift+k`` shows the reply in a window, where follow-up questions
  can be asked.
* ``control+shift+l`` copies the reply to the clipboard without showing anything.

Every network call happens on a background thread. Everything that touches NVDA
or wx is marshalled back onto the main thread with :func:`wx.CallAfter`.
"""

import json
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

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
	"maxTokens": "integer(default=2048, min=64, max=32000)",
	"temperature": "float(default=0.7, min=0.0, max=1.0)",
	"reasoningEffort": 'option("low", "medium", "high", "xhigh", default="low")',
	"requestTimeout": "integer(default=60, min=10, max=300)",
	"read_response": "boolean(default=True)",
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
	"""Describe one model together with the request quirks it needs.

	:param tokenParam: Name of the output length field in the request body.
	:param temperature: ``False`` for models that reject a sampling temperature.
	:param effort: How reasoning effort is sent: ``"openai"``, ``"anthropic"``,
		``"gemini"``, ``"openrouter"``, or ``None`` when the model has no control.
	:param effortValues: The effort levels this model accepts. Anything the user
		asks for outside this set is stepped down rather than sent and rejected.
	:param minTokens: Floor applied to the configured output budget, so hidden
		reasoning tokens cannot swallow the whole allowance.
	:param known: ``False`` for a hand typed model the add-on knows nothing about.
	"""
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
	"""Return the effort to send, stepped down to what this model accepts.

	Providers moved at different speeds: the GPT-5.6 family understands six
	levels, older OpenAI models understand three. Sending a level a model does
	not know is a hard request error, so pick the strongest one it does know
	without exceeding what the user asked for.
	"""
	allowed = [value for value in (modelInfo.get("effortValues") or ()) if value in EFFORT_LADDER]
	if not allowed:
		return None
	if requested in allowed:
		return requested
	wanted = EFFORT_LADDER.index(requested) if requested in EFFORT_LADDER else EFFORT_LADDER.index("high")
	# "none" switches reasoning off entirely, which is never a step down the
	# user asked for, so only fall back to it when nothing else is offered.
	atOrBelow = [
		value for value in allowed if value != "none" and EFFORT_LADDER.index(value) <= wanted
	]
	if atOrBelow:
		return max(atOrBelow, key=EFFORT_LADDER.index)
	above = [value for value in allowed if value != "none"]
	if above:
		return min(above, key=EFFORT_LADDER.index)
	return None


# Reasoning models spend part of the output budget on hidden reasoning tokens,
# so they get a floor well above the visible reply.
_REASONING_FLOOR = 4096

PROVIDERS: Dict[str, Dict[str, Any]] = {
	"openai": {
		"label": _("OpenAI (GPT)"),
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
	"anthropic": {
		"label": _("Anthropic (Claude)"),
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
		"label": _("xAI (Grok)"),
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
		"label": _("Google (Gemini)"),
		"keyOption": "geminiApiKey",
		"keyLabel": _("Google &Gemini API key:"),
		# Every Gemini 3 model thinks before answering, whether asked to or not,
		# and that thinking comes out of the output budget. Without a floor and
		# a thinking level, short budgets came back empty and long ones slow.
		"models": [
			_model(
				"gemini-3.8-flash",
				_("The newest Gemini. Fast, and strong on most tasks."),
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
				_("Gemini Pro preview. The most capable Gemini, for complex reasoning."),
				effort="gemini",
				effortValues=_GEMINI_EFFORT,
				minTokens=_REASONING_FLOOR,
			),
		],
	},
	"cohere": {
		"label": _("Cohere (Command)"),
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
		"label": _("OpenRouter (models from many companies, one key)"),
		"keyOption": "openrouterApiKey",
		"keyLabel": _("Ope&nRouter API key:"),
		# A short list of good starting points. The full catalogue can be loaded
		# from the settings panel. OpenRouter translates each request for the
		# underlying provider itself, so every model here shares one request
		# shape and only reasoning support differs.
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
PROVIDER_ORDER: List[str] = ["openai", "anthropic", "xai", "gemini", "cohere", "openrouter"]

#: The OpenRouter catalogue, keyed by model identifier, once it has been
#: downloaded. Filled from a worker thread, read from anywhere; whole dict
#: replacement is atomic, so readers never see a half built catalogue.
_openRouterCatalog: Dict[str, Dict[str, Any]] = {}


def getProvider(serviceId: str) -> Dict[str, Any]:
	"""Return the provider record for ``serviceId``, falling back to OpenAI."""
	return PROVIDERS.get(serviceId) or PROVIDERS["openai"]


def getModelIds(serviceId: str) -> List[str]:
	"""Return the identifiers of every model offered by ``serviceId``.

	For OpenRouter the recommended models come first, followed by every other
	model in the downloaded catalogue in alphabetical order.
	"""
	ids = [entry["id"] for entry in getProvider(serviceId)["models"]]
	if serviceId == "openrouter":
		catalog = _openRouterCatalog
		ids.extend(sorted(identifier for identifier in catalog if identifier not in ids))
	return ids


def findModel(serviceId: str, modelId: str) -> Dict[str, Any]:
	"""Look ``modelId`` up in ``serviceId``.

	An unknown identifier is treated as a hand typed custom model: it keeps the
	provider's most conservative request shape so that a brand new model the
	add-on has never heard of still works.
	"""
	for entry in getProvider(serviceId)["models"]:
		if entry["id"] == modelId:
			return entry
	if serviceId == "openrouter":
		entry = _openRouterCatalog.get(modelId)
		if entry:
			return entry
		# OpenRouter quietly drops parameters a model does not support, so an
		# unknown model can still be offered a temperature and an effort.
		return _model(
			modelId,
			_("A model the add-on has no details for yet. Load the full model list to see a description."),
			effort="openrouter",
			effortValues=EFFORT_LEVELS,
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
		# Translators: Part of a model description.
		parts.append(_("Free to use."))
	elif inputPrice is not None and outputPrice is not None:
		parts.append(
			# Translators: Part of a model description. Prices are in US dollars.
			_("Costs {input} dollars per million tokens read and {output} per million written.").format(
				input=inputPrice, output=outputPrice
			)
		)
	if reasons:
		# Translators: Part of a model description.
		parts.append(_("Reasons before answering."))
	context = entry.get("context_length")
	if isinstance(context, int) and context > 0:
		parts.append(
			# Translators: Part of a model description. {count} is a number of tokens.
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
	"""Convert one OpenRouter catalogue entry into the add-on's model record.

	Returns ``None`` for anything that cannot answer a chat request with text,
	such as image generators or batch only variants.
	"""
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
	"""Download OpenRouter's public model list and remember it for this session.

	No key is sent; the catalogue is public.
	"""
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


def resolveOpenRouterModel(modelInfo: Dict[str, Any], timeout: int) -> Dict[str, Any]:
	"""Fill in what the add-on knows about an OpenRouter model typed by hand.

	Called from the worker thread. When the catalogue has not been downloaded
	yet it is fetched once, so a model chosen from the full list in an earlier
	session gets its proper request shape. A failure here is not fatal: the
	request simply goes ahead with the generic shape.
	"""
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
	"""Strip markdown syntax while keeping the words a screen reader must read.

	Fenced code blocks keep their contents. The previous release deleted them
	outright, which silently threw away the answer whenever it was code.
	"""
	if not text:
		return ""
	# Keep the body of a fenced block, drop the fence and its language tag.
	text = re.sub(r"```[^\n`]*\n(.*?)```", r"\1", text, flags=re.DOTALL)
	text = text.replace("```", "")
	# Inline code, links and images.
	text = re.sub(r"`([^`]*)`", r"\1", text)
	text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
	text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
	# Headings, block quotes and horizontal rules.
	text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
	text = re.sub(r"^\s{0,3}>\s?", "", text, flags=re.MULTILINE)
	text = re.sub(r"^\s{0,3}([*_-])(\s*\1){2,}\s*$", "", text, flags=re.MULTILINE)
	# Emphasis. Longest markers first so bold is not mistaken for italic.
	text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"___(.+?)___", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
	text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"\1", text, flags=re.DOTALL)
	# Bullets. Numbered lists keep their numbers so ordering survives.
	text = re.sub(r"^(\s*)[*+-]\s+", r"\1", text, flags=re.MULTILINE)
	# Table separator rows are pure noise. Table cell borders are read as
	# "bar", so turn them into commas while keeping the cell text.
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
		# OpenRouter wraps failures from the model's own provider. Its outer
		# message is often just "Provider returned error", so prefer the
		# provider's own explanation and say which provider it was.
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
			# Translators: {message} is an error, {provider} the company that sent it.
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
			# Translators: Reported when the account has run out of credit.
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
			# Translators: Reported when the service does not know the chosen model.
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
		# Translators: {code} is an HTTP status code, {message} the service's explanation.
		_("The AI service returned an error {code}. {message}").format(
			code=code, message=message or _("No further detail was given.")
		)
	)


def _sendRequest(request: urllib.request.Request, timeout: int) -> Any:
	"""Send ``request`` and decode the JSON reply.

	Every network and protocol failure is converted into an
	:class:`AiAssistantError` carrying a sentence worth speaking aloud.
	"""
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
			# Translators: {reason} explains why the connection failed.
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
	# Some services, OpenRouter among them, report a failure with a successful
	# status and an error object in the body.
	if response.get("error") and not (response.get("choices") or response.get("content")):
		raise AiAssistantError(_withDetail(
			_("The AI service could not answer."),
			_extractErrorMessage(response),
		))
	return response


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
		# Some deployments return the newer list-of-blocks content shape.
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
				# Translators: {reason} is the service's explanation for declining.
				_("The model declined to answer. {reason}").format(reason=refusal)
			)
		raise AiAssistantError(_("The AI service returned an empty answer."))
	return content


def _openAiMessages(systemPrompt: str, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
	"""Prefix the conversation with the system prompt in OpenAI's shape."""
	result: List[Dict[str, str]] = []
	if systemPrompt:
		result.append({"role": "system", "content": systemPrompt})
	result.extend({"role": m["role"], "content": m["content"]} for m in messages)
	return result


def callOpenAiCompatible(
	url: str,
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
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
	response = postJson(
		url,
		{"Authorization": "Bearer {0}".format(apiKey)},
		payload,
		settings["requestTimeout"],
	)
	return _readChatCompletion(response)


def callOpenRouter(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
) -> str:
	"""Call OpenRouter, which relays the request to the model's own provider.

	OpenRouter takes one request shape for every model and converts it for the
	provider behind it, so the per model quirks the direct providers need
	(which token field, whether a temperature is allowed) are handled there.
	Reasoning effort is sent in OpenRouter's own ``reasoning`` object.
	"""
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
			# The reasoning still happens; it is simply not sent back, since
			# only the answer is ever shown or spoken.
			payload["reasoning"] = {"effort": effort, "exclude": True}
	response = postJson(
		OPENROUTER_CHAT_URL,
		{
			"Authorization": "Bearer {0}".format(apiKey),
			# Optional attribution headers OpenRouter uses to name the app.
			"HTTP-Referer": ADDON_URL,
			"X-Title": "Genius AI Assistant for NVDA",
		},
		payload,
		settings["requestTimeout"],
	)
	return _readChatCompletion(response)


def callAnthropic(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
) -> str:
	"""Call the Anthropic messages API."""
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"max_tokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
		"messages": [{"role": m["role"], "content": m["content"]} for m in messages],
	}
	if systemPrompt:
		payload["system"] = systemPrompt
	if modelInfo["temperature"]:
		payload["temperature"] = settings["temperature"]
	if modelInfo["effort"] == "anthropic":
		# Current Claude models reason by default. Effort keeps that affordable
		# and, more importantly for a screen reader, keeps the wait short.
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			payload["output_config"] = {"effort": effort}
	response = postJson(
		"https://api.anthropic.com/v1/messages",
		{"x-api-key": apiKey, "anthropic-version": "2023-06-01"},
		payload,
		settings["requestTimeout"],
	)
	if response.get("stop_reason") == "refusal":
		raise AiAssistantError(_("The model declined to answer this request."))
	blocks = response.get("content") or []
	if isinstance(blocks, str):
		return blocks.strip()
	# Skip thinking blocks. Reading content[0] blindly broke on every reasoning
	# model, because the first block is the model's reasoning, not the answer.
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


def callGemini(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
) -> str:
	"""Call the Google Gemini generateContent endpoint."""
	generationConfig: Dict[str, Any] = {
		"temperature": settings["temperature"],
		"maxOutputTokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
	}
	if modelInfo["effort"] == "gemini":
		effort = resolveEffort(modelInfo, settings["reasoningEffort"])
		if effort:
			generationConfig["thinkingConfig"] = {"thinkingLevel": effort}
	payload: Dict[str, Any] = {
		"contents": [
			{
				# Gemini calls the assistant side of a conversation "model".
				"role": "model" if m["role"] == "assistant" else "user",
				"parts": [{"text": m["content"]}],
			}
			for m in messages
		],
		"generationConfig": generationConfig,
	}
	if systemPrompt:
		payload["systemInstruction"] = {"parts": [{"text": systemPrompt}]}
	# The key travels in a header rather than the query string, so it cannot
	# leak into the NVDA log through a URL in an error message.
	url = "https://generativelanguage.googleapis.com/v1beta/models/{0}:generateContent".format(
		urllib.parse.quote(modelInfo["id"], safe="")
	)
	response = postJson(url, {"x-goog-api-key": apiKey}, payload, settings["requestTimeout"])
	feedback = response.get("promptFeedback") or {}
	if feedback.get("blockReason"):
		raise AiAssistantError(
			# Translators: {reason} is Google's machine readable block reason.
			_("Google blocked this request. Reason: {reason}").format(reason=feedback["blockReason"])
		)
	candidates = response.get("candidates") or []
	if not candidates:
		raise AiAssistantError(_("The AI service returned no answer."))
	candidate = candidates[0]
	parts = (candidate.get("content") or {}).get("parts") or []
	# Thought summaries, when present, are flagged and are not the answer.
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
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
) -> str:
	"""Call the Cohere version 2 chat API."""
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


def requestCompletion(
	serviceId: str,
	modelInfo: Dict[str, Any],
	apiKey: str,
	systemPrompt: str,
	messages: List[Dict[str, str]],
	settings: Dict[str, Any],
) -> str:
	"""Dispatch one completion request to the configured provider.

	``messages`` is the whole conversation so far, as a list of
	``{"role": "user" or "assistant", "content": text}``, ending with the
	user's newest message.
	"""
	if serviceId == "openai":
		return callOpenAiCompatible(
			"https://api.openai.com/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			messages,
			settings,
		)
	if serviceId == "xai":
		return callOpenAiCompatible(
			"https://api.x.ai/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			messages,
			settings,
		)
	if serviceId == "openrouter":
		return callOpenRouter(apiKey, modelInfo, systemPrompt, messages, settings)
	if serviceId == "anthropic":
		return callAnthropic(apiKey, modelInfo, systemPrompt, messages, settings)
	if serviceId == "gemini":
		return callGemini(apiKey, modelInfo, systemPrompt, messages, settings)
	if serviceId == "cohere":
		return callCohere(apiKey, modelInfo, systemPrompt, messages, settings)
	raise AiAssistantError(_("No AI service is configured."))


class Conversation:
	"""One exchange with a model, kept so follow-up questions have context.

	The service, model, key and settings are fixed when the conversation
	starts, so changing settings mid conversation cannot mix two models.
	"""

	def __init__(self, serviceId: str, modelInfo: Dict[str, Any], apiKey: str, settings: Dict[str, Any]):
		self.serviceId = serviceId
		self.modelInfo = modelInfo
		self.apiKey = apiKey
		self.settings = settings
		self.messages: List[Dict[str, str]] = []


def _isAlive(window: Optional[wx.Window]) -> bool:
	"""Whether a wx window still exists. Destroyed wx objects are falsy."""
	try:
		return bool(window)
	except RuntimeError:
		return False


class ResponseWindow(wx.Frame):
	"""A window showing an answer, with a field for follow-up questions.

	The answer field is read only and navigable by caret, so NVDA can read it
	line by line, word by word or character by character. Each follow-up and
	its answer are added below the earlier ones, and the caret is placed at the
	start of the newest answer. Escape closes the window from any control.
	"""

	def __init__(self, conversation: Conversation, text: str, onFollowUp: Callable, title: str):
		super(ResponseWindow, self).__init__(
			gui.mainFrame,
			title=title,
			size=(760, 600),
			style=wx.DEFAULT_FRAME_STYLE,
		)
		self.conversation = conversation
		self._onFollowUp = onFollowUp
		#: The newest answer, which the copy button copies.
		self.latestAnswer = text
		panel = wx.Panel(self)
		sizer = wx.BoxSizer(wx.VERTICAL)
		self.outputCtrl = wx.TextCtrl(
			panel,
			value=text,
			style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2,
		)
		# Translators: The accessible name of the read only answer field.
		self.outputCtrl.SetName(_("AI response"))
		self.outputCtrl.Bind(wx.EVT_KEY_DOWN, self.onOutputKeyDown)
		sizer.Add(self.outputCtrl, proportion=1, flag=wx.EXPAND | wx.ALL, border=8)

		followUpSizer = wx.BoxSizer(wx.HORIZONTAL)
		# Translators: The label of the field for asking a follow-up question.
		followUpLabel = wx.StaticText(panel, label=_("Ask a &follow-up question, then press Enter:"))
		self.followUpEdit = wx.TextCtrl(panel, style=wx.TE_PROCESS_ENTER)
		self.followUpEdit.Bind(wx.EVT_TEXT_ENTER, self.onSend)
		# Translators: A button that sends the follow-up question.
		self.sendButton = wx.Button(panel, label=_("&Send"))
		self.sendButton.Bind(wx.EVT_BUTTON, self.onSend)
		followUpSizer.Add(followUpLabel, flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=8)
		followUpSizer.Add(self.followUpEdit, proportion=1, flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=8)
		followUpSizer.Add(self.sendButton, flag=wx.ALIGN_CENTER_VERTICAL)
		sizer.Add(followUpSizer, flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=8)

		buttons = wx.BoxSizer(wx.HORIZONTAL)
		# Translators: A button that puts the newest answer on the clipboard.
		self.copyButton = wx.Button(panel, label=_("&Copy answer to clipboard"))
		self.copyButton.Bind(wx.EVT_BUTTON, self.onCopy)
		# Translators: A button that closes the answer window.
		self.closeButton = wx.Button(panel, wx.ID_CLOSE, label=_("Cl&ose"))
		self.closeButton.Bind(wx.EVT_BUTTON, lambda evt: self.Close())
		buttons.Add(self.copyButton, flag=wx.RIGHT, border=8)
		buttons.Add(self.closeButton)
		sizer.Add(buttons, flag=wx.ALL | wx.ALIGN_RIGHT, border=8)
		panel.SetSizer(sizer)
		# Escape used to work only while the answer field had focus. A char
		# hook on the frame sees it whichever control is focused.
		self.Bind(wx.EVT_CHAR_HOOK, self.onCharHook)
		self.Bind(wx.EVT_CLOSE, self.onClose)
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
		# Handled here rather than with an accelerator, so control+c in the
		# follow-up field still copies that field's own selection.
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

	def onSend(self, event):
		question = self.followUpEdit.GetValue().strip()
		if not question:
			# Translators: Spoken when the follow-up field is empty.
			ui.message(_("Type a question first."))
			self.followUpEdit.SetFocus()
			return
		if self._onFollowUp(self, question):
			self.followUpEdit.SetValue("")

	def appendAnswer(self, question: str, answer: str):
		"""Add a follow-up and its answer, and move the caret to the answer."""
		self.latestAnswer = answer
		# Translators: Introduces the user's own follow-up question in the transcript.
		heading = _("You asked: {question}").format(question=question)
		self.outputCtrl.AppendText("\n\n{0}\n\n".format(heading))
		answerStart = self.outputCtrl.GetLastPosition()
		self.outputCtrl.AppendText(answer)
		self.outputCtrl.SetFocus()
		self.outputCtrl.SetInsertionPoint(answerStart)
		self.outputCtrl.ShowPosition(answerStart)

	def onClose(self, event):
		self.Destroy()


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
		# Translators: Closes the explanation window.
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
		# Translators: Spoken when there was nothing to copy.
		ui.message(_("Nothing to copy."))
		return False
	try:
		api.copyToClip(text)
	except Exception:
		log.error("AI Assistant: could not copy the response to the clipboard", exc_info=True)
		# Translators: Spoken when the clipboard could not be written to.
		ui.message(_("Could not copy to the clipboard."))
		return False
	ui.message(
		# Translators: {count} is the number of characters copied.
		_("Response copied to clipboard, {count} characters.").format(count=len(text))
	)
	return True


if hasattr(wx, "Accessible"):

	class _DescribedAccessible(wx.Accessible):
		"""Give a control an accessible description and leave the rest native.

		NVDA reads the description after the control's name and value when it
		gains focus, as long as "Report object descriptions" is on, which it is
		by default. Every other property returns "not implemented", which makes
		wx fall back to the control's standard accessible object, so labels and
		values are untouched.
		"""

		def __init__(self, window: wx.Window, description: str):
			super(_DescribedAccessible, self).__init__(window)
			self._description = description

		def GetDescription(self, childId):
			if childId == wx.ACC_SELF:
				return (wx.ACC_OK, self._description)
			return (wx.ACC_NOT_IMPLEMENTED, "")

else:  # pragma: no cover - every NVDA build ships wx with accessibility.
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
		# Settings saved before this version had a single model and custom
		# model. They belong to whichever service was active at the time.
		result[current] = {"model": conf["selectedModel"], "custom": conf["customModel"]}
	return result


class AiAssistantSettingsPanel(settingsDialogs.SettingsPanel):
	"""The AI Assistant category of NVDA's settings dialog."""

	# Translators: The title of the add-on's settings category.
	title = _("AI Assistant")
	# Translators: Read when the settings category is opened.
	panelDescription = _(
		"Most settings are explained when they get focus. "
		"Use the Explain these settings button at the end for all the explanations at once."
	)

	def makeSettings(self, settingsSizer):
		helper = guiHelper.BoxSizerHelper(self, sizer=settingsSizer)
		conf = config.conf[CONFIG_SECTION]
		self.modelIds: List[str] = []
		#: (label, explanation) pairs, in panel order, for the explain button.
		self._explanations: List[tuple] = []
		self._serviceModels = loadServiceModels(conf)
		self._fetching = False

		# Translators: A combo box listing the available AI services.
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
			"The company whose AI answers your questions. You need an API key for the one you choose. "
			"OpenRouter is a single account that gives access to models from OpenAI, Anthropic, Google, "
			"xAI, DeepSeek, Meta and many others, so it is the easiest way to try new models."
		))

		# Translators: A combo box listing the models offered by the chosen service.
		modelLabel = _("&Model:")
		self.modelChoice = helper.addLabeledControl(modelLabel, wx.Choice, choices=[])
		self.modelChoice.Bind(wx.EVT_CHOICE, self.onModelChange)
		self._explain(self.modelChoice, modelLabel, _(
			"Which model answers. The best all round choice is first. Each service remembers its own "
			"model, so switching service and back keeps your choice. The description field below says "
			"what the highlighted model is good at."
		))

		# Translators: A read only field describing the highlighted model.
		self.modelDescription = helper.addLabeledControl(
			_("Model &description:"),
			wx.TextCtrl,
			style=wx.TE_READONLY | wx.TE_MULTILINE,
			size=(-1, 64),
		)

		# Translators: A button that downloads OpenRouter's full list of models.
		fetchLabel = _("&Fetch the full model list from OpenRouter")
		self.fetchButton = helper.addItem(wx.Button(self, label=fetchLabel))
		self.fetchButton.Bind(wx.EVT_BUTTON, self.onFetchModels)
		self._explain(self.fetchButton, fetchLabel, _(
			"Only for OpenRouter. Downloads OpenRouter's current list of several hundred models and adds "
			"them to the model list, after the recommended ones, in alphabetical order. Brand new models "
			"appear here the day they are released. No key is needed and nothing about you is sent."
		))

		# Translators: A field for a model name the add-on does not list yet.
		customLabel = _("C&ustom model name for this service (leave empty to use the model above):")
		self.customModelEdit = helper.addLabeledControl(customLabel, wx.TextCtrl)
		self._explain(self.customModelEdit, customLabel, _(
			"Type the exact name of a model to use it instead of the one chosen above, for example a model "
			"released after this version of the add-on. It applies only to the service chosen above. "
			"For OpenRouter, use the company/model form, such as anthropic/claude-opus-5.5."
		))

		self._makeApiKeyControls(helper, conf)
		self._makePromptControls(helper, conf)
		self._makeGenerationControls(helper, conf)
		self._makeBehaviourControls(helper, conf)

		# Translators: A button that shows an explanation of every setting.
		self.explainButton = helper.addItem(wx.Button(self, label=_("&Explain these settings")))
		self.explainButton.Bind(wx.EVT_BUTTON, self.onExplain)

		self.refreshModels()

	def _explain(self, control: wx.Window, label: str, text: str):
		"""Attach a plain language explanation to ``control``.

		It is read by NVDA when the control gains focus, shown as a tooltip for
		mouse users, and listed by the Explain these settings button.
		"""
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

	def _makeApiKeyControls(self, helper, conf):
		"""Build one masked field per provider, all visible at once.

		Showing every key avoids controls appearing and disappearing under the
		user's focus, and lets one profile hold keys for several services.
		"""
		# Translators: The label of the group holding every API key field.
		keysSizer = wx.StaticBoxSizer(wx.VERTICAL, self, label=_("API keys"))
		keysBox = keysSizer.GetStaticBox()
		keysHelper = guiHelper.BoxSizerHelper(keysBox, sizer=keysSizer)
		helper.addItem(keysSizer, flag=wx.EXPAND)
		self.apiKeyEdits: Dict[str, wx.TextCtrl] = {}
		for serviceId in PROVIDER_ORDER:
			provider = PROVIDERS[serviceId]
			control = keysHelper.addLabeledControl(
				provider["keyLabel"],
				wx.TextCtrl,
				style=wx.TE_PASSWORD,
			)
			control.SetValue(conf[provider["keyOption"]])
			self.apiKeyEdits[serviceId] = control
			self._explain(control, provider["keyLabel"], _(
				# Translators: {service} is the name of an AI service.
				"The secret key from your {service} account. Only needed if you use {service}. "
				"It is stored in NVDA's settings on this computer and sent only to {service}."
			).format(service=provider["label"]))

	def _makePromptControls(self, helper, conf):
		"""Build the two free text fields that steer how the model answers."""
		# Translators: The label of the group holding the custom prompt fields.
		promptSizer = wx.StaticBoxSizer(wx.VERTICAL, self, label=_("Custom prompts"))
		promptBox = promptSizer.GetStaticBox()
		promptHelper = guiHelper.BoxSizerHelper(promptBox, sizer=promptSizer)
		helper.addItem(promptSizer, flag=wx.EXPAND)

		# Translators: A multi line field holding standing instructions for the model.
		systemLabel = _("Custom &instructions, sent with every request:")
		self.systemPromptEdit = promptHelper.addLabeledControl(
			systemLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 90),
		)
		self.systemPromptEdit.SetValue(conf["systemPrompt"])
		self._explain(self.systemPromptEdit, systemLabel, _(
			"Standing instructions the model follows every time, such as which language to answer in, "
			"how long answers should be, or to avoid tables and bullet points. Leave empty for none."
		))

		# Translators: A multi line field holding a template wrapped around the selection.
		templateLabel = _("&Prompt template. Use {text} where the selected text should go:")
		self.promptTemplateEdit = promptHelper.addLabeledControl(
			templateLabel,
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 90),
		)
		self.promptTemplateEdit.SetValue(conf["promptTemplate"])
		self._explain(self.promptTemplateEdit, templateLabel, _(
			"Turns control+shift+k into a fixed task. The words {text} are replaced by the text you "
			"selected. For example: Translate into French: {text}. Without {text}, the template goes "
			"above the selection. Leave empty to send the selection as it is. Typed questions and "
			"follow-ups do not use the template."
		))

	def _makeGenerationControls(self, helper, conf):
		"""Build the numeric controls that shape the answer."""
		# Translators: A spin control setting how long an answer may be.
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
			"always given at least 4096, because their hidden thinking uses the same allowance. "
			"Raise this if answers stop part way through."
		))

		# Translators: A slider setting how creative the model should be.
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
			"Also called temperature. Low values give focused, consistent answers, best for "
			"facts, translation and proofreading. High values give more varied wording, better for "
			"brainstorming. 70 is a good middle. Many newer reasoning models ignore this setting."
		))

		# Translators: A combo box choosing how hard reasoning models think.
		effortLabel = _("&Reasoning effort, where the model supports it:")
		self.effortChoice = helper.addLabeledControl(
			effortLabel,
			wx.Choice,
			choices=[
				# Translators: The quickest reasoning setting.
				_("Low, fastest replies"),
				# Translators: The second reasoning setting.
				_("Medium"),
				# Translators: The third reasoning setting.
				_("High"),
				# Translators: The most thorough reasoning setting.
				_("Extra high, slowest and most thorough"),
			],
		)
		currentEffort = conf["reasoningEffort"]
		self.effortChoice.SetSelection(
			EFFORT_LEVELS.index(currentEffort) if currentEffort in EFFORT_LEVELS else 0
		)
		self._explain(self.effortChoice, effortLabel, _(
			"Many newer models think privately before they answer. This sets how long. Low answers in a "
			"few seconds and suits everyday questions. Higher levels help with hard problems, but take "
			"longer and cost more. If a model does not offer the level chosen, the nearest lower one is "
			"used. Models that do not reason ignore this."
		))

		# Translators: A spin control setting how long to wait for an answer.
		timeoutLabel = _("Request &timeout in seconds:")
		self.timeoutEdit = helper.addLabeledControl(
			timeoutLabel,
			wx.SpinCtrl,
			min=10,
			max=300,
			initial=conf["requestTimeout"],
		)
		self._explain(self.timeoutEdit, timeoutLabel, _(
			"How long to wait for an answer before giving up. Raise it if long selections or high "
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
			# Translators: A check box controlling whether answers are spoken.
			_("&Read the response aloud"),
			conf["read_response"],
			_("Speaks the answer as soon as it arrives, as well as showing it in the window."),
		)
		self.cleanMarkdownCheckbox = addCheckBox(
			# Translators: A check box controlling markdown removal in the answer window.
			_("Remove &markdown formatting from the displayed and spoken response"),
			conf["cleanMarkdown"],
			_(
				"Models mark up answers with symbols such as asterisks for bold, hash marks for headings "
				"and bars for tables. This removes them so they are not read out. Code is kept."
			),
		)
		self.cleanMarkdownOnCopyCheckbox = addCheckBox(
			# Translators: A check box controlling markdown removal in copied text.
			_("Remove markdown formatting from the co&pied response as well"),
			conf["cleanMarkdownOnCopy"],
			_(
				"Applies the same clean up to text copied to the clipboard. Leave it off if you paste into "
				"places that understand markdown, such as chat apps or GitHub, so formatting survives."
			),
		)
		self.clipboardFallbackCheckbox = addCheckBox(
			# Translators: A check box allowing clipboard text when nothing is selected.
			_("Use the clipboard &when no text is selected"),
			conf["useClipboardFallback"],
			_(
				"When nothing is selected, send the text on the clipboard instead. Turn off if you would "
				"rather be told that nothing is selected."
			),
		)
		self.speakOnCopyCheckbox = addCheckBox(
			# Translators: A check box controlling speech during the copy only command.
			_("Also read the response aloud when copying with control+shift+l"),
			conf["speakOnCopy"],
			_("Control+shift+l normally copies the answer silently. Turn this on to hear it as well."),
		)
		self.beepCheckbox = addCheckBox(
			# Translators: A check box controlling progress beeps.
			_("&Beep while waiting for an answer"),
			conf["beepWhileWaiting"],
			_("Plays a short low beep every two seconds while a request is running, so you know it is still working."),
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
			# A model picked from the full list in an earlier session stays
			# selectable even before the list has been downloaded again.
			self.modelIds.append(savedModel)
		self.modelChoice.Set(self.modelIds)
		if self.modelIds:
			self.modelChoice.SetSelection(
				self.modelIds.index(savedModel) if savedModel in self.modelIds else 0
			)
		self.customModelEdit.SetValue(remembered.get("custom") or "")
		self.fetchButton.Enable(serviceId == "openrouter")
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
		event.Skip()

	def onModelChange(self, event):
		self.refreshModelDescription()
		event.Skip()

	def onFetchModels(self, event):
		if self._fetching:
			# Translators: Spoken when the model list is already being downloaded.
			ui.message(_("Still getting the model list. Please wait."))
			return
		self._fetching = True
		# Translators: Spoken when the model list download starts.
		ui.message(_("Getting the model list from OpenRouter."))
		timeout = self.timeoutEdit.GetValue()

		def fetch():
			try:
				catalog = fetchOpenRouterCatalog(min(timeout, 60))
				wx.CallAfter(self._onModelsFetched, len(catalog), None)
			except AiAssistantError as e:
				wx.CallAfter(self._onModelsFetched, 0, str(e))
			except Exception as e:
				log.error("AI Assistant: could not load the OpenRouter catalogue", exc_info=True)
				wx.CallAfter(self._onModelsFetched, 0, str(e))

		threading.Thread(target=fetch, name="AiAssistantCatalog", daemon=True).start()

	def _onModelsFetched(self, count: int, error: Optional[str]):
		if not _isAlive(self):
			return
		self._fetching = False
		if error:
			ui.message(error)
			return
		if self.getSelectedService() == "openrouter":
			self._rememberShownService()
			self.refreshModels()
		ui.message(
			# Translators: {count} is the number of models downloaded.
			_("{count} models loaded. They are now in the model list, after the recommended ones.").format(
				count=count
			)
		)

	def onExplain(self, event):
		text = "\n\n".join(
			"{0}\n{1}".format(label.replace("&", "").rstrip(":"), explanation)
			for label, explanation in self._explanations
		)
		# Translators: The title of the window explaining every setting.
		dialog = TextDialog(self, _("AI Assistant settings explained"), text)
		try:
			dialog.ShowModal()
		finally:
			dialog.Destroy()

	def isValid(self) -> bool:
		template = self.promptTemplateEdit.GetValue()
		if template.count("{") != template.count("}"):
			gui.messageBox(
				# Translators: Shown when the prompt template has unbalanced braces.
				_("The prompt template has mismatched braces. Use {text} for the selected text."),
				# Translators: The title of an error dialog.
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
		conf["systemPrompt"] = self.systemPromptEdit.GetValue().strip()
		conf["promptTemplate"] = self.promptTemplateEdit.GetValue().strip()
		conf["maxTokens"] = self.maxTokensEdit.GetValue()
		conf["temperature"] = self.temperatureSlider.GetValue() / 100.0
		# A negative index means nothing is selected, which would otherwise wrap
		# round and silently save the highest effort.
		effortIndex = self.effortChoice.GetSelection()
		conf["reasoningEffort"] = (
			EFFORT_LEVELS[effortIndex] if 0 <= effortIndex < len(EFFORT_LEVELS) else "low"
		)
		conf["requestTimeout"] = self.timeoutEdit.GetValue()
		conf["read_response"] = self.readResponseCheckbox.IsChecked()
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


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
	"""Wires the gestures, the settings panel and the request thread together.

	Request state is only ever touched on the main thread. Each request gets a
	token; an answer is delivered only if its token is still the active one, so
	a cancelled request that finishes later is silently dropped.
	"""

	scriptCategory = SCRIPT_CATEGORY

	def __init__(self):
		super(GlobalPlugin, self).__init__()
		config.conf.spec[CONFIG_SECTION] = CONFIG_SPEC
		self._activeToken: Optional[int] = None
		self._tokenCounter = 0
		self._lastResponse = ""
		self._beeper = _ProgressBeeper()
		self._panelRegistered = False
		if not globalVars.appArgs.secure:
			gui.settingsDialogs.NVDASettingsDialog.categoryClasses.append(AiAssistantSettingsPanel)
			self._panelRegistered = True

	def terminate(self):
		self._activeToken = None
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

	@scriptHandler.script(
		# Translators: The description of the command that shows the answer.
		description=_("Sends the selected text to the AI model and shows the response in a window"),
		gesture="kb:control+shift+k",
		category=SCRIPT_CATEGORY,
	)
	def script_processWithAI(self, gesture):
		self.startRequest(MODE_WINDOW)

	@scriptHandler.script(
		# Translators: The description of the command that copies the answer.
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
		# Translators: The description of the command that asks a typed question.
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
		# The dialog takes focus, so the selection is read before it opens.
		wx.CallAfter(self._askQuestion, conversation, text)

	@scriptHandler.script(
		# Translators: The description of the command that cancels a request.
		description=_("Cancels the AI request that is in progress"),
		category=SCRIPT_CATEGORY,
	)
	def script_cancelRequest(self, gesture):
		if self._activeToken is None:
			# Translators: Spoken when there is nothing to cancel.
			ui.message(_("No AI request is in progress."))
			return
		self._activeToken = None
		self._beeper.Stop()
		# Translators: Spoken when a request has been cancelled.
		ui.message(_("Request cancelled."))

	@scriptHandler.script(
		# Translators: The description of the command that recopies the last answer.
		description=_("Copies the most recent AI response to the clipboard again"),
		category=SCRIPT_CATEGORY,
	)
	def script_copyLastResponse(self, gesture):
		if not self._lastResponse:
			# Translators: Spoken when no answer has been received yet.
			ui.message(_("There is no AI response to copy yet."))
			return
		copyToClipboard(self._lastResponse)

	@scriptHandler.script(
		# Translators: The description of the command that opens the settings.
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
			"cleanMarkdown": conf["cleanMarkdown"],
			"cleanMarkdownOnCopy": conf["cleanMarkdownOnCopy"],
			"speakOnCopy": conf["speakOnCopy"],
			"beepWhileWaiting": conf["beepWhileWaiting"],
			"systemPrompt": conf["systemPrompt"],
			"promptTemplate": conf["promptTemplate"],
		}

	def _isBusy(self) -> bool:
		"""Say so and return ``True`` when a request is already running."""
		if self._activeToken is not None:
			# Translators: Spoken when a request is already running.
			ui.message(_("A request is already in progress. Please wait, or cancel it."))
			return True
		return False

	def _reportTooLong(self):
		ui.message(
			# Translators: {limit} is the maximum number of characters accepted.
			_("The selection is too long. Select at most {limit} characters.").format(
				limit=MAX_INPUT_CHARACTERS
			)
		)

	def _newConversation(self) -> Optional[Conversation]:
		"""Check the service, key and model, and start a conversation with them."""
		conf = config.conf[CONFIG_SECTION]
		serviceId = conf["apiService"] if conf["apiService"] in PROVIDERS else "openai"
		provider = getProvider(serviceId)
		apiKey = (conf[provider["keyOption"]] or "").strip()
		if not apiKey:
			ui.message(
				# Translators: {service} is the name of the chosen AI service.
				_("No API key is set for {service}. Add one in the AI Assistant settings.").format(
					service=provider["label"]
				)
			)
			return None
		modelId = (conf["customModel"] or "").strip() or conf["selectedModel"]
		if not modelId:
			modelId = getModelIds(serviceId)[0]
		return Conversation(serviceId, findModel(serviceId, modelId), apiKey, self.readSettings())

	def startRequest(self, mode: str):
		"""Validate everything on the main thread, then hand off to a worker."""
		if self._isBusy():
			return
		conf = config.conf[CONFIG_SECTION]
		text = self.getInputText(conf["useClipboardFallback"])
		if not text:
			# Translators: Spoken when there is nothing to send.
			ui.message(_("No text selected. Select some text, then try again."))
			return
		if len(text) > MAX_INPUT_CHARACTERS:
			self._reportTooLong()
			return
		conversation = self._newConversation()
		if conversation is None:
			return
		prompt = buildPrompt(conversation.settings["promptTemplate"], text)
		self._send(conversation, prompt, prompt, mode)

	def _askQuestion(self, conversation: Conversation, text: Optional[str]):
		"""Show the question dialog, then send the question."""
		if text:
			# Translators: The prompt of the dialog asking for a question about the selection.
			message = _("Type your question about the selected text:")
		else:
			# Translators: The prompt of the dialog when no text is selected.
			message = _("Nothing is selected. Type your question:")
		# Translators: The title of the question dialog.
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

	def _send(
		self,
		conversation: Conversation,
		prompt: str,
		question: str,
		mode: str,
		window: Optional[ResponseWindow] = None,
	) -> bool:
		"""Start one request in the background. Returns ``False`` if busy."""
		if self._isBusy():
			return False
		self._tokenCounter += 1
		token = self._tokenCounter
		self._activeToken = token
		messages = conversation.messages + [{"role": "user", "content": prompt}]
		ui.message(
			# Translators: {model} is the identifier of the model being asked.
			_("Sending to {model}, please wait.").format(model=conversation.modelInfo["id"])
		)
		if conversation.settings["beepWhileWaiting"]:
			self._beeper.Start(BEEP_INTERVAL)
		threading.Thread(
			target=self.worker,
			args=(token, conversation, messages, question, mode, window),
			name="AiAssistantRequest",
			daemon=True,
		).start()
		return True

	def worker(
		self,
		token: int,
		conversation: Conversation,
		messages: List[Dict[str, str]],
		question: str,
		mode: str,
		window: Optional[ResponseWindow],
	):
		"""Run one request off the main thread and post the outcome back."""
		try:
			if conversation.serviceId == "openrouter":
				conversation.modelInfo = resolveOpenRouterModel(
					conversation.modelInfo, conversation.settings["requestTimeout"]
				)
			result = requestCompletion(
				conversation.serviceId,
				conversation.modelInfo,
				conversation.apiKey,
				conversation.settings["systemPrompt"],
				messages,
				conversation.settings,
			)
			outcome = (self.presentResult, (conversation, messages, question, result, mode, window))
		except AiAssistantError as e:
			log.warning("AI Assistant: {0}".format(e))
			outcome = (self.presentError, (str(e),))
		except Exception as e:
			log.error("AI Assistant: unexpected failure", exc_info=True)
			# Translators: {error} is a technical error message.
			outcome = (self.presentError, (_("Something went wrong. {error}").format(error=e),))
		wx.CallAfter(self._deliver, token, *outcome)

	def _deliver(self, token: int, handler: Callable, args: tuple):
		"""Hand an outcome to ``handler`` unless its request was cancelled."""
		if token != self._activeToken:
			log.debug("AI Assistant: dropping the outcome of a cancelled request")
			return
		self._activeToken = None
		self._beeper.Stop()
		handler(*args)

	def presentError(self, message: str):
		"""Speak a failure on the main thread."""
		ui.message(message)

	def presentResult(
		self,
		conversation: Conversation,
		messages: List[Dict[str, str]],
		question: str,
		result: str,
		mode: str,
		window: Optional[ResponseWindow],
	):
		"""Show, speak or copy one answer. Always called on the main thread."""
		settings = conversation.settings
		raw = tidyWhitespace(result)
		self._lastResponse = raw
		conversation.messages = messages + [{"role": "assistant", "content": raw}]
		readable = tidyWhitespace(cleanMarkdown(raw)) if settings["cleanMarkdown"] else raw
		if mode == MODE_FOLLOW_UP:
			if not _isAlive(window):
				# Translators: Spoken when an answer arrives after its window was closed.
				ui.message(_("The answer arrived after its window was closed. Use the copy last response command."))
				return
			window.appendAnswer(question, readable)
			if settings["readResponse"]:
				wx.CallLater(150, speech.speakMessage, readable)
			return
		if mode == MODE_WINDOW:
			try:
				# Translators: The title of the window showing the answer.
				ResponseWindow(conversation, readable, self._followUp, _("AI response"))
			except Exception:
				log.error("AI Assistant: could not open the response window", exc_info=True)
				ui.browseableMessage(readable, _("AI response"))
			if settings["readResponse"]:
				# Let the window's own focus announcement finish first, so the
				# answer and the control name are not spoken over each other.
				wx.CallLater(150, speech.speakMessage, readable)
			return
		toCopy = (
			tidyWhitespace(cleanMarkdown(raw)) if settings["cleanMarkdownOnCopy"] else raw
		)
		copied = copyToClipboard(toCopy)
		if copied and settings["speakOnCopy"]:
			speech.speakMessage(readable)
