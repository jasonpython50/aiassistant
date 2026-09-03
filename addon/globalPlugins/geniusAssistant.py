# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""Send selected text to a large language model and read, show or copy the reply.

Two gestures drive the add-on:

* ``control+shift+k`` shows the reply in a read only window.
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
from typing import Any, Dict, List, Optional

import addonHandler
import api
import config
import globalPluginHandler
import globalVars
import gui
import scriptHandler
import speech
import textInfos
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

CONFIG_SPEC = {
	"openaiApiKey": 'string(default="")',
	"anthropicApiKey": 'string(default="")',
	"geminiApiKey": 'string(default="")',
	"cohereApiKey": 'string(default="")',
	"xaiApiKey": 'string(default="")',
	"apiService": 'string(default="openai")',
	"selectedModel": 'string(default="")',
	"customModel": 'string(default="")',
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
}

#: Reasoning effort values offered in the settings panel, in ascending order.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh")

#: Every effort value any provider understands, weakest first. Used to step a
#: request down to the strongest level the chosen model actually accepts.
EFFORT_LADDER = ("none", "low", "medium", "high", "xhigh", "max")

#: What the GPT-5.6 family accepts.
_OPENAI_FULL_EFFORT = ("none", "low", "medium", "high", "xhigh", "max")
#: What the GPT-5.5 and GPT-5.4 families accept.
_OPENAI_BASIC_EFFORT = ("low", "medium", "high")
#: What current Claude models accept.
_ANTHROPIC_EFFORT = ("low", "medium", "high", "xhigh", "max")
#: What current Grok models accept.
_XAI_EFFORT = ("low", "medium", "high", "xhigh")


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
) -> Dict[str, Any]:
	"""Describe one model together with the request quirks it needs.

	:param tokenParam: Name of the output length field in the request body.
	:param temperature: ``False`` for models that reject a sampling temperature.
	:param effort: ``"openai"``, ``"anthropic"`` or ``None`` when the model has
		no reasoning effort control.
	:param effortValues: The effort levels this model accepts. Anything the user
		asks for outside this set is stepped down rather than sent and rejected.
	:param minTokens: Floor applied to the configured output budget, so hidden
		reasoning tokens cannot swallow the whole allowance.
	"""
	return {
		"id": identifier,
		"description": description,
		"tokenParam": tokenParam,
		"temperature": temperature,
		"effort": effort,
		"effortValues": tuple(effortValues),
		"minTokens": minTokens,
	}


def resolveEffort(modelInfo: Dict[str, Any], requested: str) -> Optional[str]:
	"""Return the effort to send, stepped down to what this model accepts.

	Providers moved at different speeds: the GPT-5.6 family understands six
	levels, older OpenAI models understand three. Sending a level a model does
	not know is a hard request error, so pick the strongest one it does know
	without exceeding what the user asked for.
	"""
	allowed = modelInfo.get("effortValues") or ()
	if not allowed:
		return None
	if requested in allowed:
		return requested
	wanted = EFFORT_LADDER.index(requested) if requested in EFFORT_LADDER else EFFORT_LADDER.index("high")
	atOrBelow = [value for value in allowed if EFFORT_LADDER.index(value) <= wanted]
	if atOrBelow:
		return max(atOrBelow, key=EFFORT_LADDER.index)
	return min(allowed, key=EFFORT_LADDER.index)


# Reasoning models on OpenAI, Anthropic and xAI spend part of the output budget
# on hidden reasoning tokens, so they get a floor well above the visible reply.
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
		"models": [
			_model("gemini-3.8-flash", _("The newest Gemini. Fast, and strong on most tasks.")),
			_model("gemini-3.7-flash", _("The previous Gemini Flash release.")),
			_model("gemini-3.6-flash", _("An older Gemini Flash release.")),
			_model("gemini-3.5-flash-lite", _("The cheapest and fastest Gemini.")),
			_model(
				"gemini-3.1-pro-preview",
				_("Gemini Pro preview. The most capable Gemini, for complex reasoning."),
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
}

#: Fixed ordering for the service list, so the panel never reshuffles itself.
PROVIDER_ORDER: List[str] = ["openai", "anthropic", "xai", "gemini", "cohere"]


def getProvider(serviceId: str) -> Dict[str, Any]:
	"""Return the provider record for ``serviceId``, falling back to OpenAI."""
	return PROVIDERS.get(serviceId) or PROVIDERS["openai"]


def getModelIds(serviceId: str) -> List[str]:
	"""Return the identifiers of every model offered by ``serviceId``."""
	return [entry["id"] for entry in getProvider(serviceId)["models"]]


def findModel(serviceId: str, modelId: str) -> Dict[str, Any]:
	"""Look ``modelId`` up in ``serviceId``.

	An unknown identifier is treated as a hand typed custom model: it keeps the
	provider's most conservative request shape so that a brand new model the
	add-on has never heard of still works.
	"""
	for entry in getProvider(serviceId)["models"]:
		if entry["id"] == modelId:
			return entry
	return _model(modelId, _("A custom model. The add-on has no description for it."))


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
	# Table pipes read as noise, but the cell text matters.
	text = re.sub(r"^\s*\|?[\s:|-]{5,}\|?\s*$", "", text, flags=re.MULTILINE)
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


def resolveOutputTokens(modelInfo: Dict[str, Any], configured: int) -> int:
	"""Raise the configured budget to the model's floor when it has one."""
	return max(int(configured), int(modelInfo.get("minTokens") or 0))


def _extractErrorMessage(payload: str) -> str:
	"""Pull a human readable message out of an error body from any provider."""
	try:
		parsed = json.loads(payload)
	except (ValueError, TypeError):
		return payload.strip()
	if isinstance(parsed, list) and parsed:
		parsed = parsed[0]
	if not isinstance(parsed, dict):
		return payload.strip()
	error = parsed.get("error")
	if isinstance(error, dict):
		message = error.get("message") or error.get("status")
		if message:
			return str(message)
	elif isinstance(error, str) and error:
		return error
	for key in ("message", "detail", "reason"):
		value = parsed.get(key)
		if isinstance(value, str) and value:
			return value
	return payload.strip()


def postJson(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
	"""POST ``payload`` as JSON and return the decoded reply.

	Every network and protocol failure is converted into an
	:class:`AiAssistantError` carrying a sentence worth speaking aloud.
	"""
	body = json.dumps(payload).encode("utf-8")
	requestHeaders = dict(headers)
	requestHeaders.setdefault("Content-Type", "application/json")
	requestHeaders.setdefault("Accept", "application/json")
	request = urllib.request.Request(url, data=body, headers=requestHeaders, method="POST")
	try:
		with urllib.request.urlopen(request, timeout=timeout) as response:
			raw = response.read()
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		message = _extractErrorMessage(detail) if detail else ""
		if e.code == 401:
			raise AiAssistantError(
				_("The API key was rejected. Check it in the AI Assistant settings.")
			)
		if e.code == 403:
			raise AiAssistantError(
				_("Access denied. This key may not be allowed to use the selected model.")
			)
		if e.code == 404:
			raise AiAssistantError(
				# Translators: Reported when the service does not know the chosen model.
				_("The model was not found. Choose another model, or check the custom model name.")
			)
		if e.code == 429:
			raise AiAssistantError(
				_("Rate limit or quota reached. Wait a moment, or check your account credit.")
			)
		if e.code >= 500:
			raise AiAssistantError(
				_("The AI service reported a server error. Please try again shortly.")
			)
		raise AiAssistantError(
			# Translators: {code} is an HTTP status code, {message} the service's explanation.
			_("The AI service returned an error {code}. {message}").format(
				code=e.code, message=message or _("No further detail was given.")
			)
		)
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


def _joinTextParts(parts: List[str]) -> str:
	"""Join the non empty fragments of a multi block reply."""
	return "\n".join(part for part in parts if part and part.strip()).strip()


def callOpenAiCompatible(
	url: str,
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	prompt: str,
	settings: Dict[str, Any],
) -> str:
	"""Call any service that speaks the OpenAI chat completions protocol."""
	messages: List[Dict[str, str]] = []
	if systemPrompt:
		messages.append({"role": "system", "content": systemPrompt})
	messages.append({"role": "user", "content": prompt})
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"messages": messages,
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


def callAnthropic(
	apiKey: str,
	modelInfo: Dict[str, Any],
	systemPrompt: str,
	prompt: str,
	settings: Dict[str, Any],
) -> str:
	"""Call the Anthropic messages API."""
	payload: Dict[str, Any] = {
		"model": modelInfo["id"],
		"max_tokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
		"messages": [{"role": "user", "content": prompt}],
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
	prompt: str,
	settings: Dict[str, Any],
) -> str:
	"""Call the Google Gemini generateContent endpoint."""
	payload: Dict[str, Any] = {
		"contents": [{"role": "user", "parts": [{"text": prompt}]}],
		"generationConfig": {
			"temperature": settings["temperature"],
			"maxOutputTokens": resolveOutputTokens(modelInfo, settings["maxTokens"]),
		},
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
	text = _joinTextParts([
		part.get("text", "") for part in parts if isinstance(part, dict)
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
	prompt: str,
	settings: Dict[str, Any],
) -> str:
	"""Call the Cohere version 2 chat API."""
	messages: List[Dict[str, str]] = []
	if systemPrompt:
		messages.append({"role": "system", "content": systemPrompt})
	messages.append({"role": "user", "content": prompt})
	payload = {
		"model": modelInfo["id"],
		"messages": messages,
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
	prompt: str,
	settings: Dict[str, Any],
) -> str:
	"""Dispatch one completion request to the configured provider."""
	if serviceId == "openai":
		return callOpenAiCompatible(
			"https://api.openai.com/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			prompt,
			settings,
		)
	if serviceId == "xai":
		return callOpenAiCompatible(
			"https://api.x.ai/v1/chat/completions",
			apiKey,
			modelInfo,
			systemPrompt,
			prompt,
			settings,
		)
	if serviceId == "anthropic":
		return callAnthropic(apiKey, modelInfo, systemPrompt, prompt, settings)
	if serviceId == "gemini":
		return callGemini(apiKey, modelInfo, systemPrompt, prompt, settings)
	if serviceId == "cohere":
		return callCohere(apiKey, modelInfo, systemPrompt, prompt, settings)
	raise AiAssistantError(_("No AI service is configured."))


class ResponseWindow(wx.Frame):
	"""A read only window showing one answer.

	The text control is reachable by tab and navigable by caret, so NVDA can
	read the answer line by line, word by word or character by character.
	Escape closes the window, and control+c copies the whole answer.
	"""

	#: Identifier for the "copy everything" accelerator.
	ID_COPY_ALL = wx.NewIdRef()

	def __init__(self, text: str, title: str):
		super(ResponseWindow, self).__init__(
			gui.mainFrame,
			title=title,
			size=(760, 560),
			style=wx.DEFAULT_FRAME_STYLE,
		)
		self.text = text
		panel = wx.Panel(self)
		sizer = wx.BoxSizer(wx.VERTICAL)
		self.outputCtrl = wx.TextCtrl(
			panel,
			value=text,
			style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2,
		)
		# Translators: The accessible name of the read only answer field.
		self.outputCtrl.SetName(_("AI response"))
		self.outputCtrl.Bind(wx.EVT_KEY_DOWN, self.onKeyDown)
		sizer.Add(self.outputCtrl, proportion=1, flag=wx.EXPAND | wx.ALL, border=8)
		buttons = wx.BoxSizer(wx.HORIZONTAL)
		# Translators: A button that puts the answer on the clipboard.
		self.copyButton = wx.Button(panel, label=_("&Copy to clipboard"))
		self.copyButton.Bind(wx.EVT_BUTTON, self.onCopy)
		# Translators: A button that closes the answer window.
		self.closeButton = wx.Button(panel, wx.ID_CLOSE, label=_("Cl&ose"))
		self.closeButton.Bind(wx.EVT_BUTTON, lambda evt: self.Close())
		buttons.Add(self.copyButton, flag=wx.RIGHT, border=8)
		buttons.Add(self.closeButton)
		sizer.Add(buttons, flag=wx.ALL | wx.ALIGN_RIGHT, border=8)
		panel.SetSizer(sizer)
		self.SetAcceleratorTable(
			wx.AcceleratorTable([
				wx.AcceleratorEntry(wx.ACCEL_CTRL, ord("C"), self.ID_COPY_ALL),
			])
		)
		self.Bind(wx.EVT_MENU, self.onCopy, id=self.ID_COPY_ALL)
		self.Bind(wx.EVT_CLOSE, self.onClose)
		self.outputCtrl.SetInsertionPoint(0)
		self.Centre()
		self.Show()
		self.Raise()
		self.outputCtrl.SetFocus()

	def onKeyDown(self, event: wx.KeyEvent):
		if event.GetKeyCode() == wx.WXK_ESCAPE:
			self.Close()
			return
		event.Skip()

	def onCopy(self, event):
		selectionStart, selectionEnd = self.outputCtrl.GetSelection()
		toCopy = (
			self.outputCtrl.GetStringSelection()
			if selectionEnd > selectionStart
			else self.text
		)
		copyToClipboard(toCopy)

	def onClose(self, event):
		self.Destroy()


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


class AiAssistantSettingsPanel(settingsDialogs.SettingsPanel):
	"""The AI Assistant category of NVDA's settings dialog."""

	# Translators: The title of the add-on's settings category.
	title = _("AI Assistant")

	def makeSettings(self, settingsSizer):
		helper = guiHelper.BoxSizerHelper(self, sizer=settingsSizer)
		conf = config.conf[CONFIG_SECTION]
		self.modelIds: List[str] = []

		# Translators: A combo box listing the available AI services.
		self.serviceChoice = helper.addLabeledControl(
			_("AI &service:"),
			wx.Choice,
			choices=[PROVIDERS[key]["label"] for key in PROVIDER_ORDER],
		)
		currentService = conf["apiService"] if conf["apiService"] in PROVIDER_ORDER else "openai"
		self.serviceChoice.SetSelection(PROVIDER_ORDER.index(currentService))
		self.serviceChoice.Bind(wx.EVT_CHOICE, self.onServiceChange)

		# Translators: A combo box listing the models offered by the chosen service.
		self.modelChoice = helper.addLabeledControl(_("&Model:"), wx.Choice, choices=[])
		self.modelChoice.Bind(wx.EVT_CHOICE, self.onModelChange)

		# Translators: A read only field describing the highlighted model.
		self.modelDescription = helper.addLabeledControl(
			_("Model &description:"),
			wx.TextCtrl,
			style=wx.TE_READONLY | wx.TE_MULTILINE,
			size=(-1, 48),
		)

		# Translators: A field for a model name the add-on does not list yet.
		self.customModelEdit = helper.addLabeledControl(
			_("C&ustom model name (leave empty to use the model above):"),
			wx.TextCtrl,
		)
		self.customModelEdit.SetValue(conf["customModel"])

		self._makeApiKeyControls(helper, conf)
		self._makePromptControls(helper, conf)
		self._makeGenerationControls(helper, conf)
		self._makeBehaviourControls(helper, conf)

		self.refreshModels(preserveSelection=True)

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

	def _makePromptControls(self, helper, conf):
		"""Build the two free text fields that steer how the model answers."""
		# Translators: The label of the group holding the custom prompt fields.
		promptSizer = wx.StaticBoxSizer(wx.VERTICAL, self, label=_("Custom prompts"))
		promptBox = promptSizer.GetStaticBox()
		promptHelper = guiHelper.BoxSizerHelper(promptBox, sizer=promptSizer)
		helper.addItem(promptSizer, flag=wx.EXPAND)

		# Translators: A multi line field holding standing instructions for the model.
		self.systemPromptEdit = promptHelper.addLabeledControl(
			_("Custom &instructions, sent with every request:"),
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 90),
		)
		self.systemPromptEdit.SetValue(conf["systemPrompt"])

		# Translators: A multi line field holding a template wrapped around the selection.
		self.promptTemplateEdit = promptHelper.addLabeledControl(
			_("&Prompt template. Use {text} where the selected text should go:"),
			wx.TextCtrl,
			style=wx.TE_MULTILINE,
			size=(-1, 90),
		)
		self.promptTemplateEdit.SetValue(conf["promptTemplate"])

	def _makeGenerationControls(self, helper, conf):
		"""Build the numeric controls that shape the answer."""
		# Translators: A spin control setting how long an answer may be.
		self.maxTokensEdit = helper.addLabeledControl(
			_("Maximum response &length in tokens:"),
			wx.SpinCtrl,
			min=64,
			max=32000,
			initial=conf["maxTokens"],
		)

		# Translators: A slider setting how creative the model should be.
		self.temperatureSlider = helper.addLabeledControl(
			_("&Creativity, from 0 to 100:"),
			wx.Slider,
			value=int(round(conf["temperature"] * 100)),
			minValue=0,
			maxValue=100,
			style=wx.SL_HORIZONTAL | wx.SL_LABELS,
		)

		# Translators: A combo box choosing how hard reasoning models think.
		self.effortChoice = helper.addLabeledControl(
			_("&Reasoning effort, where the model supports it:"),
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

		# Translators: A spin control setting how long to wait for an answer.
		self.timeoutEdit = helper.addLabeledControl(
			_("Request &timeout in seconds:"),
			wx.SpinCtrl,
			min=10,
			max=300,
			initial=conf["requestTimeout"],
		)

	def _makeBehaviourControls(self, helper, conf):
		"""Build the check boxes controlling what happens to an answer."""
		# Translators: A check box controlling whether answers are spoken.
		self.readResponseCheckbox = helper.addItem(wx.CheckBox(self, label=_("&Read the response aloud")))
		self.readResponseCheckbox.SetValue(conf["read_response"])

		# Translators: A check box controlling markdown removal in the answer window.
		self.cleanMarkdownCheckbox = helper.addItem(
			wx.CheckBox(self, label=_("Remove &markdown formatting from the displayed and spoken response"))
		)
		self.cleanMarkdownCheckbox.SetValue(conf["cleanMarkdown"])

		# Translators: A check box controlling markdown removal in copied text.
		self.cleanMarkdownOnCopyCheckbox = helper.addItem(
			wx.CheckBox(self, label=_("Remove markdown formatting from the co&pied response as well"))
		)
		self.cleanMarkdownOnCopyCheckbox.SetValue(conf["cleanMarkdownOnCopy"])

		# Translators: A check box allowing clipboard text when nothing is selected.
		self.clipboardFallbackCheckbox = helper.addItem(
			wx.CheckBox(self, label=_("Use the clipboard &when no text is selected"))
		)
		self.clipboardFallbackCheckbox.SetValue(conf["useClipboardFallback"])

		# Translators: A check box controlling speech during the copy only command.
		self.speakOnCopyCheckbox = helper.addItem(
			wx.CheckBox(self, label=_("Also read the response aloud when copying with control+shift+l"))
		)
		self.speakOnCopyCheckbox.SetValue(conf["speakOnCopy"])

	def getSelectedService(self) -> str:
		index = self.serviceChoice.GetSelection()
		if 0 <= index < len(PROVIDER_ORDER):
			return PROVIDER_ORDER[index]
		return "openai"

	def refreshModels(self, preserveSelection: bool = False):
		"""Repopulate the model list for the service currently chosen."""
		serviceId = self.getSelectedService()
		self.modelIds = getModelIds(serviceId)
		self.modelChoice.Set(self.modelIds)
		selection = 0
		if preserveSelection:
			savedModel = config.conf[CONFIG_SECTION]["selectedModel"]
			if savedModel in self.modelIds:
				selection = self.modelIds.index(savedModel)
		if self.modelIds:
			self.modelChoice.SetSelection(selection)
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
		self.refreshModels()
		event.Skip()

	def onModelChange(self, event):
		self.refreshModelDescription()
		event.Skip()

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
		conf["apiService"] = self.getSelectedService()
		index = self.modelChoice.GetSelection()
		if 0 <= index < len(self.modelIds):
			conf["selectedModel"] = self.modelIds[index]
		conf["customModel"] = self.customModelEdit.GetValue().strip()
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


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
	"""Wires the gestures, the settings panel and the request thread together."""

	scriptCategory = SCRIPT_CATEGORY

	def __init__(self):
		super(GlobalPlugin, self).__init__()
		config.conf.spec[CONFIG_SECTION] = CONFIG_SPEC
		self._lock = threading.Lock()
		self._processing = False
		self._lastResponse = ""
		self._panelRegistered = False
		if not globalVars.appArgs.secure:
			gui.settingsDialogs.NVDASettingsDialog.categoryClasses.append(AiAssistantSettingsPanel)
			self._panelRegistered = True

	def terminate(self):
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
		self.startRequest(showWindow=True)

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
		self.startRequest(showWindow=False)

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
			"systemPrompt": conf["systemPrompt"],
			"promptTemplate": conf["promptTemplate"],
		}

	def startRequest(self, showWindow: bool):
		"""Validate everything on the main thread, then hand off to a worker."""
		with self._lock:
			if self._processing:
				# Translators: Spoken when a request is already running.
				ui.message(_("A request is already in progress. Please wait."))
				return
			self._processing = True
		try:
			self._prepareAndDispatch(showWindow)
		except Exception:
			self.finishProcessing()
			raise

	def _prepareAndDispatch(self, showWindow: bool):
		conf = config.conf[CONFIG_SECTION]
		settings = self.readSettings()
		text = self.getInputText(conf["useClipboardFallback"])
		if not text:
			# Translators: Spoken when there is nothing to send.
			ui.message(_("No text selected. Select some text, then try again."))
			self.finishProcessing()
			return
		if len(text) > MAX_INPUT_CHARACTERS:
			ui.message(
				# Translators: {limit} is the maximum number of characters accepted.
				_("The selection is too long. Select at most {limit} characters.").format(
					limit=MAX_INPUT_CHARACTERS
				)
			)
			self.finishProcessing()
			return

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
			self.finishProcessing()
			return

		modelId = (conf["customModel"] or "").strip() or conf["selectedModel"]
		if not modelId:
			modelId = getModelIds(serviceId)[0]
		modelInfo = findModel(serviceId, modelId)

		ui.message(
			# Translators: {model} is the identifier of the model being asked.
			_("Sending to {model}, please wait.").format(model=modelId)
		)
		threading.Thread(
			target=self.worker,
			args=(serviceId, modelInfo, apiKey, text, settings, showWindow),
			name="AiAssistantRequest",
			daemon=True,
		).start()

	def finishProcessing(self):
		with self._lock:
			self._processing = False

	def worker(
		self,
		serviceId: str,
		modelInfo: Dict[str, Any],
		apiKey: str,
		text: str,
		settings: Dict[str, Any],
		showWindow: bool,
	):
		"""Run one request off the main thread and post the outcome back."""
		try:
			prompt = buildPrompt(settings["promptTemplate"], text)
			result = requestCompletion(
				serviceId,
				modelInfo,
				apiKey,
				settings["systemPrompt"],
				prompt,
				settings,
			)
			wx.CallAfter(self.presentResult, result, settings, showWindow)
		except AiAssistantError as e:
			log.warning("AI Assistant: {0}".format(e))
			wx.CallAfter(self.presentError, str(e))
		except Exception as e:
			log.error("AI Assistant: unexpected failure", exc_info=True)
			wx.CallAfter(
				self.presentError,
				# Translators: {error} is a technical error message.
				_("Something went wrong. {error}").format(error=e),
			)
		finally:
			self.finishProcessing()

	def presentError(self, message: str):
		"""Speak a failure on the main thread."""
		ui.message(message)

	def presentResult(self, result: str, settings: Dict[str, Any], showWindow: bool):
		"""Show, speak or copy one answer. Always called on the main thread."""
		raw = tidyWhitespace(result)
		self._lastResponse = raw
		readable = tidyWhitespace(cleanMarkdown(raw)) if settings["cleanMarkdown"] else raw
		if showWindow:
			try:
				# Translators: The title of the window showing the answer.
				ResponseWindow(readable, _("AI response"))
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
