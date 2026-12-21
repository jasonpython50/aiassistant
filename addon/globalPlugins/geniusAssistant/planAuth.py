# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""ToS-compliant sign-in and inference backends for subscription plans.

Two plan-based providers are supported without extracting or spoofing consumer
session cookies or OAuth client secrets:

1. **Google Antigravity plan** — talks the official Agent Client Protocol
   (``agy acp``) over JSON-RPC stdio to the user's unmodified Antigravity CLI,
   and authenticates exclusively through ``agy login`` / ``agy logout``.
   Google's Antigravity Additional Terms explicitly allow driving the
   unmodified Antigravity runtime via ACP and headless CLI while prohibiting
   extracting Antigravity OAuth tokens directly.

2. **ChatGPT plan (Plus / Pro / Team / Enterprise)** — supports OpenAI's
   official **"Sign in with ChatGPT"** OAuth 2.0 + PKCE dynamic client flow
   (``auth.openai.com`` -> ``https://api.openai.com/v1/responses`` with
   ``stream: true`` and ``store: false``), as well as the official OpenAI
   Codex CLI (``codex login`` / ``codex exec``) as an automatic or explicit
   backend when installed.
"""

import base64
import hashlib
import html
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from typing import Any, Callable, Dict, List, Optional, Tuple

from logHandler import log


#: Official OpenAI OAuth 2.0 / OIDC endpoints (from auth.openai.com/.well-known/openid-configuration).
OPENAI_AUTH_URL = "https://auth.openai.com/api/accounts/authorize"
OPENAI_TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
OPENAI_REVOKE_URL = "https://auth.openai.com/api/accounts/oauth/revoke"
OPENAI_API_RESOURCE = "https://api.openai.com/v1"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"

#: Public dynamic registration client_id documented for open-source/local apps.
OPENAI_DYNAMIC_CLIENT_ID = "dynamic_agent_client"
OPENAI_AGENT_NAME_HINT = "Genius AI Assistant for NVDA"
OPENAI_PLAN_SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"

#: Seconds before access token expiry when we proactively refresh.
TOKEN_REFRESH_SKEW_SECONDS = 60

#: User-Agent sent on OAuth / Responses requests.
PLAN_USER_AGENT = "GeniusAssistant-NVDA"

#: Windows flag to hide console windows spawned for CLI subprocesses.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


class PlanAuthError(Exception):
	"""Plain-language failure raised by plan sign-in or inference backends."""


def _subprocessFlags() -> int:
	return _CREATE_NO_WINDOW if os.name == "nt" else 0


def _decodeJwtPayload(token: str) -> Dict[str, Any]:
	"""Decode the payload claims of a JWT without external crypto libraries."""
	parts = (token or "").split(".")
	if len(parts) < 2:
		return {}
	payload = parts[1]
	padding = "=" * (-len(payload) % 4)
	try:
		raw = base64.urlsafe_b64decode((payload + padding).encode("ascii"))
		parsed = json.loads(raw.decode("utf-8", "replace"))
		return parsed if isinstance(parsed, dict) else {}
	except Exception:
		return {}


def _base64UrlNoPad(raw: bytes) -> str:
	return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def generatePkcePair() -> Tuple[str, str]:
	"""Return a ``(code_verifier, code_challenge)`` pair for PKCE S256."""
	verifier = _base64UrlNoPad(secrets.token_bytes(32))
	digest = hashlib.sha256(verifier.encode("ascii")).digest()
	challenge = _base64UrlNoPad(digest)
	return (verifier, challenge)


def ensureHostId(existing: str) -> str:
	"""Return ``existing`` if valid, else a fresh RFC-style ``urn:uuid:...`` host ID."""
	value = (existing or "").strip()
	if value:
		return value
	return "urn:uuid:{0}".format(uuid.uuid4())


def _extractJsonError(raw: str) -> str:
	try:
		parsed = json.loads(raw)
	except Exception:
		return raw.strip()
	if not isinstance(parsed, dict):
		return raw.strip()
	err = parsed.get("error")
	if isinstance(err, dict):
		msg = str(err.get("message") or err.get("code") or "").strip()
		if msg:
			return msg
	desc = parsed.get("error_description")
	if isinstance(desc, str) and desc.strip():
		return desc.strip()
	if isinstance(err, str) and err.strip():
		return err.strip()
	msg = parsed.get("message")
	if isinstance(msg, str) and msg.strip():
		return msg.strip()
	return raw.strip()


def _formatConversationPrompt(systemPrompt: str, messages: List[Dict[str, Any]]) -> str:
	"""Flatten a conversation into a clear prompt for agent CLIs (ACP / Codex)."""
	sections: List[str] = [
		"You are answering inside Genius AI Assistant, an NVDA screen reader add-on. "
		"Answer the user directly in plain, helpful text. Do not run terminal commands, "
		"do not read or modify local workspace files, and do not mention tools."
	]
	if systemPrompt:
		sections.append("Custom instructions:\n{0}".format(systemPrompt.strip()))
	if len(messages) == 1:
		sections.append(str(messages[0].get("content") or "").strip())
	else:
		transcript: List[str] = ["Conversation so far:"]
		for msg in messages[:-1]:
			roleLabel = "Assistant" if msg.get("role") == "assistant" else "User"
			transcript.append("{0}: {1}".format(roleLabel, str(msg.get("content") or "").strip()))
		sections.append("\n\n".join(transcript))
		sections.append("Latest user message:\n{0}".format(str(messages[-1].get("content") or "").strip()))
	return "\n\n".join(part for part in sections if part).strip()


def _collectConversationAudio(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
	"""Collect audio attachments across the conversation, preserving order."""
	clips: List[Dict[str, str]] = []
	for msg in messages:
		for clip in msg.get("audio") or ():
			if isinstance(clip, dict) and clip.get("data"):
				clips.append({
					"mimeType": str(clip.get("mimeType") or "audio/mpeg"),
					"format": str(clip.get("format") or "mp3"),
					"data": str(clip["data"]),
				})
	return clips


def _collectConversationImages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
	"""Collect image attachments across the conversation, preserving order."""
	images: List[Dict[str, str]] = []
	for msg in messages:
		for img in msg.get("images") or ():
			if isinstance(img, dict) and img.get("data"):
				images.append({
					"mimeType": str(img.get("mimeType") or "image/png"),
					"data": str(img["data"]),
				})
	return images


# ---------------------------------------------------------------------------
# Google Antigravity Plan (official `agy` CLI + Agent Client Protocol)
# ---------------------------------------------------------------------------


def findAgyExecutable(configuredPath: str = "") -> Optional[str]:
	"""Locate the official Google Antigravity CLI executable (``agy``)."""
	candidates: List[str] = []
	if configuredPath and configuredPath.strip():
		candidates.append(os.path.expandvars(os.path.expanduser(configuredPath.strip())))
	onPath = shutil.which("agy")
	if onPath:
		candidates.append(onPath)
	if os.name == "nt":
		localAppData = os.environ.get("LOCALAPPDATA", "")
		userProfile = os.environ.get("USERPROFILE", "")
		programFiles = os.environ.get("ProgramFiles", "")
		if localAppData:
			candidates.append(os.path.join(localAppData, "agy", "bin", "agy.exe"))
			candidates.append(os.path.join(localAppData, "Programs", "Antigravity", "agy.exe"))
		if userProfile:
			candidates.append(os.path.join(userProfile, ".local", "bin", "agy.exe"))
			candidates.append(os.path.join(userProfile, ".agy", "bin", "agy.exe"))
		if programFiles:
			candidates.append(os.path.join(programFiles, "Antigravity", "agy.exe"))
	for path in candidates:
		if path and os.path.isfile(path):
			return path
	return None


def getAntigravityStatus(configuredPath: str = "") -> Tuple[bool, str]:
	"""Return ``(isSignedIn, statusMessage)`` for the Antigravity CLI."""
	exe = findAgyExecutable(configuredPath)
	if not exe:
		return (
			False,
			"Antigravity CLI (agy) was not found. Install it from antigravity.google to use your Antigravity plan.",
		)
	try:
		proc = subprocess.run(
			[exe, "login", "--status"],
			capture_output=True,
			text=True,
			timeout=10,
			creationflags=_subprocessFlags(),
		)
	except Exception as e:
		return (False, "Could not check Antigravity sign-in status: {0}".format(e))
	if proc.returncode == 0:
		detail = (proc.stdout or proc.stderr or "").strip()
		if detail:
			firstLine = detail.splitlines()[0].strip()
			return (True, "Signed in to Google Antigravity ({0}).".format(firstLine))
		return (True, "Signed in to Google Antigravity.")
	return (False, "Not signed in to Google Antigravity. Use the Sign in button to connect your plan.")


def signInAntigravity(configuredPath: str = "", timeout: int = 300) -> str:
	"""Launch the official ``agy login`` browser flow and wait for completion."""
	exe = findAgyExecutable(configuredPath)
	if not exe:
		raise PlanAuthError(
			"Google Antigravity CLI (agy) is not installed on this computer. "
			"Install it from antigravity.google/docs/getting-started, then try signing in again."
		)
	try:
		proc = subprocess.run(
			[exe, "login"],
			capture_output=True,
			text=True,
			timeout=timeout,
			creationflags=_subprocessFlags(),
		)
	except subprocess.TimeoutExpired:
		raise PlanAuthError("Google Antigravity sign-in timed out before completing in the browser.")
	except Exception as e:
		raise PlanAuthError("Could not launch Google Antigravity sign-in: {0}".format(e))
	if proc.returncode != 0:
		detail = (proc.stderr or proc.stdout or "").strip()
		raise PlanAuthError(
			"Google Antigravity sign-in did not complete. {0}".format(detail) if detail else
			"Google Antigravity sign-in did not complete."
		)
	signedIn, msg = getAntigravityStatus(configuredPath)
	if not signedIn:
		raise PlanAuthError(msg)
	return msg


def signOutAntigravity(configuredPath: str = "") -> None:
	"""Sign out via the official ``agy logout`` command."""
	exe = findAgyExecutable(configuredPath)
	if not exe:
		raise PlanAuthError("Google Antigravity CLI (agy) is not installed.")
	try:
		proc = subprocess.run(
			[exe, "logout"],
			capture_output=True,
			text=True,
			timeout=15,
			creationflags=_subprocessFlags(),
		)
	except Exception as e:
		raise PlanAuthError("Could not sign out of Google Antigravity: {0}".format(e))
	if proc.returncode != 0:
		detail = (proc.stderr or proc.stdout or "").strip()
		if detail:
			raise PlanAuthError("Google Antigravity sign-out failed: {0}".format(detail))


def parseAgyModelsOutput(output: str) -> List[Tuple[str, str]]:
	"""Parse ``agy models`` stdout into ``(slug, displayLabel)`` pairs."""
	results: List[Tuple[str, str]] = []
	seen = set()
	for rawLine in (output or "").splitlines():
		line = rawLine.strip()
		if not line or line.lower().startswith(("fetching", "error:", "available", "note:")):
			continue
		parts = re.split(r"\s{2,}|\t+", line, maxsplit=1)
		slug = parts[0].strip()
		if not slug or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", slug):
			continue
		label = parts[1].strip() if len(parts) > 1 else slug
		if slug not in seen:
			seen.add(slug)
			results.append((slug, label))
	return results


def fetchAntigravityModels(configuredPath: str = "", timeout: int = 30) -> List[Tuple[str, str]]:
	"""Query the official ``agy models`` list for the signed-in Antigravity account."""
	exe = findAgyExecutable(configuredPath)
	if not exe:
		raise PlanAuthError("Google Antigravity CLI (agy) was not found.")
	try:
		proc = subprocess.run(
			[exe, "models"],
			capture_output=True,
			text=True,
			timeout=timeout,
			creationflags=_subprocessFlags(),
		)
	except subprocess.TimeoutExpired:
		raise PlanAuthError("Timed out while getting the Antigravity model list.")
	except Exception as e:
		raise PlanAuthError("Could not query Antigravity models: {0}".format(e))
	combined = "\n".join(filter(None, [proc.stdout, proc.stderr]))
	if proc.returncode != 0:
		if "sign in" in combined.lower() or "auth" in combined.lower():
			raise PlanAuthError(
				"Please sign in to Google Antigravity in settings before loading its model list."
			)
		raise PlanAuthError("Could not load Antigravity models. {0}".format(combined.strip()))
	models = parseAgyModelsOutput(proc.stdout)
	if not models:
		raise PlanAuthError("Antigravity returned no models for this account.")
	return models


def _matchAcpConfigValue(
	configOptions: List[Dict[str, Any]],
	configId: str,
	desired: str,
) -> Optional[str]:
	"""Find the best matching option value for an ACP session config option."""
	desiredLower = (desired or "").strip().lower()
	if not desiredLower:
		return None
	for opt in configOptions or ():
		if not isinstance(opt, dict) or opt.get("id") != configId:
			continue
		rawOptions = opt.get("options") or []
		flatOptions: List[Dict[str, Any]] = []
		for item in rawOptions:
			if isinstance(item, dict) and isinstance(item.get("options"), list):
				flatOptions.extend(sub for sub in item["options"] if isinstance(sub, dict))
			elif isinstance(item, dict):
				flatOptions.append(item)
		# 1. Exact value or name match.
		for item in flatOptions:
			val = str(item.get("value") or "")
			name = str(item.get("name") or "")
			if val.lower() == desiredLower or name.lower() == desiredLower:
				return val
		# 2. Prefix / base model match (e.g. "gemini-4-neon" -> "gemini-4-neon-medium" or "gemini-4-neon-low").
		for item in flatOptions:
			val = str(item.get("value") or "")
			if val.lower().startswith(desiredLower + "-") or val.lower().startswith(desiredLower + " "):
				return val
		# 3. Substring match on value or human name.
		for item in flatOptions:
			val = str(item.get("value") or "")
			name = str(item.get("name") or "")
			if desiredLower in val.lower() or desiredLower in name.lower():
				return val
	return None


def _pickAcpRejectOption(params: Dict[str, Any]) -> Dict[str, Any]:
	"""Choose a safe deny/cancel outcome for any ACP tool permission request."""
	options = params.get("options") or []
	for opt in options:
		if isinstance(opt, dict) and opt.get("kind") in ("reject_once", "reject_always"):
			optId = opt.get("optionId")
			if optId:
				return {"outcome": {"outcome": "selected", "optionId": optId}}
	return {"outcome": {"outcome": "cancelled"}}


def _extractAcpUpdateText(params: Dict[str, Any]) -> str:
	"""Pull assistant text out of an ACP ``session/update`` notification."""
	update = params.get("update") if isinstance(params, dict) else None
	if not isinstance(update, dict):
		return ""
	if update.get("sessionUpdate") != "agent_message_chunk":
		return ""
	content = update.get("content")
	if isinstance(content, dict):
		if content.get("type") == "text":
			return str(content.get("text") or "")
	elif isinstance(content, list):
		parts = [
			str(block.get("text") or "")
			for block in content
			if isinstance(block, dict) and block.get("type") == "text"
		]
		return "".join(parts)
	return ""


def callAntigravityAcp(
	modelId: str,
	effort: Optional[str],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	timeout: int,
	configuredPath: str = "",
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Send a text or multimodal prompt through the official ``agy acp`` server."""
	exe = findAgyExecutable(configuredPath)
	if not exe:
		raise PlanAuthError(
			"Google Antigravity CLI (agy) was not found. Install it from antigravity.google "
			"and sign in through AI Assistant settings."
		)

	tempDir = tempfile.mkdtemp(prefix="genius_agy_")
	proc = None
	try:
		proc = subprocess.Popen(
			[exe, "acp", "--process-per-session", "--sandbox"],
			stdin=subprocess.PIPE,
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE,
			cwd=tempDir,
			text=True,
			encoding="utf-8",
			errors="replace",
			bufsize=1,
			creationflags=_subprocessFlags(),
		)
		assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

		lineQueue: "queue.Queue[Optional[str]]" = queue.Queue()
		stderrChunks: List[str] = []

		def _readStdout():
			try:
				for raw in proc.stdout:
					lineQueue.put(raw)
			finally:
				lineQueue.put(None)

		def _readStderr():
			try:
				data = proc.stderr.read()
				if data:
					stderrChunks.append(data)
			except Exception:
				pass

		threading.Thread(target=_readStdout, name="AgyAcpStdout", daemon=True).start()
		threading.Thread(target=_readStderr, name="AgyAcpStderr", daemon=True).start()

		deadline = time.monotonic() + max(int(timeout), 15)
		reqCounter = [0]

		def _sendMsg(obj: Dict[str, Any]):
			proc.stdin.write(json.dumps(obj) + "\n")
			proc.stdin.flush()

		def _rpcCall(method: str, params: Dict[str, Any], textChunks: Optional[List[str]] = None) -> Dict[str, Any]:
			reqCounter[0] += 1
			reqId = reqCounter[0]
			_sendMsg({"jsonrpc": "2.0", "id": reqId, "method": method, "params": params})
			while True:
				if isCancelled and isCancelled():
					raise PlanAuthError("Request cancelled.")
				remaining = deadline - time.monotonic()
				if remaining <= 0:
					raise PlanAuthError(
						"The Google Antigravity request timed out. Try a longer timeout in settings."
					)
				try:
					rawLine = lineQueue.get(timeout=min(0.25, remaining))
				except queue.Empty:
					continue
				if rawLine is None:
					stderrText = "".join(stderrChunks).strip()
					raise PlanAuthError(
						"Google Antigravity closed unexpectedly. {0}".format(stderrText)
						if stderrText
						else "Google Antigravity closed unexpectedly."
					)
				line = rawLine.strip()
				if not line:
					continue
				try:
					msg = json.loads(line)
				except ValueError:
					continue
				if not isinstance(msg, dict):
					continue
				# Server-initiated JSON-RPC request (e.g. tool permission prompt).
				if "method" in msg and "id" in msg:
					if msg.get("method") == "session/request_permission":
						_sendMsg({
							"jsonrpc": "2.0",
							"id": msg["id"],
							"result": _pickAcpRejectOption(msg.get("params") or {}),
						})
					else:
						_sendMsg({
							"jsonrpc": "2.0",
							"id": msg["id"],
							"error": {"code": -32601, "message": "Method not supported by client"},
						})
					continue
				# Notification (streaming assistant chunks).
				if "method" in msg and "id" not in msg:
					if textChunks is not None and msg.get("method") == "session/update":
						chunk = _extractAcpUpdateText(msg.get("params") or {})
						if chunk:
							textChunks.append(chunk)
							if onDelta is not None:
								onDelta(chunk)
					continue
				# Response to our request.
				if msg.get("id") == reqId:
					if "error" in msg and msg["error"]:
						err = msg["error"]
						code = err.get("code") if isinstance(err, dict) else None
						errMsg = (
							str(err.get("message") or "")
							if isinstance(err, dict)
							else str(err)
						)
						if code == -32000 or "authentication required" in errMsg.lower():
							raise PlanAuthError(
								"You are not signed in to Google Antigravity. "
								"Open AI Assistant settings and use Sign in to Google Antigravity."
							)
						raise PlanAuthError(
							"Google Antigravity reported an error: {0}".format(errMsg or "Unknown error")
						)
					return msg.get("result") if isinstance(msg.get("result"), dict) else {}

		_rpcCall(
			"initialize",
			{
				"protocolVersion": 1,
				"clientCapabilities": {},
				"clientInfo": {"name": "GeniusAssistant-NVDA", "version": "28.0.0"},
			},
		)

		sessionResult = _rpcCall("session/new", {"cwd": tempDir, "mcpServers": []})
		sessionId = str(sessionResult.get("sessionId") or "")
		if not sessionId:
			raise PlanAuthError("Google Antigravity did not return a session identifier.")

		configOptions = sessionResult.get("configOptions") or []
		if modelId and modelId != "auto":
			desiredWithEffort = "{0}-{1}".format(modelId, effort) if effort else modelId
			matchedModel = (
				_matchAcpConfigValue(configOptions, "model", desiredWithEffort)
				or _matchAcpConfigValue(configOptions, "model", modelId)
				or modelId
			)
			try:
				setRes = _rpcCall(
					"session/set_config_option",
					{"sessionId": sessionId, "configId": "model", "value": matchedModel},
				)
				if isinstance(setRes.get("configOptions"), list):
					configOptions = setRes["configOptions"]
			except PlanAuthError as e:
				# If user picked a model not enabled on their plan, surface a clear message.
				raise PlanAuthError(
					"Could not select model {0} on your Antigravity plan. {1}".format(modelId, e)
				)

		if effort:
			matchedEffort = _matchAcpConfigValue(configOptions, "thought_level", effort)
			if matchedEffort:
				try:
					_rpcCall(
						"session/set_config_option",
						{"sessionId": sessionId, "configId": "thought_level", "value": matchedEffort},
					)
				except PlanAuthError:
					log.debugWarning("AI Assistant: Antigravity model did not accept thought_level", exc_info=True)

		promptBlocks: List[Dict[str, Any]] = [
			{"type": "text", "text": _formatConversationPrompt(systemPrompt, messages)}
		]
		for img in _collectConversationImages(messages):
			promptBlocks.append({
				"type": "image",
				"data": img["data"],
				"mimeType": img["mimeType"],
			})
		for clip in _collectConversationAudio(messages):
			promptBlocks.append({
				"type": "audio",
				"data": clip["data"],
				"mimeType": clip["mimeType"],
			})

		collected: List[str] = []
		promptResult = _rpcCall(
			"session/prompt",
			{"sessionId": sessionId, "prompt": promptBlocks},
			textChunks=collected,
		)
		answer = "".join(collected).strip()
		if not answer:
			# Some ACP servers also include final content in the prompt response.
			fallback = promptResult.get("content")
			if isinstance(fallback, str):
				answer = fallback.strip()
		if not answer:
			raise PlanAuthError("Google Antigravity returned an empty answer.")
		return answer
	finally:
		if proc is not None:
			for stream in (proc.stdin, proc.stdout, proc.stderr):
				if stream is not None:
					try:
						stream.close()
					except Exception:
						pass
			try:
				proc.terminate()
				proc.wait(timeout=3)
			except Exception:
				try:
					proc.kill()
				except Exception:
					pass
		shutil.rmtree(tempDir, ignore_errors=True)


# ---------------------------------------------------------------------------
# ChatGPT Plan — Official "Sign in with ChatGPT" OAuth 2.0 + PKCE & Responses
# ---------------------------------------------------------------------------


def loadChatGptTokens(tokenPath: str) -> Dict[str, Any]:
	"""Load saved ChatGPT OAuth tokens from ``tokenPath``."""
	if not tokenPath or not os.path.isfile(tokenPath):
		return {}
	try:
		with open(tokenPath, "r", encoding="utf-8") as handle:
			data = json.load(handle)
		return data if isinstance(data, dict) else {}
	except Exception:
		log.debugWarning("AI Assistant: could not read ChatGPT token file", exc_info=True)
		return {}


def saveChatGptTokens(tokenPath: str, data: Dict[str, Any]) -> None:
	"""Persist ChatGPT OAuth tokens cleanly inside NVDA's user config directory."""
	parent = os.path.dirname(tokenPath)
	if parent and not os.path.isdir(parent):
		os.makedirs(parent, exist_ok=True)
	tmpPath = tokenPath + ".tmp"
	with open(tmpPath, "w", encoding="utf-8") as handle:
		json.dump(data, handle, indent=2, sort_keys=True)
	os.replace(tmpPath, tokenPath)
	try:
		os.chmod(tokenPath, 0o600)
	except Exception:
		pass


def _postOAuthForm(url: str, formFields: Dict[str, str], timeout: int = 30) -> Dict[str, Any]:
	encoded = urllib.parse.urlencode(formFields).encode("utf-8")
	req = urllib.request.Request(
		url,
		data=encoded,
		headers={
			"Content-Type": "application/x-www-form-urlencoded",
			"Accept": "application/json",
			"User-Agent": PLAN_USER_AGENT,
		},
		method="POST",
	)
	try:
		with urllib.request.urlopen(req, timeout=timeout) as resp:
			raw = resp.read().decode("utf-8", "replace")
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		raise PlanAuthError(
			"ChatGPT authentication failed (HTTP {0}). {1}".format(
				e.code, _extractJsonError(detail) if detail else ""
			).strip()
		)
	except (socket.timeout, TimeoutError):
		raise PlanAuthError("ChatGPT authentication timed out.")
	except urllib.error.URLError as e:
		raise PlanAuthError("Could not reach OpenAI authentication server: {0}".format(getattr(e, "reason", e)))
	if not raw.strip():
		return {}
	try:
		parsed = json.loads(raw)
		return parsed if isinstance(parsed, dict) else {}
	except ValueError:
		raise PlanAuthError("OpenAI returned an unreadable authentication response.")


def buildChatGptAuthorizeUrl(
	redirectUri: str,
	codeChallenge: str,
	state: str,
	nonce: str,
	hostId: str,
	issuedClientId: str = "",
) -> str:
	"""Construct the official Sign in with ChatGPT authorization URL."""
	clientId = (issuedClientId or "").strip() or OPENAI_DYNAMIC_CLIENT_ID
	params: Dict[str, str] = {
		"client_id": clientId,
		"response_type": "code",
		"redirect_uri": redirectUri,
		"scope": OPENAI_PLAN_SCOPES,
		"resource": OPENAI_API_RESOURCE,
		"code_challenge": codeChallenge,
		"code_challenge_method": "S256",
		"state": state,
		"nonce": nonce,
		"ext_agent_host_id": hostId,
	}
	if clientId == OPENAI_DYNAMIC_CLIENT_ID:
		params["agent_name_hint"] = OPENAI_AGENT_NAME_HINT
	return "{0}?{1}".format(OPENAI_AUTH_URL, urllib.parse.urlencode(params))


def signInChatGptOAuth(
	tokenPath: str,
	hostId: str,
	timeout: int = 180,
) -> Dict[str, Any]:
	"""Run the official Sign in with ChatGPT OAuth 2.0 + PKCE browser flow."""
	existing = loadChatGptTokens(tokenPath)
	issuedClientId = str(existing.get("client_id") or "").strip()
	hostId = ensureHostId(hostId)
	codeVerifier, codeChallenge = generatePkcePair()
	state = _base64UrlNoPad(secrets.token_bytes(24))
	nonce = _base64UrlNoPad(secrets.token_bytes(24))

	callbackResult: Dict[str, Any] = {}
	callbackEvent = threading.Event()

	class _CallbackHandler(http.server.BaseHTTPRequestHandler):
		def log_message(self, format, *args):
			pass

		def do_GET(self):
			parsed = urllib.parse.urlparse(self.path)
			if parsed.path != "/callback":
				self.send_response(404)
				self.end_headers()
				return
			query = urllib.parse.parse_qs(parsed.query)
			callbackResult["state"] = (query.get("state") or [""])[0]
			callbackResult["code"] = (query.get("code") or [""])[0]
			callbackResult["client_id"] = (query.get("client_id") or [""])[0]
			callbackResult["error"] = (query.get("error") or [""])[0]
			callbackResult["error_description"] = (query.get("error_description") or [""])[0]

			if callbackResult["error"]:
				title = "ChatGPT sign-in cancelled"
				body = "Sign-in did not complete: {0}".format(
					html.escape(callbackResult["error_description"] or callbackResult["error"])
				)
			else:
				title = "Signed in with ChatGPT"
				body = "Genius AI Assistant is now connected to your ChatGPT plan. You can close this tab and return to NVDA."

			page = (
				"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
				"<title>{0}</title></head><body><main><h1>{0}</h1><p>{1}</p></main></body></html>"
			).format(title, body).encode("utf-8")
			self.send_response(200)
			self.send_header("Content-Type", "text/html; charset=utf-8")
			self.send_header("Content-Length", str(len(page)))
			self.end_headers()
			self.wfile.write(page)
			callbackEvent.set()

	server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
	server.timeout = 0.5
	port = server.server_address[1]
	redirectUri = "http://127.0.0.1:{0}/callback".format(port)

	def _serve():
		deadline = time.monotonic() + timeout
		while not callbackEvent.is_set() and time.monotonic() < deadline:
			server.handle_request()

	serverThread = threading.Thread(target=_serve, name="ChatGptOAuthCallback", daemon=True)
	serverThread.start()

	try:
		authUrl = buildChatGptAuthorizeUrl(
			redirectUri=redirectUri,
			codeChallenge=codeChallenge,
			state=state,
			nonce=nonce,
			hostId=hostId,
			issuedClientId=issuedClientId,
		)
		webbrowser.open(authUrl)
		if not callbackEvent.wait(timeout=timeout):
			raise PlanAuthError("Sign in with ChatGPT timed out waiting for the browser.")
	finally:
		try:
			server.server_close()
		except Exception:
			pass

	if callbackResult.get("error"):
		desc = callbackResult.get("error_description") or callbackResult["error"]
		raise PlanAuthError("Sign in with ChatGPT was not completed: {0}".format(desc))
	if callbackResult.get("state") != state:
		raise PlanAuthError("Sign in with ChatGPT failed security state verification.")
	code = str(callbackResult.get("code") or "").strip()
	if not code:
		raise PlanAuthError("OpenAI did not return an authorization code.")

	effectiveClientId = (
		str(callbackResult.get("client_id") or "").strip()
		or issuedClientId
		or OPENAI_DYNAMIC_CLIENT_ID
	)

	tokenResponse = _postOAuthForm(
		OPENAI_TOKEN_URL,
		{
			"grant_type": "authorization_code",
			"client_id": effectiveClientId,
			"code": code,
			"redirect_uri": redirectUri,
			"code_verifier": codeVerifier,
			"resource": OPENAI_API_RESOURCE,
		},
		timeout=30,
	)

	accessToken = str(tokenResponse.get("access_token") or "").strip()
	if not accessToken:
		raise PlanAuthError("OpenAI did not return an access token.")

	finalClientId = str(tokenResponse.get("client_id") or effectiveClientId).strip()
	if finalClientId == OPENAI_DYNAMIC_CLIENT_ID:
		# Keep whatever client ID was used only if OpenAI didn't issue a dedicated oaiapp_ ID.
		finalClientId = issuedClientId or finalClientId

	expiresIn = int(tokenResponse.get("expires_in") or 3600)
	idClaims = _decodeJwtPayload(str(tokenResponse.get("id_token") or ""))
	email = str(idClaims.get("email") or "").strip()
	name = str(idClaims.get("name") or "").strip()

	record = {
		"client_id": finalClientId,
		"host_id": hostId,
		"access_token": accessToken,
		"refresh_token": str(tokenResponse.get("refresh_token") or existing.get("refresh_token") or "").strip(),
		"expires_at": int(time.time()) + expiresIn,
		"scope": str(tokenResponse.get("scope") or OPENAI_PLAN_SCOPES),
		"email": email,
		"name": name,
	}
	saveChatGptTokens(tokenPath, record)
	return record


def getValidChatGptAccessToken(tokenPath: str, timeout: int = 30) -> str:
	"""Return a valid ChatGPT OAuth access token, refreshing it if expired."""
	record = loadChatGptTokens(tokenPath)
	accessToken = str(record.get("access_token") or "").strip()
	refreshToken = str(record.get("refresh_token") or "").strip()
	expiresAt = int(record.get("expires_at") or 0)
	if accessToken and expiresAt > int(time.time()) + TOKEN_REFRESH_SKEW_SECONDS:
		return accessToken

	if not refreshToken:
		if accessToken:
			return accessToken
		raise PlanAuthError(
			"You are not signed in with ChatGPT. Open AI Assistant settings and click Sign in with ChatGPT."
		)

	clientId = str(record.get("client_id") or "").strip() or OPENAI_DYNAMIC_CLIENT_ID
	tokenResponse = _postOAuthForm(
		OPENAI_TOKEN_URL,
		{
			"grant_type": "refresh_token",
			"client_id": clientId,
			"refresh_token": refreshToken,
			"resource": OPENAI_API_RESOURCE,
		},
		timeout=min(timeout, 30),
	)
	newAccess = str(tokenResponse.get("access_token") or "").strip()
	if not newAccess:
		raise PlanAuthError(
			"Your ChatGPT session expired. Open AI Assistant settings and sign in with ChatGPT again."
		)
	expiresIn = int(tokenResponse.get("expires_in") or 3600)
	record["access_token"] = newAccess
	if tokenResponse.get("refresh_token"):
		record["refresh_token"] = str(tokenResponse["refresh_token"]).strip()
	if tokenResponse.get("client_id"):
		record["client_id"] = str(tokenResponse["client_id"]).strip()
	record["expires_at"] = int(time.time()) + expiresIn
	saveChatGptTokens(tokenPath, record)
	return newAccess


def signOutChatGptOAuth(tokenPath: str) -> None:
	"""Revoke (best-effort) and remove local ChatGPT OAuth tokens."""
	record = loadChatGptTokens(tokenPath)
	clientId = str(record.get("client_id") or "").strip()
	for tokenKey in ("refresh_token", "access_token"):
		tok = str(record.get(tokenKey) or "").strip()
		if tok and clientId:
			try:
				_postOAuthForm(
					OPENAI_REVOKE_URL,
					{"token": tok, "client_id": clientId},
					timeout=10,
				)
			except Exception:
				pass
	if tokenPath and os.path.isfile(tokenPath):
		try:
			os.remove(tokenPath)
		except Exception as e:
			raise PlanAuthError("Could not remove saved ChatGPT credentials: {0}".format(e))


def _buildResponsesInput(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	"""Convert conversation messages (with optional images/audio) to Responses API input."""
	items: List[Dict[str, Any]] = []
	for msg in messages:
		role = "assistant" if msg.get("role") == "assistant" else "user"
		text = str(msg.get("content") or "")
		images = msg.get("images") or []
		audio = msg.get("audio") or []
		if role == "assistant":
			items.append({
				"role": "assistant",
				"content": [{"type": "output_text", "text": text}],
			})
			continue
		content: List[Dict[str, Any]] = []
		if text:
			content.append({"type": "input_text", "text": text})
		for img in images:
			if isinstance(img, dict) and img.get("data"):
				mime = str(img.get("mimeType") or "image/png")
				content.append({
					"type": "input_image",
					"image_url": "data:{0};base64,{1}".format(mime, img["data"]),
				})
		for clip in audio:
			if isinstance(clip, dict) and clip.get("data"):
				content.append({
					"type": "input_audio",
					"input_audio": {
						"data": clip["data"],
						"format": str(clip.get("format") or "mp3"),
					},
				})
		items.append({"role": "user", "content": content or [{"type": "input_text", "text": ""}]})
	return items


def parseResponsesSseStream(
	lines,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> str:
	"""Parse an OpenAI Responses API SSE stream into final output text."""
	deltas: List[str] = []
	completedText: List[str] = []
	for rawLine in lines:
		if isCancelled and isCancelled():
			raise PlanAuthError("Request cancelled.")
		line = rawLine.decode("utf-8", "replace") if isinstance(rawLine, bytes) else str(rawLine)
		line = line.strip()
		if not line or not line.startswith("data:"):
			continue
		dataStr = line[5:].strip()
		if dataStr == "[DONE]":
			break
		try:
			event = json.loads(dataStr)
		except ValueError:
			continue
		if not isinstance(event, dict):
			continue
		eventType = event.get("type")
		if eventType == "response.output_text.delta":
			delta = event.get("delta")
			if isinstance(delta, str) and delta:
				deltas.append(delta)
				if onDelta is not None:
					onDelta(delta)
		elif eventType == "response.failed":
			respObj = event.get("response") if isinstance(event.get("response"), dict) else {}
			err = respObj.get("error") if isinstance(respObj.get("error"), dict) else {}
			detail = str(err.get("message") or err.get("code") or "The response failed.")
			raise PlanAuthError("ChatGPT could not complete the request. {0}".format(detail))
		elif eventType == "error":
			detail = _extractJsonError(json.dumps(event))
			raise PlanAuthError("ChatGPT reported an error. {0}".format(detail))
		elif eventType == "response.completed":
			respObj = event.get("response") if isinstance(event.get("response"), dict) else {}
			for outItem in respObj.get("output") or ():
				if not isinstance(outItem, dict):
					continue
				for part in outItem.get("content") or ():
					if isinstance(part, dict) and part.get("type") == "output_text":
						text = part.get("text")
						if isinstance(text, str) and text:
							completedText.append(text)
	result = "".join(deltas).strip()
	if not result:
		result = "\n".join(completedText).strip()
	if not result:
		raise PlanAuthError("ChatGPT returned an empty answer.")
	return result


def callChatGptResponses(
	accessToken: str,
	modelId: str,
	effort: Optional[str],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	timeout: int,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> str:
	"""Call OpenAI's ``/v1/responses`` endpoint with a Sign in with ChatGPT token."""
	payload: Dict[str, Any] = {
		"model": modelId,
		"input": _buildResponsesInput(messages),
		"stream": True,
		"store": False,
	}
	if systemPrompt:
		payload["instructions"] = systemPrompt
	if effort and effort != "none":
		payload["reasoning"] = {"effort": effort}

	body = json.dumps(payload).encode("utf-8")
	req = urllib.request.Request(
		OPENAI_RESPONSES_URL,
		data=body,
		headers={
			"Authorization": "Bearer {0}".format(accessToken),
			"Content-Type": "application/json",
			"Accept": "text/event-stream",
			"User-Agent": PLAN_USER_AGENT,
		},
		method="POST",
	)
	try:
		with urllib.request.urlopen(req, timeout=timeout) as resp:
			return parseResponsesSseStream(resp, onDelta=onDelta, isCancelled=isCancelled)
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		msg = _extractJsonError(detail) if detail else ""
		if e.code == 401:
			raise PlanAuthError(
				"Your ChatGPT sign-in was rejected or expired. Sign in with ChatGPT again in settings."
			)
		if e.code == 429:
			raise PlanAuthError(
				"ChatGPT plan usage limit reached. Wait a moment or check your ChatGPT app limits. {0}".format(msg).strip()
			)
		if e.code == 403:
			raise PlanAuthError(
				"Your ChatGPT plan does not allow this model or action. {0}".format(msg).strip()
			)
		if e.code == 404:
			raise PlanAuthError(
				"The selected model was not found on your ChatGPT plan. Choose another model. {0}".format(msg).strip()
			)
		raise PlanAuthError("ChatGPT returned HTTP {0}. {1}".format(e.code, msg).strip())
	except (socket.timeout, TimeoutError):
		raise PlanAuthError("The ChatGPT request timed out. Try a longer timeout in settings.")
	except urllib.error.URLError as e:
		raise PlanAuthError("Could not reach ChatGPT. {0}".format(getattr(e, "reason", e)))


def parseChatGptModelsPayload(parsed: Any) -> List[Dict[str, Any]]:
	"""Parse OpenAI's ``/v1/models`` or Codex ``models_cache.json`` payload.

	Sign in with ChatGPT returns ``{"models": [{"slug", "display_name",
	"description", "visibility", "supported_reasoning_levels",
	"input_modalities", ...}]}`` in server-recommended order. Standard API
	responses use ``{"data": [{"id", ...}]}``. Both shapes are handled here.
	"""
	if not isinstance(parsed, dict):
		return []
	results: List[Dict[str, Any]] = []
	seen = set()

	rawModels = parsed.get("models")
	if isinstance(rawModels, list):
		for item in rawModels:
			if not isinstance(item, dict):
				continue
			visibility = str(item.get("visibility") or "list").lower()
			if visibility != "list":
				continue
			if item.get("supported_in_api") is False:
				continue
			slug = str(item.get("slug") or item.get("id") or "").strip()
			if not slug or slug in seen:
				continue
			seen.add(slug)
			efforts: List[str] = []
			for level in item.get("supported_reasoning_levels") or ():
				if isinstance(level, dict) and isinstance(level.get("effort"), str):
					efforts.append(level["effort"])
				elif isinstance(level, str):
					efforts.append(level)
			modalities = [
				str(m) for m in (item.get("input_modalities") or ()) if isinstance(m, str)
			]
			results.append({
				"id": slug,
				"displayName": str(item.get("display_name") or slug).strip(),
				"description": str(item.get("description") or "").strip(),
				"efforts": tuple(efforts),
				"modalities": tuple(modalities),
			})
		return results

	rawData = parsed.get("data")
	if isinstance(rawData, list):
		for item in rawData:
			if not isinstance(item, dict):
				continue
			slug = str(item.get("id") or item.get("slug") or "").strip()
			if not slug or slug in seen:
				continue
			seen.add(slug)
			results.append({
				"id": slug,
				"displayName": str(item.get("display_name") or slug).strip(),
				"description": str(item.get("description") or "").strip(),
				"efforts": (),
				"modalities": (),
			})
	return results


def readCodexModelsCache() -> List[Dict[str, Any]]:
	"""Read the local Codex CLI model cache if present (``~/.codex/models_cache.json``)."""
	codexHome = os.environ.get("CODEX_HOME") or os.path.join(os.path.expanduser("~"), ".codex")
	cachePath = os.path.join(codexHome, "models_cache.json")
	if not os.path.isfile(cachePath):
		return []
	try:
		with open(cachePath, "r", encoding="utf-8", errors="replace") as handle:
			parsed = json.load(handle)
		return parseChatGptModelsPayload(parsed)
	except Exception:
		log.debugWarning("AI Assistant: could not read Codex models cache", exc_info=True)
		return []


def fetchChatGptOAuthModels(tokenPath: str, timeout: int = 30) -> List[Dict[str, Any]]:
	"""Fetch the models available to the signed-in ChatGPT OAuth account."""
	token = getValidChatGptAccessToken(tokenPath, timeout=timeout)
	req = urllib.request.Request(
		OPENAI_MODELS_URL,
		headers={
			"Authorization": "Bearer {0}".format(token),
			"Accept": "application/json",
			"User-Agent": PLAN_USER_AGENT,
		},
		method="GET",
	)
	try:
		with urllib.request.urlopen(req, timeout=min(timeout, 30)) as resp:
			parsed = json.loads(resp.read().decode("utf-8", "replace"))
	except urllib.error.HTTPError as e:
		try:
			detail = e.read().decode("utf-8", "replace")
		except Exception:
			detail = ""
		raise PlanAuthError(
			"Could not load ChatGPT models (HTTP {0}). {1}".format(
				e.code, _extractJsonError(detail) if detail else ""
			).strip()
		)
	except Exception as e:
		raise PlanAuthError("Could not load ChatGPT models: {0}".format(e))
	return parseChatGptModelsPayload(parsed)


def fetchChatGptPlanModels(
	tokenPath: str,
	authMode: str = "auto",
	codexPath: str = "",
	timeout: int = 30,
) -> List[Dict[str, Any]]:
	"""Fetch the live model list for the active ChatGPT plan backend."""
	record = loadChatGptTokens(tokenPath)
	hasOAuth = bool(record.get("access_token") or record.get("refresh_token"))
	if authMode == "oauth" or (authMode == "auto" and hasOAuth):
		return fetchChatGptOAuthModels(tokenPath, timeout=timeout)
	if authMode == "codex" or (authMode == "auto" and getCodexStatus(codexPath)[0]):
		cached = readCodexModelsCache()
		if cached:
			return cached
		raise PlanAuthError(
			"Codex CLI is signed in, but its local model cache was not found yet. "
			"Run one command in Codex CLI or sign in with browser OAuth to load live models."
		)
	raise PlanAuthError(
		"Sign in with ChatGPT first before refreshing the ChatGPT plan model list."
	)


# ---------------------------------------------------------------------------
# ChatGPT Plan — Official OpenAI Codex CLI Backend (`codex login` / `codex exec`)
# ---------------------------------------------------------------------------


def findCodexExecutable(configuredPath: str = "") -> Optional[str]:
	"""Locate the official OpenAI Codex CLI executable (``codex``)."""
	candidates: List[str] = []
	if configuredPath and configuredPath.strip():
		candidates.append(os.path.expandvars(os.path.expanduser(configuredPath.strip())))
	onPath = shutil.which("codex")
	if onPath:
		candidates.append(onPath)
	if os.name == "nt":
		localAppData = os.environ.get("LOCALAPPDATA", "")
		appData = os.environ.get("APPDATA", "")
		if localAppData:
			candidates.append(os.path.join(localAppData, "Programs", "OpenAI", "Codex", "bin", "codex.exe"))
		if appData:
			candidates.append(os.path.join(appData, "npm", "codex.cmd"))
	for path in candidates:
		if path and os.path.isfile(path):
			return path
	return None


def getCodexStatus(configuredPath: str = "") -> Tuple[bool, str]:
	"""Return ``(isSignedIn, statusMessage)`` for the official Codex CLI."""
	exe = findCodexExecutable(configuredPath)
	if not exe:
		return (False, "OpenAI Codex CLI is not installed.")
	try:
		proc = subprocess.run(
			[exe, "login", "status"],
			capture_output=True,
			text=True,
			timeout=10,
			creationflags=_subprocessFlags(),
		)
	except Exception as e:
		return (False, "Could not check Codex CLI status: {0}".format(e))
	detail = (proc.stdout or proc.stderr or "").strip()
	if proc.returncode == 0 and "logged in" in detail.lower():
		return (True, "Signed in via Codex CLI ({0}).".format(detail.splitlines()[0].strip()))
	return (False, "Codex CLI is not signed in.")


def signInCodex(configuredPath: str = "", timeout: int = 300) -> str:
	"""Launch the official ``codex login`` browser flow."""
	exe = findCodexExecutable(configuredPath)
	if not exe:
		raise PlanAuthError("OpenAI Codex CLI was not found on this computer.")
	try:
		proc = subprocess.run(
			[exe, "login"],
			capture_output=True,
			text=True,
			timeout=timeout,
			creationflags=_subprocessFlags(),
		)
	except subprocess.TimeoutExpired:
		raise PlanAuthError("Codex CLI sign-in timed out.")
	except Exception as e:
		raise PlanAuthError("Could not launch Codex CLI sign-in: {0}".format(e))
	if proc.returncode != 0:
		detail = (proc.stderr or proc.stdout or "").strip()
		raise PlanAuthError("Codex CLI sign-in failed. {0}".format(detail).strip())
	signedIn, msg = getCodexStatus(configuredPath)
	if not signedIn:
		raise PlanAuthError(msg)
	return msg


def signOutCodex(configuredPath: str = "") -> None:
	"""Sign out of the official Codex CLI."""
	exe = findCodexExecutable(configuredPath)
	if not exe:
		return
	subprocess.run(
		[exe, "logout"],
		capture_output=True,
		text=True,
		timeout=15,
		creationflags=_subprocessFlags(),
	)


def callCodexExec(
	modelId: str,
	effort: Optional[str],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	timeout: int,
	configuredPath: str = "",
	isCancelled: Optional[Callable[[], bool]] = None,
) -> str:
	"""Run a text or multimodal prompt through the official ``codex exec`` CLI."""
	exe = findCodexExecutable(configuredPath)
	if not exe:
		raise PlanAuthError(
			"OpenAI Codex CLI was not found. Sign in with ChatGPT in AI Assistant settings, "
			"or install Codex CLI."
		)
	tempDir = tempfile.mkdtemp(prefix="genius_codex_")
	outFile = os.path.join(tempDir, "last_message.txt")
	proc = None
	try:
		cmd: List[str] = [
			exe,
			"exec",
			"--ephemeral",
			"--skip-git-repo-check",
			"--sandbox",
			"read-only",
			"--ignore-user-config",
			"--color",
			"never",
			"-C",
			tempDir,
			"-o",
			outFile,
		]
		if modelId and modelId != "auto":
			cmd.extend(["-m", modelId])
		if effort and effort != "none":
			cmd.extend(["-c", "model_reasoning_effort={0}".format(effort)])

		for idx, img in enumerate(_collectConversationImages(messages)):
			ext = ".jpg" if "jpeg" in img["mimeType"] else ".png"
			imgPath = os.path.join(tempDir, "image_{0}{1}".format(idx, ext))
			with open(imgPath, "wb") as handle:
				handle.write(base64.b64decode(img["data"]))
			cmd.extend(["-i", imgPath])

		cmd.append("-")
		promptText = _formatConversationPrompt(systemPrompt, messages)

		proc = subprocess.Popen(
			cmd,
			stdin=subprocess.PIPE,
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE,
			cwd=tempDir,
			text=True,
			encoding="utf-8",
			errors="replace",
			creationflags=_subprocessFlags(),
		)
		assert proc.stdin is not None
		proc.stdin.write(promptText)
		proc.stdin.close()

		deadline = time.monotonic() + max(int(timeout), 15)
		while proc.poll() is None:
			if isCancelled and isCancelled():
				raise PlanAuthError("Request cancelled.")
			if time.monotonic() >= deadline:
				raise PlanAuthError("The ChatGPT Codex request timed out. Try a longer timeout in settings.")
			time.sleep(0.15)

		stdout = proc.stdout.read() if proc.stdout else ""
		stderr = proc.stderr.read() if proc.stderr else ""
		if proc.returncode != 0:
			detail = (stderr or stdout or "").strip()
			if "login" in detail.lower() or "auth" in detail.lower():
				raise PlanAuthError(
					"You are not signed in to ChatGPT. Open AI Assistant settings and click Sign in with ChatGPT."
				)
			raise PlanAuthError("ChatGPT Codex CLI failed. {0}".format(detail[-300:] if detail else "").strip())

		answer = ""
		if os.path.isfile(outFile):
			with open(outFile, "r", encoding="utf-8", errors="replace") as handle:
				answer = handle.read().strip()
		if not answer:
			answer = stdout.strip()
		if not answer:
			raise PlanAuthError("ChatGPT returned an empty answer.")
		return answer
	finally:
		if proc is not None:
			if proc.poll() is None:
				try:
					proc.terminate()
					proc.wait(timeout=3)
				except Exception:
					try:
						proc.kill()
					except Exception:
						pass
			for stream in (proc.stdin, proc.stdout, proc.stderr):
				if stream is not None:
					try:
						stream.close()
					except Exception:
						pass
		shutil.rmtree(tempDir, ignore_errors=True)


def getChatGptPlanStatus(
	tokenPath: str,
	authMode: str = "auto",
	codexPath: str = "",
) -> Tuple[bool, str]:
	"""Return combined ``(isSignedIn, statusMessage)`` for the ChatGPT plan."""
	record = loadChatGptTokens(tokenPath)
	hasOAuth = bool(record.get("access_token") or record.get("refresh_token"))
	if authMode in ("auto", "oauth") and hasOAuth:
		label = record.get("email") or record.get("name") or "ChatGPT account"
		return (True, "Signed in with ChatGPT ({0}).".format(label))
	if authMode in ("auto", "codex"):
		codexOk, codexMsg = getCodexStatus(codexPath)
		if codexOk:
			return (True, codexMsg)
		if authMode == "codex":
			return (False, codexMsg)
	return (False, "Not signed in to a ChatGPT plan. Click Sign in with ChatGPT to connect.")


def callChatGptPlan(
	tokenPath: str,
	authMode: str,
	modelId: str,
	effort: Optional[str],
	systemPrompt: str,
	messages: List[Dict[str, Any]],
	timeout: int,
	codexPath: str = "",
	isCancelled: Optional[Callable[[], bool]] = None,
	onDelta: Optional[Callable[[str], None]] = None,
) -> str:
	"""Dispatch a ChatGPT plan request via OAuth Responses API or Codex CLI."""
	record = loadChatGptTokens(tokenPath)
	hasOAuth = bool(record.get("access_token") or record.get("refresh_token"))
	if authMode == "oauth" or (authMode == "auto" and hasOAuth):
		token = getValidChatGptAccessToken(tokenPath, timeout=timeout)
		return callChatGptResponses(
			token,
			modelId,
			effort,
			systemPrompt,
			messages,
			timeout,
			onDelta=onDelta,
			isCancelled=isCancelled,
		)
	if authMode == "codex" or (authMode == "auto" and getCodexStatus(codexPath)[0]):
		return callCodexExec(
			modelId=modelId,
			effort=effort,
			systemPrompt=systemPrompt,
			messages=messages,
			timeout=timeout,
			configuredPath=codexPath,
			isCancelled=isCancelled,
		)
	raise PlanAuthError(
		"You are not signed in to a ChatGPT plan. Open AI Assistant settings and click Sign in with ChatGPT."
	)
