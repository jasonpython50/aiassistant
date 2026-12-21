# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""SSE streaming parsers and sentence-level speech buffering for live replies."""

import json
import re
from typing import Any, Callable, Dict, List, Optional


#: Flush buffer if a long clause has no sentence punctuation yet.
_MAX_UNFLUSHED_CHARS = 220


class SentenceSpeechBuffer:
	"""Accumulate streamed token deltas and emit complete sentences for speech."""

	def __init__(self, cleaner: Optional[Callable[[str], str]] = None):
		self._buffer = ""
		self._cleaner = cleaner

	def _clean(self, text: str) -> str:
		if self._cleaner is not None:
			text = self._cleaner(text)
		return re.sub(r"\s+", " ", text).strip()

	def feed(self, delta: str) -> List[str]:
		"""Add ``delta`` and return zero or more speakable sentences."""
		if not delta:
			return []
		self._buffer += delta
		ready: List[str] = []

		while True:
			# Paragraph break always flushes.
			paraMatch = re.search(r"\n\s*\n", self._buffer)
			sentMatch = re.search(r"[.!?](?:[\"'”’\)\]]+)?(?:\s+|\n)", self._buffer)
			splitAt = None
			if paraMatch and sentMatch:
				splitAt = min(paraMatch.end(), sentMatch.end())
			elif paraMatch:
				splitAt = paraMatch.end()
			elif sentMatch:
				splitAt = sentMatch.end()
			elif len(self._buffer) >= _MAX_UNFLUSHED_CHARS:
				# Flush at the last whitespace before the limit so speech doesn't stall.
				spaceIdx = self._buffer.rfind(" ", 0, _MAX_UNFLUSHED_CHARS)
				if spaceIdx > 40:
					splitAt = spaceIdx + 1

			if splitAt is None:
				break
			chunk = self._buffer[:splitAt]
			self._buffer = self._buffer[splitAt:]
			cleaned = self._clean(chunk)
			if cleaned:
				ready.append(cleaned)
		return ready

	def flush(self) -> Optional[str]:
		"""Emit any remaining text when the stream finishes."""
		if not self._buffer:
			return None
		remaining = self._clean(self._buffer)
		self._buffer = ""
		return remaining or None


def iterSseJsonEvents(lines, isCancelled: Optional[Callable[[], bool]] = None):
	"""Yield parsed JSON objects from ``data: ...`` lines in an SSE stream."""
	for rawLine in lines:
		if isCancelled and isCancelled():
			raise InterruptedError("Request cancelled.")
		line = rawLine.decode("utf-8", "replace") if isinstance(rawLine, bytes) else str(rawLine)
		line = line.strip()
		if not line or not line.startswith("data:"):
			continue
		payload = line[5:].strip()
		if not payload or payload == "[DONE]":
			if payload == "[DONE]":
				break
			continue
		try:
			parsed = json.loads(payload)
		except ValueError:
			continue
		if isinstance(parsed, dict):
			yield parsed


def parseOpenAiChatSseStream(
	lines,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
	"""Parse an OpenAI/xAI/OpenRouter chat completions SSE stream."""
	parts: List[str] = []
	finishReason = None
	errorObj = None
	for event in iterSseJsonEvents(lines, isCancelled=isCancelled):
		if event.get("error"):
			errorObj = event["error"]
			break
		choices = event.get("choices") or []
		if not choices:
			continue
		choice = choices[0]
		if choice.get("error"):
			errorObj = choice["error"]
			break
		if choice.get("finish_reason"):
			finishReason = choice["finish_reason"]
		delta = choice.get("delta") or {}
		content = delta.get("content")
		if isinstance(content, str) and content:
			parts.append(content)
			if onDelta is not None:
				onDelta(content)
		elif isinstance(content, list):
			for block in content:
				if isinstance(block, dict) and block.get("text"):
					piece = str(block["text"])
					parts.append(piece)
					if onDelta is not None:
						onDelta(piece)
	return {
		"text": "".join(parts).strip(),
		"finishReason": finishReason,
		"error": errorObj,
	}


def parseAnthropicSseStream(
	lines,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
	"""Parse an Anthropic messages SSE stream, skipping thinking deltas."""
	parts: List[str] = []
	stopReason = None
	errorObj = None
	for event in iterSseJsonEvents(lines, isCancelled=isCancelled):
		evType = event.get("type")
		if evType == "error":
			errorObj = event.get("error") or event
			break
		if evType == "content_block_delta":
			delta = event.get("delta") or {}
			if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
				piece = delta["text"]
				if piece:
					parts.append(piece)
					if onDelta is not None:
						onDelta(piece)
		elif evType == "message_delta":
			delta = event.get("delta") or {}
			if delta.get("stop_reason"):
				stopReason = delta["stop_reason"]
	return {
		"text": "".join(parts).strip(),
		"stopReason": stopReason,
		"error": errorObj,
	}


def parseGeminiSseStream(
	lines,
	onDelta: Optional[Callable[[str], None]] = None,
	isCancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
	"""Parse a Google Gemini ``streamGenerateContent?alt=sse`` stream."""
	parts: List[str] = []
	finishReason = None
	blockReason = None
	for event in iterSseJsonEvents(lines, isCancelled=isCancelled):
		feedback = event.get("promptFeedback") or {}
		if feedback.get("blockReason"):
			blockReason = feedback["blockReason"]
			break
		candidates = event.get("candidates") or []
		if not candidates:
			continue
		cand = candidates[0]
		if cand.get("finishReason"):
			finishReason = cand["finishReason"]
		content = cand.get("content") or {}
		for part in content.get("parts") or ():
			if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
				piece = part["text"]
				if piece:
					parts.append(piece)
					if onDelta is not None:
						onDelta(piece)
	return {
		"text": "".join(parts).strip(),
		"finishReason": finishReason,
		"blockReason": blockReason,
	}
