# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""Prompt presets, specialized vision/audio prompts, and session history."""

import time
from typing import Any, List, Optional, Tuple


#: Built-in quick prompt presets shown in the Prompt Presets menu.
DEFAULT_PRESETS: List[Tuple[str, str]] = [
	(
		"Summarize",
		"Summarize the following clearly and concisely, highlighting the key points:\n\n{text}",
	),
	(
		"Proofread and fix grammar",
		"Proofread the following text, fix spelling, grammar and punctuation, and return only the improved version:\n\n{text}",
	),
	(
		"Explain simply",
		"Explain the following in plain, everyday language:\n\n{text}",
	),
	(
		"Draft a polite reply",
		"Draft a clear, polite and concise reply to the following message:\n\n{text}",
	),
	(
		"Extract dates, tasks and links",
		"Extract all key dates, deadlines, action items, links, phone numbers and contact details from the following:\n\n{text}",
	),
	(
		"Translate to English",
		"Translate the following into natural English:\n\n{text}",
	),
	(
		"Translate to Spanish",
		"Translate the following into natural Spanish:\n\n{text}",
	),
	(
		"Translate to French",
		"Translate the following into natural French:\n\n{text}",
	),
]

#: Specialized prompt for active window capture.
DEFAULT_WINDOW_PROMPT = (
	"Describe this application window clearly and concisely for a blind screen reader user. "
	"State the window or application shown, summarize the layout, active controls, dialogs, "
	"error messages, notifications, and include any important visible text verbatim."
)

#: Specialized prompt for verbatim OCR text extraction.
DEFAULT_OCR_PROMPT = (
	"Extract and transcribe all visible text in this image verbatim, preserving reading order "
	"and line structure. Output only the extracted text without extra commentary. "
	"If there is no readable text in the image, reply: No readable text found."
)

#: Specialized prompt for comparing two screenshots (before vs after).
DEFAULT_SCREEN_DIFF_PROMPT = (
	"Compare these two screenshots in order: the first image is BEFORE and the second image is AFTER. "
	"Describe clearly and concisely for a blind screen reader user everything that changed on screen, "
	"including new dialogs, popups, error messages, page navigation, updated values, or focus changes. "
	"Include any new visible text verbatim. If nothing visibly changed, say so."
)

#: Specialized prompt for audio file transcription and summary.
DEFAULT_AUDIO_PROMPT = (
	"Transcribe this audio accurately verbatim, then provide a brief summary of the main points "
	"and speaker tone for a blind screen reader user."
)


def parseCustomPresets(rawText: str) -> List[Tuple[str, str]]:
	"""Parse ``Name | Prompt template`` lines into ``(name, template)`` tuples."""
	presets: List[Tuple[str, str]] = []
	for rawLine in (rawText or "").splitlines():
		line = rawLine.strip()
		if not line or line.startswith("#"):
			continue
		if "|" in line:
			name, template = line.split("|", 1)
			name = name.strip()
			template = template.strip()
			if name and template:
				presets.append((name, template))
		else:
			# Allow bare instruction lines using the instruction itself as label.
			label = line[:48].rstrip() + ("..." if len(line) > 48 else "")
			presets.append((label, line))
	return presets


def getAllPresets(customPresetsText: str) -> List[Tuple[str, str]]:
	"""Return user-defined presets first, followed by built-in presets."""
	custom = parseCustomPresets(customPresetsText)
	seen = {name.lower() for name, _ in custom}
	combined = list(custom)
	for name, template in DEFAULT_PRESETS:
		if name.lower() not in seen:
			combined.append((name, template))
	return combined


class HistoryEntry:
	"""One completed response kept in memory for reopening or saving."""

	def __init__(
		self,
		title: str,
		questionSummary: str,
		serviceId: str,
		modelId: str,
		conversation: Any,
		displayText: str,
		timestamp: Optional[str] = None,
	):
		self.title = title
		self.questionSummary = questionSummary
		self.serviceId = serviceId
		self.modelId = modelId
		self.conversation = conversation
		self.displayText = displayText
		self.timestamp = timestamp or time.strftime("%H:%M:%S")

	def label(self) -> str:
		preview = self.questionSummary.replace("\n", " ").strip()
		if len(preview) > 55:
			preview = preview[:52].rstrip() + "..."
		return "{time} — {title} ({model}): {preview}".format(
			time=self.timestamp,
			title=self.title,
			model=self.modelId,
			preview=preview or self.title,
		)


class SessionHistory:
	"""Bounded in-memory list of recent conversations for this NVDA session."""

	def __init__(self, maxItems: int = 15):
		self.maxItems = maxItems
		self._entries: List[HistoryEntry] = []

	def add(self, entry: HistoryEntry) -> None:
		# Update in place if this conversation is already the most recent entry (follow-up).
		for idx, existing in enumerate(self._entries):
			if existing.conversation is entry.conversation:
				self._entries.pop(idx)
				break
		self._entries.insert(0, entry)
		if len(self._entries) > self.maxItems:
			self._entries = self._entries[:self.maxItems]

	def latest(self) -> Optional[HistoryEntry]:
		return self._entries[0] if self._entries else None

	def items(self) -> List[HistoryEntry]:
		return list(self._entries)


def formatTranscriptForSave(title: str, modelId: str, displayText: str) -> str:
	"""Format a response window transcript for saving to a UTF-8 text file."""
	header = "{0} ({1}) — {2}".format(title, modelId, time.strftime("%Y-%m-%d %H:%M:%S"))
	return "{0}\n{1}\n\n{2}\n".format(header, "=" * len(header), (displayText or "").strip())
