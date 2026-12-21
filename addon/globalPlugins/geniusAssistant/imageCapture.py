# -*- coding: UTF-8 -*-
# Genius AI Assistant, a global plugin for NVDA.
# Copyright (C) 2025-2026 Emmanuel Asamoah
# This file is covered by the GNU General Public License, version 2 or later.

"""Capture the focused image anywhere on Windows, including inside WhatsApp.

Resolution order:
1. If focus is on an image file in File Explorer or on the Desktop, read the
   file directly rather than taking a tiny screenshot of its list icon.
2. Otherwise locate the best visual NVDA object: the browse mode object at the
   virtual caret (for web browsers and web-based apps), the navigator object
   when explicitly positioned on a graphic, or the focused object.
3. Inside containers such as WhatsApp chat message bubbles or links wrapping an
   image, inspect descendants (breadth-first, bounded) to find the prominent
   graphic/image element rather than capturing surrounding chrome. If none is
   found, capture the focused container itself.
4. Capture the screen rectangle using ``wx.ScreenDC`` (pure wxPython, no
   external Pillow/pywin32 dependencies), resize oversized images, and encode
   to PNG (or JPEG if very large).
5. When no focused image or valid bounding box exists and clipboard fallback is
   enabled, fall back to a bitmap or image file on the Windows clipboard.
"""

import base64
import ctypes
import io
import os
import time
from typing import Any, List, Optional, Tuple

from logHandler import log

try:
	import api
except Exception:  # pragma: no cover - outside NVDA runtime.
	api = None  # type: ignore[assignment]

try:
	import controlTypes
except Exception:  # pragma: no cover - outside NVDA runtime.
	controlTypes = None  # type: ignore[assignment]

try:
	import textInfos
except Exception:  # pragma: no cover - outside NVDA runtime.
	textInfos = None  # type: ignore[assignment]

try:
	import wx
except Exception:  # pragma: no cover - outside NVDA runtime.
	wx = None  # type: ignore[assignment]


#: Image file extensions accepted when reading directly from disk or clipboard.
IMAGE_EXTENSIONS = frozenset({
	".png",
	".jpg",
	".jpeg",
	".webp",
	".gif",
	".bmp",
	".tif",
	".tiff",
	".jfif",
})

#: Audio file extensions supported for transcription/summary (including WhatsApp voice notes).
AUDIO_EXTENSIONS = frozenset({
	".mp3",
	".wav",
	".ogg",
	".opus",
	".m4a",
	".flac",
	".aac",
	".webm",
})

#: DWM attribute for extended frame bounds (excludes invisible Win10/11 drop shadows).
_DWMWA_EXTENDED_FRAME_BOUNDS = 9

#: Maximum edge length sent to vision models. Keeps uploads fast while keeping
#: small screenshots and text inside images crisp and legible.
MAX_IMAGE_DIMENSION = 2048

#: Maximum encoded payload size before falling back from PNG to JPEG.
PNG_SOFT_LIMIT_BYTES = 4 * 1024 * 1024

#: Hard ceiling for local image files read from disk (25 MiB).
MAX_FILE_BYTES = 25 * 1024 * 1024

#: Minimum pixel dimension for a valid captured screen region.
MIN_CAPTURE_DIMENSION = 8

#: Minimum pixel dimension for a prominent embedded graphic inside a container.
MIN_EMBEDDED_GRAPHIC_SIZE = 40

#: UIA ControlType ID for Image controls (UIA_ImageControlTypeId).
_UIA_IMAGE_CONTROL_TYPE = 50006

#: Keywords in WhatsApp / UIA metadata indicating media/image elements.
_MEDIA_KEYWORDS = (
	"image",
	"photo",
	"picture",
	"media",
	"sticker",
	"thumbnail",
	"gif",
	"attachment",
	"preview",
	"graphic",
)

#: Small UI chrome keywords to avoid treating as the main image in a lightbox.
_CHROME_KEYWORDS = (
	"close",
	"back",
	"forward",
	"reply",
	"react",
	"download",
	"save",
	"delete",
	"star",
	"menu",
	"more",
	"zoom",
	"rotate",
	"mute",
	"send",
	"emoji",
	"search",
)

#: Win32 GetSystemMetrics constants for the primary and virtual desktop.
_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_MONITOR_DEFAULTTONEAREST = 2


class _WinRect(ctypes.Structure):
	_fields_ = [
		("left", ctypes.c_long),
		("top", ctypes.c_long),
		("right", ctypes.c_long),
		("bottom", ctypes.c_long),
	]


class _MonitorInfo(ctypes.Structure):
	_fields_ = [
		("cbSize", ctypes.c_ulong),
		("rcMonitor", _WinRect),
		("rcWork", _WinRect),
		("dwFlags", ctypes.c_ulong),
	]


class ImageCaptureError(Exception):
	"""Raised when no usable image can be captured for description."""


class CapturedImage:
	"""Container for an encoded image ready to send to any vision provider."""

	def __init__(
		self,
		data: bytes,
		mimeType: str,
		sourceLabel: str = "",
		width: int = 0,
		height: int = 0,
	):
		self.data = data
		self.mimeType = mimeType
		self.sourceLabel = sourceLabel
		self.width = width
		self.height = height

	def toBase64(self) -> str:
		return base64.b64encode(self.data).decode("ascii")

	def toDataUrl(self) -> str:
		return "data:{0};base64,{1}".format(self.mimeType, self.toBase64())

	def toAttachmentDict(self) -> dict:
		return {
			"mimeType": self.mimeType,
			"data": self.toBase64(),
			"sourceLabel": self.sourceLabel,
			"width": self.width,
			"height": self.height,
		}


class CapturedAudio:
	"""Container for an encoded audio file ready for multimodal audio models."""

	def __init__(
		self,
		data: bytes,
		mimeType: str,
		audioFormat: str,
		sourceLabel: str = "",
	):
		self.data = data
		self.mimeType = mimeType
		self.audioFormat = audioFormat
		self.sourceLabel = sourceLabel

	def toBase64(self) -> str:
		return base64.b64encode(self.data).decode("ascii")

	def toAttachmentDict(self) -> dict:
		return {
			"mimeType": self.mimeType,
			"format": self.audioFormat,
			"data": self.toBase64(),
			"sourceLabel": self.sourceLabel,
		}


def _mimeAndFormatForAudio(ext: str) -> Tuple[str, str]:
	ext = ext.lower()
	mapping = {
		".mp3": ("audio/mpeg", "mp3"),
		".wav": ("audio/wav", "wav"),
		".ogg": ("audio/ogg", "ogg"),
		".opus": ("audio/ogg", "ogg"),
		".m4a": ("audio/mp4", "m4a"),
		".flac": ("audio/flac", "flac"),
		".aac": ("audio/aac", "aac"),
		".webm": ("audio/webm", "webm"),
	}
	return mapping.get(ext, ("audio/mpeg", "mp3"))


def _mimeForExtension(ext: str) -> str:
	ext = ext.lower()
	if ext in (".jpg", ".jpeg", ".jfif"):
		return "image/jpeg"
	if ext == ".webp":
		return "image/webp"
	if ext == ".gif":
		return "image/gif"
	if ext == ".bmp":
		return "image/bmp"
	if ext in (".tif", ".tiff"):
		return "image/tiff"
	return "image/png"


def _getGraphicRoles() -> set:
	if controlTypes is None:
		return set()
	roleEnum = getattr(controlTypes, "Role", None)
	names = ("GRAPHIC", "CANVAS", "FIGURE", "DIAGRAM", "IMAGE", "ANIMATION")
	roles = set()
	for name in names:
		if roleEnum is not None and hasattr(roleEnum, name):
			roles.add(getattr(roleEnum, name))
		legacy = "ROLE_" + name
		if hasattr(controlTypes, legacy):
			roles.add(getattr(controlTypes, legacy))
	return roles


def _getContainerRoles() -> set:
	if controlTypes is None:
		return set()
	roleEnum = getattr(controlTypes, "Role", None)
	names = ("LISTITEM", "GROUPING", "PANE", "SECTION", "ARTICLE", "LINK", "BUTTON", "TABLECELL", "CUSTOM")
	roles = set()
	for name in names:
		if roleEnum is not None and hasattr(roleEnum, name):
			roles.add(getattr(roleEnum, name))
		legacy = "ROLE_" + name
		if hasattr(controlTypes, legacy):
			roles.add(getattr(controlTypes, legacy))
	return roles


def _safeAttr(obj: Any, attr: str, default: Any = None) -> Any:
	try:
		return getattr(obj, attr, default)
	except Exception:
		return default


def _getAppName(obj: Any) -> str:
	appModule = _safeAttr(obj, "appModule")
	return str(_safeAttr(appModule, "appName", "") or "").lower()


def _isWhatsAppObject(obj: Any) -> bool:
	appName = _getAppName(obj)
	if "whatsapp" in appName:
		return True
	# WhatsApp Web in Chrome/Edge/Firefox or WebView2 host.
	try:
		fg = api.getForegroundObject() if api else None
		fgName = str(_safeAttr(fg, "name", "") or "").lower()
		if "whatsapp" in fgName:
			return True
	except Exception:
		pass
	return False


def _getObjectLocation(obj: Any) -> Optional[Tuple[int, int, int, int]]:
	"""Extract a validated ``(left, top, width, height)`` screen tuple."""
	loc = _safeAttr(obj, "location")
	if not loc:
		return None
	try:
		left, top, width, height = int(loc[0]), int(loc[1]), int(loc[2]), int(loc[3])
	except Exception:
		try:
			left = int(loc.left)
			top = int(loc.top)
			width = int(loc.width)
			height = int(loc.height)
		except Exception:
			return None
	if width < MIN_CAPTURE_DIMENSION or height < MIN_CAPTURE_DIMENSION:
		return None
	return (left, top, width, height)


def _isGraphicObject(obj: Any) -> bool:
	"""Return ``True`` when ``obj`` directly represents a graphic or image."""
	role = _safeAttr(obj, "role")
	if role is not None and role in _getGraphicRoles():
		return True
	# Check HTML / web tags exposed by Gecko/Chromium/WebView2.
	ia2Attrs = _safeAttr(obj, "IA2Attributes")
	if isinstance(ia2Attrs, dict):
		tag = str(ia2Attrs.get("tag") or "").lower()
		if tag in ("img", "canvas", "svg", "picture", "figure"):
			return True
	# Check UI Automation ControlType (used by WinUI 3 WhatsApp Desktop, Photos, etc.).
	uiaElement = _safeAttr(obj, "UIAElement")
	if uiaElement is not None:
		try:
			if getattr(uiaElement, "currentControlType", None) == _UIA_IMAGE_CONTROL_TYPE:
				return True
		except Exception:
			pass
	return False


def _mediaScore(obj: Any, loc: Tuple[int, int, int, int], inWhatsApp: bool) -> int:
	"""Rank how likely a descendant object is to be the target image."""
	width, height = loc[2], loc[3]
	if width < MIN_EMBEDDED_GRAPHIC_SIZE or height < MIN_EMBEDDED_GRAPHIC_SIZE:
		return 0
	area = width * height
	isGraphic = _isGraphicObject(obj)
	if isGraphic:
		# Prefer actual media graphics strongly over arbitrary containers.
		return area + 10_000_000

	if not inWhatsApp:
		return 0

	# WhatsApp Desktop (WinUI 3 / WebView2) sometimes wraps photos and stickers
	# in Custom/Button/Group UIA nodes whose AutomationId or ClassName identifies
	# the media surface.
	hints = " ".join([
		str(_safeAttr(obj, "UIAAutomationId", "") or ""),
		str(_safeAttr(obj, "windowClassName", "") or ""),
		str(_safeAttr(obj, "name", "") or ""),
	]).lower()
	if any(word in hints for word in _MEDIA_KEYWORDS):
		if not any(chrome in hints for chrome in _CHROME_KEYWORDS):
			return area + 1_000_000
	return 0


def _findBestGraphicDescendant(
	root: Any,
	inWhatsApp: bool,
	maxDepth: int = 6,
	maxNodes: int = 80,
	timeBudget: float = 0.35,
) -> Optional[Tuple[Any, Tuple[int, int, int, int]]]:
	"""Breadth-first scan under ``root`` for the most prominent image element."""
	deadline = time.monotonic() + timeBudget
	queue: List[Tuple[Any, int]] = [(root, 0)]
	visited = 0
	bestObj = None
	bestLoc = None
	bestScore = 0

	while queue and visited < maxNodes and time.monotonic() < deadline:
		current, depth = queue.pop(0)
		if depth > 0:
			loc = _getObjectLocation(current)
			if loc is not None:
				score = _mediaScore(current, loc, inWhatsApp)
				if score > bestScore:
					bestScore = score
					bestObj = current
					bestLoc = loc
		if depth >= maxDepth:
			continue
		try:
			children = _safeAttr(current, "children") or []
		except Exception:
			children = []
		for child in children:
			visited += 1
			if visited > maxNodes or time.monotonic() >= deadline:
				break
			queue.append((child, depth + 1))

	if bestObj is not None and bestLoc is not None:
		return (bestObj, bestLoc)
	return None


def _isSmallChromeControl(obj: Any, loc: Tuple[int, int, int, int]) -> bool:
	"""Detect small toolbar buttons (e.g. Close/Download in a photo viewer)."""
	width, height = loc[2], loc[3]
	if width > 140 or height > 100:
		return False
	name = str(_safeAttr(obj, "name", "") or "").lower()
	if any(word in name for word in _CHROME_KEYWORDS):
		return True
	return False


def _tryGetFocusedFilePath(focus: Any, allowedExtensions: frozenset) -> Optional[str]:
	"""Return a local file path matching ``allowedExtensions`` if focused in Explorer/Desktop."""
	for attr in ("value", "name"):
		candidate = str(_safeAttr(focus, attr, "") or "").strip().strip('"')
		if candidate and os.path.isfile(candidate):
			_, ext = os.path.splitext(candidate)
			if ext.lower() in allowedExtensions:
				return candidate

	appName = _getAppName(focus)
	if appName != "explorer":
		return None

	fg = api.getForegroundObject() if api else None
	fgHwnd = _safeAttr(fg, "windowHandle")
	focusName = str(_safeAttr(focus, "name", "") or "").strip()

	try:
		import comtypes.client

		shell = comtypes.client.CreateObject("Shell.Application")
		windows = shell.Windows()
		for idx in range(windows.Count):
			win = windows.Item(idx)
			if not win:
				continue
			if fgHwnd and getattr(win, "HWND", None) != fgHwnd:
				continue
			doc = getattr(win, "Document", None)
			if not doc:
				continue
			focusedItem = getattr(doc, "FocusedItem", None)
			path = getattr(focusedItem, "Path", "") if focusedItem else ""
			if path and os.path.isfile(path):
				_, ext = os.path.splitext(path)
				if ext.lower() in allowedExtensions:
					return path
			selected = doc.SelectedItems()
			if selected and selected.Count == 1:
				selPath = getattr(selected.Item(0), "Path", "")
				if selPath and os.path.isfile(selPath):
					_, ext = os.path.splitext(selPath)
					if ext.lower() in allowedExtensions:
						return selPath
	except Exception:
		log.debugWarning("AI Assistant: Shell.Application lookup failed", exc_info=True)

	if focusName:
		for folder in (
			os.path.join(os.path.expanduser("~"), "Desktop"),
			os.path.join(os.environ.get("PUBLIC", r"C:\Users\Public"), "Desktop"),
		):
			if not os.path.isdir(folder):
				continue
			direct = os.path.join(folder, focusName)
			if os.path.isfile(direct):
				_, ext = os.path.splitext(direct)
				if ext.lower() in allowedExtensions:
					return direct
			for ext in allowedExtensions:
				withExt = direct + ext
				if os.path.isfile(withExt):
					return withExt
	return None


def _tryGetFocusedImageFilePath(focus: Any) -> Optional[str]:
	"""Return a local image file path if focus is on an image file in Explorer."""
	return _tryGetFocusedFilePath(focus, IMAGE_EXTENSIONS)


def _tryGetFocusedAudioFilePath(focus: Any) -> Optional[str]:
	"""Return a local audio file path if focus is on an audio file in Explorer."""
	return _tryGetFocusedFilePath(focus, AUDIO_EXTENSIONS)


def _getBrowseModeObject(focus: Any) -> Optional[Any]:
	"""Return the NVDAObject at the browse-mode virtual caret, if active."""
	ti = _safeAttr(focus, "treeInterceptor")
	if ti is None or _safeAttr(ti, "passThrough", True):
		return None
	current = _safeAttr(ti, "currentNVDAObject")
	if current is not None:
		return current
	if textInfos is not None:
		try:
			info = ti.makeTextInfo(textInfos.POSITION_CARET)
			return _safeAttr(info, "NVDAObjectAtStart")
		except Exception:
			pass
	return None


def _selectTargetObjectAndRect() -> Tuple[Optional[Any], Optional[Tuple[int, int, int, int]], str]:
	"""Find the best screen rectangle and label for the focused image."""
	if api is None:
		return (None, None, "")

	focus = api.getFocusObject()
	navigator = api.getNavigatorObject()
	browseObj = _getBrowseModeObject(focus) if focus is not None else None
	inWhatsApp = _isWhatsAppObject(focus) or _isWhatsAppObject(navigator)

	# Build ordered candidate list:
	# - If the user explicitly moved the navigator object to a graphic, honor it.
	# - If in browse mode (browsers / WhatsApp Web), prefer the virtual caret object.
	# - Otherwise use focus, then navigator as fallback.
	candidates: List[Any] = []
	if navigator is not None and navigator != focus and _isGraphicObject(navigator):
		candidates.append(navigator)
	if browseObj is not None:
		candidates.append(browseObj)
	if focus is not None and focus not in candidates:
		candidates.append(focus)
	if navigator is not None and navigator not in candidates:
		candidates.append(navigator)

	for obj in candidates:
		loc = _getObjectLocation(obj)
		label = str(_safeAttr(obj, "name", "") or "").strip()

		# 1. Direct graphic element.
		if _isGraphicObject(obj) and loc is not None:
			return (obj, loc, label or "focused image")

		# 2. Container holding a prominent embedded graphic (e.g., WhatsApp photo
		# message bubble, link wrapping an <img>, media card).
		embedded = _findBestGraphicDescendant(obj, inWhatsApp=inWhatsApp)
		if embedded is not None:
			embObj, embLoc = embedded
			embLabel = str(_safeAttr(embObj, "name", "") or label or "").strip()
			return (embObj, embLoc, embLabel or "focused image")

		# 3. Lightbox / photo viewer toolbar button: if focus is on a tiny
		# "Close" or "Download" button inside WhatsApp media viewer or Windows
		# Photos, look for the large displayed graphic in the foreground window.
		appName = _getAppName(obj)
		if (inWhatsApp or "photos" in appName) and loc is not None and _isSmallChromeControl(obj, loc):
			fg = api.getForegroundObject()
			if fg is not None and fg != obj:
				fgMedia = _findBestGraphicDescendant(fg, inWhatsApp=inWhatsApp, maxDepth=5, maxNodes=60)
				if fgMedia is not None:
					fgObj, fgLoc = fgMedia
					if fgLoc[2] >= 160 and fgLoc[3] >= 160:
						return (fgObj, fgLoc, str(_safeAttr(fgObj, "name", "") or "displayed image"))

		# 4. Focused element itself has a usable visual bounding box (e.g.,
		# WhatsApp WebView2 media bubble or custom canvas control).
		if loc is not None:
			return (obj, loc, label or "focused item")

	return (None, None, "")


def _getVirtualScreenBounds() -> Optional[Tuple[int, int, int, int]]:
	"""Return ``(vx, vy, vw, vh)`` for the Windows virtual desktop."""
	try:
		user32 = ctypes.windll.user32
		vx = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
		vy = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
		vw = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
		vh = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
		if vw > 0 and vh > 0:
			return (vx, vy, vw, vh)
	except Exception:
		pass
	return None


def _getActiveMonitorBounds(hwnd: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
	"""Return ``(left, top, width, height)`` for the active monitor.

	On multi-monitor setups, capturing the active monitor keeps UI text sharp
	rather than stretching across multiple screens. Falls back to the primary
	display or full virtual desktop if monitor info is unavailable.
	"""
	try:
		user32 = ctypes.windll.user32
		targetHwnd = hwnd or user32.GetForegroundWindow()
		if targetHwnd:
			hMonitor = user32.MonitorFromWindow(targetHwnd, _MONITOR_DEFAULTTONEAREST)
			if hMonitor:
				info = _MonitorInfo()
				info.cbSize = ctypes.sizeof(_MonitorInfo)
				if user32.GetMonitorInfoW(hMonitor, ctypes.byref(info)):
					rc = info.rcMonitor
					w = int(rc.right - rc.left)
					h = int(rc.bottom - rc.top)
					if w >= MIN_CAPTURE_DIMENSION and h >= MIN_CAPTURE_DIMENSION:
						return (int(rc.left), int(rc.top), w, h)
		sw = int(user32.GetSystemMetrics(_SM_CXSCREEN))
		sh = int(user32.GetSystemMetrics(_SM_CYSCREEN))
		if sw >= MIN_CAPTURE_DIMENSION and sh >= MIN_CAPTURE_DIMENSION:
			return (0, 0, sw, sh)
	except Exception:
		log.debugWarning("AI Assistant: could not query active monitor bounds", exc_info=True)
	return _getVirtualScreenBounds()


def clampRectToScreen(
	rect: Tuple[int, int, int, int],
	screenBounds: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int, int, int]]:
	"""Clamp ``(left, top, width, height)`` to visible virtual screen bounds."""
	left, top, width, height = rect
	if width <= 0 or height <= 0:
		return None
	if screenBounds is None:
		screenBounds = _getVirtualScreenBounds()
	if screenBounds is None:
		return (left, top, width, height)
	vx, vy, vw, vh = screenBounds
	x1 = max(left, vx)
	y1 = max(top, vy)
	x2 = min(left + width, vx + vw)
	y2 = min(top + height, vy + vh)
	newW = x2 - x1
	newH = y2 - y1
	if newW < MIN_CAPTURE_DIMENSION or newH < MIN_CAPTURE_DIMENSION:
		return None
	return (x1, y1, newW, newH)


def encodeWxImage(image: Any, sourceLabel: str = "") -> CapturedImage:
	"""Resize if needed and encode a ``wx.Image`` into PNG (or JPEG if large)."""
	if wx is None:
		raise ImageCaptureError("wxPython is not available.")
	if not image or not image.IsOk():
		raise ImageCaptureError("The captured image is empty.")
	width = image.GetWidth()
	height = image.GetHeight()
	if width < MIN_CAPTURE_DIMENSION or height < MIN_CAPTURE_DIMENSION:
		raise ImageCaptureError("The focused item is too small to be a visible image.")

	if max(width, height) > MAX_IMAGE_DIMENSION:
		scale = MAX_IMAGE_DIMENSION / float(max(width, height))
		newW = max(1, int(round(width * scale)))
		newH = max(1, int(round(height * scale)))
		image = image.Scale(newW, newH, wx.IMAGE_QUALITY_HIGH)
		width, height = newW, newH

	pngBuf = io.BytesIO()
	if not image.SaveFile(pngBuf, wx.BITMAP_TYPE_PNG):
		raise ImageCaptureError("Could not encode the captured image.")
	pngBytes = pngBuf.getvalue()
	if not pngBytes:
		raise ImageCaptureError("The encoded image was empty.")

	if len(pngBytes) <= PNG_SOFT_LIMIT_BYTES:
		return CapturedImage(pngBytes, "image/png", sourceLabel=sourceLabel, width=width, height=height)

	jpgBuf = io.BytesIO()
	try:
		image.SetOption(wx.IMAGE_OPTION_QUALITY, 88)
	except Exception:
		pass
	if image.SaveFile(jpgBuf, wx.BITMAP_TYPE_JPEG):
		jpgBytes = jpgBuf.getvalue()
		if jpgBytes and len(jpgBytes) < len(pngBytes):
			return CapturedImage(jpgBytes, "image/jpeg", sourceLabel=sourceLabel, width=width, height=height)
	return CapturedImage(pngBytes, "image/png", sourceLabel=sourceLabel, width=width, height=height)


def loadImageFromFile(path: str) -> CapturedImage:
	"""Read and normalize a local image file for vision models."""
	if not path or not os.path.isfile(path):
		raise ImageCaptureError("The image file could not be found.")
	size = os.path.getsize(path)
	if size <= 0:
		raise ImageCaptureError("The image file is empty.")
	if size > MAX_FILE_BYTES:
		raise ImageCaptureError("The image file is larger than 25 megabytes.")

	label = os.path.basename(path)
	_, ext = os.path.splitext(path)
	mime = _mimeForExtension(ext)

	# Prefer wx.Image normalization so oversized photos, BMP, and TIFF are
	# automatically converted to compact PNG/JPEG.
	if wx is not None:
		try:
			noLog = wx.LogNull()
			try:
				img = wx.Image(path, wx.BITMAP_TYPE_ANY)
			finally:
				del noLog
			if img.IsOk():
				return encodeWxImage(img, sourceLabel=label)
		except Exception:
			log.debugWarning("AI Assistant: wx.Image could not decode file, falling back to raw bytes", exc_info=True)

	# Raw fallback for formats wx may not have a handler for (e.g. WebP).
	if mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
		with open(path, "rb") as handle:
			raw = handle.read()
		if raw:
			return CapturedImage(raw, mime, sourceLabel=label)
	raise ImageCaptureError("Could not read this image format.")


def captureScreenRect(rect: Tuple[int, int, int, int], sourceLabel: str = "") -> CapturedImage:
	"""Capture a screen rectangle using ``wx.ScreenDC`` and return a ``CapturedImage``."""
	if wx is None:
		raise ImageCaptureError("Screen capture requires wxPython.")
	clamped = clampRectToScreen(rect)
	if clamped is None:
		raise ImageCaptureError("The focused image is off screen or has no visible size.")
	left, top, width, height = clamped
	screenDC = wx.ScreenDC()
	memDC = wx.MemoryDC()
	bitmap = wx.Bitmap(width, height)
	try:
		memDC.SelectObject(bitmap)
		ok = memDC.Blit(0, 0, width, height, screenDC, left, top)
	finally:
		memDC.SelectObject(wx.NullBitmap)
	if not ok or not bitmap.IsOk():
		raise ImageCaptureError("Could not capture the screen region for the focused image.")
	return encodeWxImage(bitmap.ConvertToImage(), sourceLabel=sourceLabel)


def captureClipboardImage() -> Optional[CapturedImage]:
	"""Capture a bitmap or copied image file from the Windows clipboard."""
	if wx is None:
		return None
	clipboard = wx.TheClipboard
	if not clipboard.Open():
		return None
	try:
		if clipboard.IsSupported(wx.DataFormat(wx.DF_BITMAP)):
			bmpData = wx.BitmapDataObject()
			if clipboard.GetData(bmpData):
				bitmap = bmpData.GetBitmap()
				if bitmap and bitmap.IsOk():
					return encodeWxImage(bitmap.ConvertToImage(), sourceLabel="clipboard image")
		if clipboard.IsSupported(wx.DataFormat(wx.DF_FILENAME)):
			fileData = wx.FileDataObject()
			if clipboard.GetData(fileData):
				for path in fileData.GetFilenames():
					_, ext = os.path.splitext(path)
					if ext.lower() in IMAGE_EXTENSIONS and os.path.isfile(path):
						return loadImageFromFile(path)
	except ImageCaptureError:
		raise
	except Exception:
		log.debugWarning("AI Assistant: could not read image from clipboard", exc_info=True)
	finally:
		clipboard.Close()
	return None


def captureFocusedImage(allowClipboardFallback: bool = True) -> CapturedImage:
	"""Capture the image that currently has focus anywhere on Windows or in WhatsApp.

	Must be called on NVDA's main thread because it reads NVDA objects,
	``wx.ScreenDC`` and ``wx.TheClipboard``.
	"""
	focus = api.getFocusObject() if api else None
	if focus is not None:
		filePath = _tryGetFocusedImageFilePath(focus)
		if filePath:
			return loadImageFromFile(filePath)

	_, rect, label = _selectTargetObjectAndRect()
	if rect is not None:
		return captureScreenRect(rect, sourceLabel=label)

	if allowClipboardFallback:
		clipImage = captureClipboardImage()
		if clipImage is not None:
			return clipImage

	raise ImageCaptureError(
		"No focused image was found. Move focus to an image, a WhatsApp photo message, "
		"or an image file, then try again."
	)


def captureFullScreen() -> CapturedImage:
	"""Capture the entire active display so an AI vision model can describe the screen.

	Must be called on NVDA's main thread because it reads ``wx.ScreenDC``.
	"""
	fg = api.getForegroundObject() if api else None
	fgHwnd = _safeAttr(fg, "windowHandle")
	fgTitle = str(_safeAttr(fg, "name", "") or "").strip()
	rect = _getActiveMonitorBounds(fgHwnd)
	if rect is None:
		raise ImageCaptureError("Could not determine the screen dimensions to capture.")
	label = "full screen ({0})".format(fgTitle) if fgTitle else "full screen"
	return captureScreenRect(rect, sourceLabel=label)


def _getWindowRect(hwnd: Optional[int]) -> Optional[Tuple[int, int, int, int]]:
	"""Return ``(left, top, width, height)`` for a Win32 window handle."""
	if not hwnd:
		return None
	rect = _WinRect()
	try:
		dwmapi = ctypes.windll.dwmapi
		hr = dwmapi.DwmGetWindowAttribute(
			ctypes.c_void_p(hwnd),
			ctypes.c_ulong(_DWMWA_EXTENDED_FRAME_BOUNDS),
			ctypes.byref(rect),
			ctypes.c_ulong(ctypes.sizeof(rect)),
		)
		if hr == 0:
			w = int(rect.right - rect.left)
			h = int(rect.bottom - rect.top)
			if w >= MIN_CAPTURE_DIMENSION and h >= MIN_CAPTURE_DIMENSION:
				return (int(rect.left), int(rect.top), w, h)
	except Exception:
		pass
	try:
		user32 = ctypes.windll.user32
		if user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
			w = int(rect.right - rect.left)
			h = int(rect.bottom - rect.top)
			if w >= MIN_CAPTURE_DIMENSION and h >= MIN_CAPTURE_DIMENSION:
				return (int(rect.left), int(rect.top), w, h)
	except Exception:
		pass
	return None


def captureActiveWindow() -> CapturedImage:
	"""Capture only the foreground window without desktop or taskbar clutter."""
	fg = api.getForegroundObject() if api else None
	fgHwnd = _safeAttr(fg, "windowHandle")
	fgTitle = str(_safeAttr(fg, "name", "") or "").strip()
	if not fgHwnd:
		try:
			fgHwnd = int(ctypes.windll.user32.GetForegroundWindow())
		except Exception:
			fgHwnd = None
	rect = _getWindowRect(fgHwnd)
	if rect is None and fg is not None:
		rect = _getObjectLocation(fg)
	if rect is None:
		raise ImageCaptureError("Could not determine the active window dimensions to capture.")
	label = "active window ({0})".format(fgTitle) if fgTitle else "active window"
	return captureScreenRect(rect, sourceLabel=label)


def loadAudioFromFile(path: str) -> CapturedAudio:
	"""Read a local audio file for transcription and summarization."""
	if not path or not os.path.isfile(path):
		raise ImageCaptureError("The audio file could not be found.")
	size = os.path.getsize(path)
	if size <= 0:
		raise ImageCaptureError("The audio file is empty.")
	if size > MAX_FILE_BYTES:
		raise ImageCaptureError("The audio file is larger than 25 megabytes.")
	_, ext = os.path.splitext(path)
	if ext.lower() not in AUDIO_EXTENSIONS:
		raise ImageCaptureError("This file type is not a supported audio format.")
	mime, fmt = _mimeAndFormatForAudio(ext)
	with open(path, "rb") as handle:
		raw = handle.read()
	if not raw:
		raise ImageCaptureError("The audio file could not be read.")
	return CapturedAudio(raw, mime, fmt, sourceLabel=os.path.basename(path))


def tryCaptureFocusedAudio(allowClipboardFallback: bool = False) -> Optional[CapturedAudio]:
	"""Return a ``CapturedAudio`` if focus (or optionally clipboard) is an audio file."""
	focus = api.getFocusObject() if api else None
	if focus is not None:
		audioPath = _tryGetFocusedAudioFilePath(focus)
		if audioPath:
			return loadAudioFromFile(audioPath)
	if allowClipboardFallback and wx is not None:
		clipboard = wx.TheClipboard
		if clipboard.Open():
			try:
				if clipboard.IsSupported(wx.DataFormat(wx.DF_FILENAME)):
					fileData = wx.FileDataObject()
					if clipboard.GetData(fileData):
						for path in fileData.GetFilenames():
							_, ext = os.path.splitext(path)
							if ext.lower() in AUDIO_EXTENSIONS and os.path.isfile(path):
								return loadAudioFromFile(path)
			except Exception:
				log.debugWarning("AI Assistant: could not read audio file from clipboard", exc_info=True)
			finally:
				clipboard.Close()
	return None


def captureFocusedAudio(allowClipboardFallback: bool = True) -> CapturedAudio:
	"""Capture a focused audio file in File Explorer or clipboard, or raise."""
	audio = tryCaptureFocusedAudio(allowClipboardFallback=allowClipboardFallback)
	if audio is not None:
		return audio
	raise ImageCaptureError(
		"No audio file is focused. Focus an MP3, WAV, OGG, OPUS, M4A, or FLAC file "
		"in File Explorer (or copy one to the clipboard), then try again."
	)
