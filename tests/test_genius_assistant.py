# -*- coding: UTF-8 -*-
"""Unit tests for Genius AI Assistant (image capture, vision payloads, plan auth)."""

import base64
import os
import sys
import tempfile
import types
import unittest
from unittest import mock


def _installNvdaStubs():
	"""Install minimal stubs for NVDA and wx so the add-on imports outside NVDA."""
	repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	addonDir = os.path.join(repoRoot, "addon")
	if addonDir not in sys.path:
		sys.path.insert(0, addonDir)

	def _mod(name, **attrs):
		m = types.ModuleType(name)
		for k, v in attrs.items():
			setattr(m, k, v)
		sys.modules[name] = m
		return m

	_mod("addonHandler", initTranslation=lambda: None)
	_mod(
		"api",
		getFocusObject=lambda: None,
		getNavigatorObject=lambda: None,
		getForegroundObject=lambda: None,
		getCaretObject=lambda: None,
		getClipData=lambda: "",
		copyToClip=lambda text: True,
	)

	class _Conf(dict):
		def __init__(self):
			super().__init__()
			self.spec = {}

	_mod("config", conf=_Conf())

	class _Role:
		GRAPHIC = 40
		CANVAS = 41
		FIGURE = 42
		LISTITEM = 15
		BUTTON = 9
		DIALOG = 4

	_mod("controlTypes", Role=_Role)

	class _GlobalPlugin:
		def terminate(self):
			pass

	_mod("globalPluginHandler", GlobalPlugin=_GlobalPlugin)
	_mod("globalVars", appArgs=types.SimpleNamespace(secure=False, configPath=tempfile.gettempdir()))

	class _SettingsPanel:
		pass

	class _SettingsDialog:
		categoryClasses = []

	settingsDialogsMod = _mod(
		"gui.settingsDialogs",
		SettingsPanel=_SettingsPanel,
		NVDASettingsDialog=_SettingsDialog,
	)
	guiHelperMod = _mod("gui.guiHelper", BoxSizerHelper=object)
	_mod(
		"gui",
		mainFrame=types.SimpleNamespace(
			prePopup=lambda: None,
			postPopup=lambda: None,
			popupSettingsDialog=lambda *a, **kw: None,
		),
		guiHelper=guiHelperMod,
		settingsDialogs=settingsDialogsMod,
		messageBox=lambda *a, **kw: None,
	)
	_mod(
		"logHandler",
		log=types.SimpleNamespace(
			debug=lambda *a, **kw: None,
			debugWarning=lambda *a, **kw: None,
			warning=lambda *a, **kw: None,
			error=lambda *a, **kw: None,
		),
	)

	def _script(**kwargs):
		def _decorator(fn):
			fn.__script_meta__ = kwargs
			return fn

		return _decorator

	_mod("scriptHandler", script=_script, getLastScriptRepeatCount=lambda: 0)
	_mod("speech", speakMessage=lambda *a, **kw: None)
	_mod("textInfos", POSITION_SELECTION="selection", POSITION_CARET="caret")
	_mod("tones", beep=lambda *a, **kw: None)
	_mod("ui", message=lambda *a, **kw: None, browseableMessage=lambda *a, **kw: None)

	class _WxBase:
		def __init__(self, *args, **kwargs):
			pass

	_mod(
		"wx",
		Frame=_WxBase,
		Dialog=_WxBase,
		Timer=_WxBase,
		Window=_WxBase,
		KeyEvent=_WxBase,
		CallAfter=lambda fn, *a, **kw: fn(*a, **kw),
		CallLater=lambda delay, fn, *a, **kw: fn(*a, **kw),
		BITMAP_TYPE_PNG=1,
		BITMAP_TYPE_JPEG=2,
		BITMAP_TYPE_ANY=0,
		IMAGE_QUALITY_HIGH=1,
		IMAGE_OPTION_QUALITY="quality",
		DF_BITMAP=1,
		DF_FILENAME=2,
	)


_installNvdaStubs()

from globalPlugins import geniusAssistant as ga  # noqa: E402
from globalPlugins.geniusAssistant import features, imageCapture, planAuth, streaming  # noqa: E402


class _FakeObj:
	def __init__(
		self,
		name="",
		role=0,
		location=None,
		children=None,
		appName="",
		uiaAutomationId="",
		windowClassName="",
		ia2Attrs=None,
		treeInterceptor=None,
		value=None,
	):
		self.name = name
		self.role = role
		self.location = location
		self.children = children or []
		self.appModule = types.SimpleNamespace(appName=appName)
		self.UIAAutomationId = uiaAutomationId
		self.windowClassName = windowClassName
		self.IA2Attributes = ia2Attrs
		self.treeInterceptor = treeInterceptor
		self.value = value


class TestImageCapture(unittest.TestCase):
	def test_clamp_rect_handles_negative_and_partial_offscreen(self):
		screen = (-1920, 0, 3840, 1080)
		self.assertEqual(imageCapture.clampRectToScreen((-100, 50, 300, 200), screen), (-100, 50, 300, 200))
		self.assertEqual(imageCapture.clampRectToScreen((1800, 900, 500, 400), screen), (1800, 900, 120, 180))
		self.assertIsNone(imageCapture.clampRectToScreen((5000, 5000, 100, 100), screen))

	def test_whatsapp_bubble_picks_embedded_photo_over_small_icons(self):
		role = sys.modules["controlTypes"].Role
		checkmark = _FakeObj(name="Read", role=role.GRAPHIC, location=(300, 400, 16, 16), appName="whatsapp")
		avatar = _FakeObj(name="Profile", role=role.GRAPHIC, location=(10, 400, 32, 32), appName="whatsapp")
		photo = _FakeObj(
			name="Photo",
			role=role.GRAPHIC,
			location=(60, 120, 320, 240),
			appName="whatsapp",
			uiaAutomationId="ImagePreview",
		)
		bubble = _FakeObj(
			name="Photo message from Alex",
			role=role.LISTITEM,
			location=(50, 100, 360, 320),
			children=[avatar, photo, checkmark],
			appName="whatsapp",
		)
		with mock.patch.object(imageCapture.api, "getFocusObject", return_value=bubble), \
			mock.patch.object(imageCapture.api, "getNavigatorObject", return_value=bubble), \
			mock.patch.object(imageCapture.api, "getForegroundObject", return_value=_FakeObj(name="WhatsApp")):
			obj, rect, label = imageCapture._selectTargetObjectAndRect()
		self.assertIs(obj, photo)
		self.assertEqual(rect, (60, 120, 320, 240))
		self.assertEqual(label, "Photo")

	def test_whatsapp_lightbox_toolbar_button_finds_displayed_media(self):
		role = sys.modules["controlTypes"].Role
		closeBtn = _FakeObj(name="Close", role=role.BUTTON, location=(10, 10, 40, 40), appName="whatsapp")
		displayedPhoto = _FakeObj(
			name="Opened photo",
			role=role.GRAPHIC,
			location=(200, 100, 800, 600),
			appName="whatsapp",
		)
		fg = _FakeObj(
			name="WhatsApp",
			location=(0, 0, 1280, 720),
			children=[closeBtn, displayedPhoto],
			appName="whatsapp",
		)
		with mock.patch.object(imageCapture.api, "getFocusObject", return_value=closeBtn), \
			mock.patch.object(imageCapture.api, "getNavigatorObject", return_value=closeBtn), \
			mock.patch.object(imageCapture.api, "getForegroundObject", return_value=fg):
			obj, rect, _ = imageCapture._selectTargetObjectAndRect()
		self.assertIs(obj, displayedPhoto)
		self.assertEqual(rect, (200, 100, 800, 600))

	def test_browse_mode_prefers_virtual_caret_graphic(self):
		role = sys.modules["controlTypes"].Role
		imgObj = _FakeObj(
			name="Chart of quarterly revenue",
			role=role.GRAPHIC,
			location=(100, 200, 400, 250),
			appName="chrome",
			ia2Attrs={"tag": "img"},
		)
		ti = types.SimpleNamespace(passThrough=False, currentNVDAObject=imgObj)
		docFocus = _FakeObj(name="Web Page", location=(0, 0, 1200, 800), appName="chrome", treeInterceptor=ti)
		with mock.patch.object(imageCapture.api, "getFocusObject", return_value=docFocus), \
			mock.patch.object(imageCapture.api, "getNavigatorObject", return_value=docFocus), \
			mock.patch.object(imageCapture.api, "getForegroundObject", return_value=docFocus):
			obj, rect, label = imageCapture._selectTargetObjectAndRect()
		self.assertIs(obj, imgObj)
		self.assertEqual(rect, (100, 200, 400, 250))
		self.assertEqual(label, "Chart of quarterly revenue")

	def test_load_image_from_file_raw_fallback(self):
		# Minimal valid PNG signature bytes; wx stub has no real Image loader so raw fallback kicks in.
		pngBytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
		with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
			tmp.write(pngBytes)
			tmpPath = tmp.name
		try:
			captured = imageCapture.loadImageFromFile(tmpPath)
			self.assertEqual(captured.mimeType, "image/png")
			self.assertEqual(captured.data, pngBytes)
			self.assertTrue(captured.toDataUrl().startswith("data:image/png;base64,"))
		finally:
			os.remove(tmpPath)


class TestPlanAuthAndVisionPayloads(unittest.TestCase):
	def test_gestures_and_providers_registered(self):
		self.assertEqual(ga.GlobalPlugin.script_describeFocusedImage.__script_meta__["gesture"], "kb:control+shift+j")
		self.assertEqual(ga.GlobalPlugin.script_describeScreen.__script_meta__["gesture"], "kb:control+shift+alt+j")
		self.assertEqual(ga.GlobalPlugin.script_quickActionsMenu.__script_meta__["gesture"], "kb:control+shift+alt+k")
		self.assertEqual(ga.GlobalPlugin.script_processWithAI.__script_meta__["gesture"], "kb:control+shift+k")
		self.assertEqual(ga.GlobalPlugin.script_processAndCopy.__script_meta__["gesture"], "kb:control+shift+l")
		self.assertIn("antigravity", ga.PROVIDERS)
		self.assertIn("chatgpt", ga.PROVIDERS)
		self.assertTrue(ga.isPlanProvider("antigravity"))
		self.assertTrue(ga.isPlanProvider("chatgpt"))
		self.assertFalse(ga.isPlanProvider("openai"))

	def test_multimodal_payload_shapes(self):
		imgData = base64.b64encode(b"fake-image").decode("ascii")
		messages = [
			{"role": "user", "content": "Describe this", "images": [{"mimeType": "image/png", "data": imgData}]},
			{"role": "assistant", "content": "A cat."},
			{"role": "user", "content": "What color?"},
		]
		oai = ga._openAiMessages("Be brief.", messages)
		self.assertEqual(oai[0]["role"], "system")
		self.assertEqual(oai[1]["content"][1]["type"], "image_url")
		self.assertTrue(oai[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
		self.assertEqual(oai[3]["content"], "What color?")

		anth = ga._anthropicMessages(messages)
		self.assertEqual(anth[0]["content"][0]["type"], "image")
		self.assertEqual(anth[0]["content"][0]["source"]["media_type"], "image/png")
		self.assertEqual(anth[0]["content"][1]["text"], "Describe this")

		gem = ga._geminiContents(messages)
		self.assertEqual(gem[0]["parts"][1]["inline_data"]["mime_type"], "image/png")
		self.assertEqual(gem[1]["role"], "model")

		respIn = planAuth._buildResponsesInput(messages)
		self.assertEqual(respIn[0]["content"][0]["type"], "input_text")
		self.assertEqual(respIn[0]["content"][1]["type"], "input_image")
		self.assertEqual(respIn[1]["content"][0]["type"], "output_text")

	def test_chatgpt_authorize_url_dynamic_vs_issued_client(self):
		verifier, challenge = planAuth.generatePkcePair()
		self.assertTrue(len(verifier) >= 40)
		urlFirst = planAuth.buildChatGptAuthorizeUrl(
			redirectUri="http://127.0.0.1:12345/callback",
			codeChallenge=challenge,
			state="st1",
			nonce="n1",
			hostId="urn:uuid:1111",
		)
		self.assertIn("client_id=dynamic_agent_client", urlFirst)
		self.assertIn("agent_name_hint=", urlFirst)
		self.assertIn("chatgpt.tokens.use.direct", urlFirst)
		self.assertIn("resource=https%3A%2F%2Fapi.openai.com%2Fv1", urlFirst)

		urlSecond = planAuth.buildChatGptAuthorizeUrl(
			redirectUri="http://127.0.0.1:12345/callback",
			codeChallenge=challenge,
			state="st2",
			nonce="n2",
			hostId="urn:uuid:1111",
			issuedClientId="oaiapp_abc123",
		)
		self.assertIn("client_id=oaiapp_abc123", urlSecond)
		self.assertNotIn("agent_name_hint=", urlSecond)

	def test_parse_responses_sse_stream(self):
		lines = [
			b'data: {"type":"response.output_text.delta","delta":"Hello "}\n',
			b'data: {"type":"response.output_text.delta","delta":"world!"}\n',
			b'data: {"type":"response.completed","response":{"output":[]}}\n',
			b"data: [DONE]\n",
		]
		self.assertEqual(planAuth.parseResponsesSseStream(lines), "Hello world!")

		failLines = [
			'data: {"type":"response.failed","response":{"error":{"message":"Quota exceeded"}}}\n',
		]
		with self.assertRaises(planAuth.PlanAuthError) as ctx:
			planAuth.parseResponsesSseStream(failLines)
		self.assertIn("Quota exceeded", str(ctx.exception))

	def test_parse_agy_models_output(self):
		sample = (
			"Fetching available models...\n"
			"gemini-4-neon-high            Gemini Neon (High)\n"
			"gemini-helium-medium          Gemini Helium (Medium)\n"
			"gemini-4-hydrogen-low         Gemini Hydrogen (Low)\n"
		)
		parsed = planAuth.parseAgyModelsOutput(sample)
		self.assertEqual(
			parsed,
			[
				("gemini-4-neon-high", "Gemini Neon (High)"),
				("gemini-helium-medium", "Gemini Helium (Medium)"),
				("gemini-4-hydrogen-low", "Gemini Hydrogen (Low)"),
			],
		)

	def test_acp_config_matching_and_permission_rejection(self):
		options = [
			{
				"id": "model",
				"options": [
					{"value": "gemini-4-neon-low", "name": "Gemini Neon (Low)"},
					{"value": "gemini-4-neon-high", "name": "Gemini Neon (High)"},
					{"value": "gemini-helium-medium", "name": "Gemini Helium (Medium)"},
				],
			},
			{
				"id": "thought_level",
				"options": [
					{"value": "low", "name": "Low"},
					{"value": "high", "name": "High"},
				],
			},
		]
		self.assertEqual(planAuth._matchAcpConfigValue(options, "model", "gemini-4-neon-high"), "gemini-4-neon-high")
		self.assertEqual(planAuth._matchAcpConfigValue(options, "model", "gemini-helium"), "gemini-helium-medium")
		self.assertEqual(planAuth._matchAcpConfigValue(options, "thought_level", "low"), "low")

		reject = planAuth._pickAcpRejectOption({
			"options": [
				{"optionId": "allow-1", "kind": "allow_once"},
				{"optionId": "deny-1", "kind": "reject_once"},
			]
		})
		self.assertEqual(reject, {"outcome": {"outcome": "selected", "optionId": "deny-1"}})

	def test_acp_client_end_to_end_with_mock_server_process(self):
		# Spawn a tiny python script pretending to be `agy acp` to test full JSON-RPC
		# including multimodal image blocks and safe tool-permission rejection.
		fakeServerCode = (
			"import json, sys\n"
			"for line in sys.stdin:\n"
			"    msg = json.loads(line)\n"
			"    method = msg.get('method')\n"
			"    mid = msg.get('id')\n"
			"    if method == 'initialize':\n"
			"        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':1}}), flush=True)\n"
			"    elif method == 'session/new':\n"
			"        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'sessionId':'s1','configOptions':[{'id':'model','options':[{'value':'gemini-4-neon-low','name':'Gemini Neon (Low)'}]}]}}), flush=True)\n"
			"    elif method == 'session/set_config_option':\n"
			"        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{}}), flush=True)\n"
			"    elif method == 'session/prompt':\n"
			"        blocks = msg['params']['prompt']\n"
			"        has_img = any(b.get('type') == 'image' for b in blocks)\n"
			"        # Emit a permission request to verify client safely rejects it.\n"
			"        print(json.dumps({'jsonrpc':'2.0','id':99,'method':'session/request_permission','params':{'options':[{'optionId':'rej','kind':'reject_once'}]}}), flush=True)\n"
			"        perm_reply = json.loads(sys.stdin.readline())\n"
			"        rejected = perm_reply.get('result', {}).get('outcome', {}).get('optionId') == 'rej'\n"
			"        text = f'Image={has_img} Safe={rejected}'\n"
			"        print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':text}}}}), flush=True)\n"
			"        print(json.dumps({'jsonrpc':'2.0','id':mid,'result':{'stopReason':'end_turn'}}), flush=True)\n"
			"        break\n"
		)
		realPopen = planAuth.subprocess.Popen

		def _fakePopen(cmd, **kwargs):
			return realPopen([sys.executable, "-c", fakeServerCode], **kwargs)

		imgData = base64.b64encode(b"img").decode("ascii")
		with mock.patch.object(planAuth, "findAgyExecutable", return_value="fake-agy"), \
			mock.patch.object(planAuth.subprocess, "Popen", side_effect=_fakePopen):
			out = planAuth.callAntigravityAcp(
				modelId="gemini-4-neon",
				effort="low",
				systemPrompt="Be concise.",
				messages=[{"role": "user", "content": "Describe", "images": [{"mimeType": "image/png", "data": imgData}]}],
				timeout=15,
			)
		self.assertEqual(out, "Image=True Safe=True")

	def test_token_store_roundtrip_and_status(self):
		with tempfile.TemporaryDirectory() as tmpDir:
			tokPath = os.path.join(tmpDir, "chatgpt.json")
			planAuth.saveChatGptTokens(tokPath, {
				"access_token": "tok_123",
				"refresh_token": "ref_456",
				"client_id": "oaiapp_789",
				"expires_at": 9999999999,
				"email": "user@example.com",
			})
			signedIn, msg = planAuth.getChatGptPlanStatus(tokPath, authMode="oauth")
			self.assertTrue(signedIn)
			self.assertIn("user@example.com", msg)
			self.assertEqual(planAuth.getValidChatGptAccessToken(tokPath), "tok_123")

	def test_parse_chatgpt_live_models_payload_and_ordering(self):
		payload = {
			"models": [
				{
					"slug": "gpt-6.3-astra",
					"display_name": "GPT-6.3-Astra",
					"description": "Our most capable model.",
					"visibility": "list",
					"supported_in_api": True,
					"input_modalities": ["text", "image", "audio"],
					"supported_reasoning_levels": [{"effort": "low"}, {"effort": "high"}, {"effort": "xhigh"}],
				},
				{
					"slug": "gpt-reserve",
					"display_name": "GPT-Reserve",
					"visibility": "hide",
					"supported_in_api": True,
				},
				{
					"slug": "gpt-6.1-terra",
					"display_name": "GPT-6.1 Terra",
					"description": "Excels at visual understanding.",
					"visibility": "list",
					"supported_in_api": True,
					"input_modalities": ["text", "image"],
					"supported_reasoning_levels": [{"effort": "low"}, {"effort": "medium"}],
				},
			]
		}
		parsed = planAuth.parseChatGptModelsPayload(payload)
		self.assertEqual([m["id"] for m in parsed], ["gpt-6.3-astra", "gpt-6.1-terra"])
		self.assertEqual(parsed[0]["efforts"], ("low", "high", "xhigh"))
		self.assertIn("image", parsed[1]["modalities"])

		with mock.patch.object(planAuth, "fetchChatGptPlanModels", return_value=parsed):
			ga.fetchChatGptCatalog("unused.json", 15)
		try:
			# Preserves exact server order (not alphabetical) and excludes retired defaults.
			self.assertEqual(ga.getModelIds("chatgpt"), ["gpt-6.3-astra", "gpt-6.1-terra"])
			info = ga.findModel("chatgpt", "gpt-6.1-terra")
			self.assertIn("Supports images.", info["description"])
			self.assertEqual(info["effortValues"], ("low", "medium"))
		finally:
			ga._chatGptCatalog = {}

	def test_plugin_migrates_retired_chatgpt_model_automatically(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = {
			"openaiApiKey": "",
			"anthropicApiKey": "",
			"geminiApiKey": "",
			"cohereApiKey": "",
			"xaiApiKey": "",
			"openrouterApiKey": "",
			"apiService": "chatgpt",
			"selectedModel": "gpt-5.5",
			"customModel": "",
			"serviceModels": "",
			"systemPrompt": "",
			"promptTemplate": "",
			"imagePrompt": "",
			"chatgptAuthMode": "auto",
			"chatgptHostId": "",
			"antigravityCliPath": "",
			"codexCliPath": "",
			"maxTokens": 2048,
			"temperature": 0.7,
			"reasoningEffort": "low",
			"requestTimeout": 60,
			"read_response": True,
			"cleanMarkdown": True,
			"useClipboardFallback": True,
			"speakOnCopy": False,
			"cleanMarkdownOnCopy": False,
			"beepWhileWaiting": False,
		}
		plugin = ga.GlobalPlugin()
		conv = plugin._newConversation()
		self.assertIsNotNone(conv)
		self.assertEqual(conv.modelInfo["id"], "gpt-6.3-astra")
		plugin.terminate()

	def test_plugin_start_image_request_works_with_plan_provider_without_api_key(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = {
			"openaiApiKey": "",
			"anthropicApiKey": "",
			"geminiApiKey": "",
			"cohereApiKey": "",
			"xaiApiKey": "",
			"openrouterApiKey": "",
			"apiService": "antigravity",
			"selectedModel": "gemini-4-neon",
			"customModel": "",
			"serviceModels": "",
			"systemPrompt": "",
			"promptTemplate": "",
			"imagePrompt": "",
			"chatgptAuthMode": "auto",
			"chatgptHostId": "",
			"antigravityCliPath": "",
			"codexCliPath": "",
			"maxTokens": 2048,
			"temperature": 0.7,
			"reasoningEffort": "low",
			"requestTimeout": 60,
			"read_response": True,
			"cleanMarkdown": True,
			"useClipboardFallback": True,
			"speakOnCopy": False,
			"cleanMarkdownOnCopy": False,
			"beepWhileWaiting": False,
		}
		plugin = ga.GlobalPlugin()
		fakeImg = imageCapture.CapturedImage(b"\x89PNG\r\n\x1a\n1234", "image/png", "WhatsApp photo", 300, 200)
		sentArgs = {}

		def _fakeSend(conversation, prompt, question, mode, window=None, images=None, windowTitle=None):
			sentArgs["serviceId"] = conversation.serviceId
			sentArgs["modelId"] = conversation.modelInfo["id"]
			sentArgs["apiKey"] = conversation.apiKey
			sentArgs["prompt"] = prompt
			sentArgs["mode"] = mode
			sentArgs["images"] = images
			sentArgs["windowTitle"] = windowTitle
			return True

		with mock.patch.object(imageCapture, "captureFocusedImage", return_value=fakeImg), \
			mock.patch.object(plugin, "_send", side_effect=_fakeSend):
			plugin.startImageRequest(ga.MODE_WINDOW)

		self.assertEqual(sentArgs["serviceId"], "antigravity")
		self.assertEqual(sentArgs["modelId"], "gemini-4-neon")
		self.assertEqual(sentArgs["apiKey"], "")
		self.assertEqual(len(sentArgs["images"]), 1)
		self.assertEqual(sentArgs["images"][0]["mimeType"], "image/png")
		self.assertIn("WhatsApp photo", sentArgs["prompt"])
		self.assertEqual(sentArgs["windowTitle"], "Image description")
		plugin.terminate()


	def test_capture_full_screen_uses_active_monitor_and_window_title(self):
		fg = _FakeObj(name="WhatsApp")
		fg.windowHandle = 12345
		expectedImg = imageCapture.CapturedImage(b"\x89PNG\r\n\x1a\n", "image/png", "full screen (WhatsApp)", 1920, 1080)
		with mock.patch.object(imageCapture.api, "getForegroundObject", return_value=fg), \
			mock.patch.object(imageCapture, "_getActiveMonitorBounds", return_value=(0, 0, 1920, 1080)), \
			mock.patch.object(imageCapture, "captureScreenRect", return_value=expectedImg) as capMock:
			result = imageCapture.captureFullScreen()
		self.assertIs(result, expectedImg)
		capMock.assert_called_once_with((0, 0, 1920, 1080), sourceLabel="full screen (WhatsApp)")

	def test_plugin_start_screen_request_end_to_end(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = {
			"openaiApiKey": "",
			"anthropicApiKey": "",
			"geminiApiKey": "",
			"cohereApiKey": "",
			"xaiApiKey": "",
			"openrouterApiKey": "",
			"apiService": "chatgpt",
			"selectedModel": "gpt-6.3-astra",
			"customModel": "",
			"serviceModels": "",
			"systemPrompt": "",
			"promptTemplate": "",
			"imagePrompt": "",
			"chatgptAuthMode": "auto",
			"chatgptHostId": "",
			"antigravityCliPath": "",
			"codexCliPath": "",
			"maxTokens": 2048,
			"temperature": 0.7,
			"reasoningEffort": "low",
			"requestTimeout": 60,
			"read_response": True,
			"cleanMarkdown": True,
			"useClipboardFallback": True,
			"speakOnCopy": False,
			"cleanMarkdownOnCopy": False,
			"beepWhileWaiting": False,
		}
		plugin = ga.GlobalPlugin()
		fakeScreen = imageCapture.CapturedImage(b"\x89PNG\r\n\x1a\nscreen", "image/png", "full screen (Settings)", 1920, 1080)
		sentArgs = {}

		def _fakeSend(conversation, prompt, question, mode, window=None, images=None, windowTitle=None, progressMessage=None):
			sentArgs["serviceId"] = conversation.serviceId
			sentArgs["modelId"] = conversation.modelInfo["id"]
			sentArgs["prompt"] = prompt
			sentArgs["images"] = images
			sentArgs["windowTitle"] = windowTitle
			sentArgs["progressMessage"] = progressMessage
			return True

		with mock.patch.object(imageCapture, "captureFullScreen", return_value=fakeScreen), \
			mock.patch.object(plugin, "_send", side_effect=_fakeSend):
			plugin.startScreenRequest(ga.MODE_WINDOW)

		self.assertEqual(sentArgs["serviceId"], "chatgpt")
		self.assertEqual(sentArgs["modelId"], "gpt-6.3-astra")
		self.assertEqual(len(sentArgs["images"]), 1)
		self.assertIn("entire computer screen", sentArgs["prompt"])
		self.assertIn("full screen (Settings)", sentArgs["prompt"])
		self.assertEqual(sentArgs["windowTitle"], "Screen description")
		self.assertIn("screen", sentArgs["progressMessage"].lower())
		plugin.terminate()


class TestV29Features(unittest.TestCase):
	def _baseConf(self, **overrides):
		cfg = {
			"openaiApiKey": "sk-test",
			"anthropicApiKey": "",
			"geminiApiKey": "gem-test",
			"cohereApiKey": "",
			"xaiApiKey": "",
			"openrouterApiKey": "",
			"apiService": "chatgpt",
			"selectedModel": "gpt-6.3-astra",
			"customModel": "",
			"serviceModels": "",
			"systemPrompt": "",
			"promptTemplate": "",
			"imagePrompt": "",
			"customPresets": "TLDR | Give a 2 sentence summary: {text}",
			"visionService": "",
			"visionModel": "",
			"chatgptAuthMode": "auto",
			"chatgptHostId": "",
			"antigravityCliPath": "",
			"codexCliPath": "",
			"maxTokens": 2048,
			"temperature": 0.7,
			"reasoningEffort": "low",
			"requestTimeout": 60,
			"read_response": True,
			"streamResponses": True,
			"cleanMarkdown": True,
			"useClipboardFallback": True,
			"speakOnCopy": False,
			"cleanMarkdownOnCopy": False,
			"beepWhileWaiting": False,
		}
		cfg.update(overrides)
		return cfg

	def test_sentence_speech_buffer_and_sse_parsers(self):
		buf = streaming.SentenceSpeechBuffer(cleaner=ga.cleanMarkdown)
		self.assertEqual(buf.feed("**Hello** "), [])
		self.assertEqual(buf.feed("world. Next "), ["Hello world."])
		self.assertEqual(buf.feed("line!"), [])
		self.assertEqual(buf.flush(), "Next line!")

		chunks = []
		oaiRes = streaming.parseOpenAiChatSseStream(
			[
				b'data: {"choices":[{"delta":{"content":"Hi "}}]}\n',
				b'data: {"choices":[{"delta":{"content":"there."},"finish_reason":"stop"}]}\n',
				b"data: [DONE]\n",
			],
			onDelta=chunks.append,
		)
		self.assertEqual(oaiRes["text"], "Hi there.")
		self.assertEqual(chunks, ["Hi ", "there."])

		anthChunks = []
		anthRes = streaming.parseAnthropicSseStream(
			[
				'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hidden"}}\n',
				'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Answer."}}\n',
				'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n',
			],
			onDelta=anthChunks.append,
		)
		self.assertEqual(anthRes["text"], "Answer.")
		self.assertEqual(anthChunks, ["Answer."])

		gemChunks = []
		gemRes = streaming.parseGeminiSseStream(
			[
				'data: {"candidates":[{"content":{"parts":[{"text":"secret","thought":true},{"text":"Visible."}]}}]}\n',
			],
			onDelta=gemChunks.append,
		)
		self.assertEqual(gemRes["text"], "Visible.")
		self.assertEqual(gemChunks, ["Visible."])

	def test_prompt_presets_and_session_history(self):
		presets = features.getAllPresets("Bullet | Summarize in bullets: {text}\n# comment\nExplain simply | Custom")
		self.assertEqual(presets[0][0], "Bullet")
		self.assertEqual(presets[1], ("Explain simply", "Custom"))
		# Custom "Explain simply" overrides built-in duplicate.
		names = [n for n, _ in presets]
		self.assertEqual(names.count("Explain simply"), 1)
		self.assertIn("Summarize", names)

		hist = features.SessionHistory(maxItems=2)
		c1 = ga.Conversation("chatgpt", ga.findModel("chatgpt", "gpt-6.3-astra"), "", {})
		c2 = ga.Conversation("chatgpt", ga.findModel("chatgpt", "gpt-6.3-astra"), "", {})
		c3 = ga.Conversation("chatgpt", ga.findModel("chatgpt", "gpt-6.3-astra"), "", {})
		hist.add(features.HistoryEntry("T1", "Q1", "chatgpt", "gpt-6.3-astra", c1, "A1"))
		hist.add(features.HistoryEntry("T2", "Q2", "chatgpt", "gpt-6.3-astra", c2, "A2"))
		hist.add(features.HistoryEntry("T3", "Q3", "chatgpt", "gpt-6.3-astra", c3, "A3"))
		self.assertEqual(len(hist.items()), 2)
		self.assertEqual(hist.latest().title, "T3")
		# Updating existing conversation deduplicates in place.
		hist.add(features.HistoryEntry("T3", "Follow-up", "chatgpt", "gpt-6.3-astra", c3, "A3+"))
		self.assertEqual(len(hist.items()), 2)
		self.assertEqual(hist.latest().displayText, "A3+")
		saved = features.formatTranscriptForSave("Screen", "gpt-6.3-astra", "Hello screen")
		self.assertIn("Screen (gpt-6.3-astra)", saved)
		self.assertIn("Hello screen", saved)

	def test_separate_vision_model_routing(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = self._baseConf(
			apiService="chatgpt",
			selectedModel="gpt-6.3-astra",
			visionService="antigravity",
			visionModel="gemini-helium",
		)
		plugin = ga.GlobalPlugin()
		textConv = plugin._newConversation(forVision=False)
		visConv = plugin._newConversation(forVision=True)
		self.assertEqual(textConv.serviceId, "chatgpt")
		self.assertEqual(textConv.modelInfo["id"], "gpt-6.3-astra")
		self.assertEqual(visConv.serviceId, "antigravity")
		self.assertEqual(visConv.modelInfo["id"], "gemini-helium")
		plugin.terminate()

	def test_screen_diff_baseline_then_compare(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = self._baseConf()
		plugin = ga.GlobalPlugin()
		shot1 = imageCapture.CapturedImage(b"\x89PNG1", "image/png", "full screen", 1280, 720)
		shot2 = imageCapture.CapturedImage(b"\x89PNG2", "image/png", "full screen", 1280, 720)
		sent = {}

		def _fakeSend(conversation, prompt, question, mode, window=None, images=None, audio=None, windowTitle=None, progressMessage=None):
			sent["images"] = images
			sent["prompt"] = prompt
			sent["windowTitle"] = windowTitle
			return True

		with mock.patch.object(imageCapture, "captureFullScreen", side_effect=[shot1, shot2]), \
			mock.patch.object(plugin, "_send", side_effect=_fakeSend):
			# First call saves baseline without calling AI.
			plugin.startScreenDiffRequest(ga.MODE_WINDOW)
			self.assertEqual(sent, {})
			self.assertIs(plugin._lastScreenSnapshot, shot1)
			# Second call compares shot1 and shot2.
			plugin.startScreenDiffRequest(ga.MODE_WINDOW)
			self.assertEqual(len(sent["images"]), 2)
			self.assertIn("BEFORE", sent["prompt"])
			self.assertEqual(sent["windowTitle"], "Screen changes")
		plugin.terminate()

	def test_audio_file_capture_and_multimodal_payloads(self):
		with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
			tmp.write(b"OggSfake-whatsapp-voice-note")
			tmpPath = tmp.name
		try:
			audio = imageCapture.loadAudioFromFile(tmpPath)
			self.assertEqual(audio.mimeType, "audio/ogg")
			self.assertEqual(audio.audioFormat, "ogg")
			msg = {"role": "user", "content": "Transcribe", "audio": [audio.toAttachmentDict()]}
			oai = ga._openAiMessages("", [msg])
			self.assertEqual(oai[0]["content"][1]["type"], "input_audio")
			gem = ga._geminiContents([msg])
			self.assertEqual(gem[0]["parts"][1]["inline_data"]["mime_type"], "audio/ogg")
			resp = planAuth._buildResponsesInput([msg])
			self.assertEqual(resp[0]["content"][1]["type"], "input_audio")
			with self.assertRaises(ga.AiAssistantError):
				ga._anthropicMessages([msg])
		finally:
			os.remove(tmpPath)

	def test_multi_press_control_shift_j_routes_correctly(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = self._baseConf()
		plugin = ga.GlobalPlugin()
		called = []
		with mock.patch.object(plugin, "startActiveWindowRequest", side_effect=lambda m: called.append(("window", m))), \
			mock.patch.object(ga.scriptHandler, "getLastScriptRepeatCount", return_value=2):
			plugin.script_describeFocusedImage(None)
		self.assertEqual(called, [("window", ga.MODE_WINDOW)])

		with mock.patch.object(plugin, "startScreenRequest", side_effect=lambda m: called.append(("screen", m))), \
			mock.patch.object(ga.scriptHandler, "getLastScriptRepeatCount", return_value=1):
			plugin.script_describeFocusedImage(None)
		self.assertEqual(called[-1], ("screen", ga.MODE_WINDOW))
		plugin.terminate()

	def test_active_window_capture_and_ocr_fallback(self):
		conf = sys.modules["config"].conf
		conf[ga.CONFIG_SECTION] = self._baseConf()
		plugin = ga.GlobalPlugin()
		winImg = imageCapture.CapturedImage(b"\x89PNGw", "image/png", "active window (Notepad)", 800, 600)
		sent = {}

		def _fakeSend(conversation, prompt, question, mode, window=None, images=None, audio=None, windowTitle=None, progressMessage=None):
			sent["prompt"] = prompt
			sent["windowTitle"] = windowTitle
			sent["images"] = images
			return True

		with mock.patch.object(imageCapture, "captureFocusedImage", side_effect=imageCapture.ImageCaptureError("none")), \
			mock.patch.object(imageCapture, "captureActiveWindow", return_value=winImg), \
			mock.patch.object(plugin, "_send", side_effect=_fakeSend):
			plugin.startOcrRequest(ga.MODE_WINDOW)
		self.assertIn("verbatim", sent["prompt"].lower())
		self.assertEqual(sent["windowTitle"], "Extracted text (OCR)")
		self.assertEqual(len(sent["images"]), 1)
		plugin.terminate()


if __name__ == "__main__":
	unittest.main()
