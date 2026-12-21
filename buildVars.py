# -*- coding: UTF-8 -*-

# Build customizations
# Change this file instead of sconstruct or manifest files, whenever possible.


# Since some strings in `addon_info` are translatable,
# we need to include them in the .po files.
# Gettext recognizes only strings given as parameters to the `_` function.
# To avoid initializing translations in this module we simply roll our own "fake" `_` function
# which returns whatever is given to it as an argument.
def _(arg):
	return arg


# Add-on information variables
addon_info = {
	# add-on Name/identifier, internal for NVDA
	"addon_name": "GeniusAssistant",
	# Add-on summary, usually the user visible name of the addon.
	# Translators: Summary for this add-on
	# to be shown on installation and add-on information found in Add-ons Manager.
	"addon_summary": _("Genius AI Assistant"),
	# Add-on description
	# Translators: Long description to be shown for this add-on on add-on information from add-ons manager
	"addon_description": _(
		"""Send selected text, focused images (anywhere on Windows or inside WhatsApp), the entire screen,
active windows, or audio files to OpenAI, ChatGPT plan, Anthropic, xAI, Google Gemini, Google Antigravity
plan, Cohere or OpenRouter. Features live streaming speech, quick OCR, screen change comparison, prompt
presets, separate vision model selection, session history, follow-up questions and transcript export."""
	),
	# version
	"addon_version": "29.0.0",
	# Author(s)
	"addon_author": "Emmanuel Asamoah <emmanuelasamoah179@gmail.com>",
	# URL for the add-on documentation support
	"addon_url": "https://github.com/jasonpython50/aiassistant",
	# URL for the add-on repository where the source code can be found
	"addon_sourceURL": "https://github.com/jasonpython50/aiassistant",
	# Documentation file name
	"addon_docFileName": "readme.html",
	# Minimum NVDA version supported (e.g. "2018.3.0", minor version is optional)
	"addon_minimumNVDAVersion": "2024.4.1",
	# Last NVDA version supported/tested
	# (e.g. "2018.4.0", ideally more recent than minimum version)
	"addon_lastTestedNVDAVersion": "2026.2",
	# Add-on update channel (default is None, denoting stable releases,
	# and for development releases, use "dev".)
	# Do not change unless you know what you are doing!
	"addon_updateChannel": None,
	# Add-on license such as GPL 2
	"addon_license": "GPL 2",
	# URL for the license document the ad-on is licensed under
	"addon_licenseURL": "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
}

# Define the python files that are the sources of your add-on.
# You can either list every file (using ""/"" as a path separator),
# or use glob expressions.
# For example to include all files with a ".py" extension from the "globalPlugins" dir of your add-on
# the list can be written as follows:
# pythonSources = [os.path.join("addon", "globalPlugins", "*.py")]
# For more information on SCons Glob expressions please take a look at:
# https://scons.org/doc/production/HTML/scons-user/apd.html
pythonSources = ["addon/globalPlugins/geniusAssistant/*.py"]

# Files that contain strings for translation. Usually your python sources
i18nSources = pythonSources + ["buildVars.py"]

# Files that will be ignored and not be included in your add-on
# Paths are relative to your addon directory and must be included in that directory
excludedFiles = []

# Base language for the NVDA add-on
# If your add-on is written in a language other than english, modify this variable.
# For example, set baseLanguage to "es" if your add-on is primarily written in spanish.
baseLanguage = "en"

# Markdown extensions for add-on documentation
# Most add-ons do not require additional Markdown extensions.
# If you need to add support for tables or other advanced formatting, add the extensions here.
# Refer to the Python Markdown documentation for what is supported:
# https://python-markdown.github.io/extensions/
# "tables" is required by the keyboard command tables in readme.md.
markdownExtensions = ["markdown.extensions.tables"]

# Custom braille translation tables
# If your add-on provides libLouis braille tables, list them here by adding entries for each table.
# Each entry should be a dictionary with the following keys:
# fileName: the file name of the table
# displayName: the localized name of the table, presented to users
# contracted: bool, True if the table is contracted, False if uncontracted
# output: bool, True if the table can be used for output, False otherwise
# input: bool, True if the table can be used for input, False otherwise
brailleTables = {}

# Custom speech symbol dictionaries
# If your add-on includes speech symbol dictionaries, list them here by adding entries for each dictionary.
# Each entry should be a dictionary with the following keys:
# fileName: the file name of the dictionary
# displayName: the localized name of the dictionary, presented to users
# mandatory: bool, True if the dictionary is mandatory, False otherwise
symbolDictionaries = {}
