"""Sphinx configuration for the Needle documentation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "doc_scripts"))

project = "从零构建深度学习框架"
author = "Pin Fang"
copyright = "2026, Pin Fang"
language = "zh_CN"

extensions = ["myst_parser", "sphinx.ext.mathjax", "lark_callouts"]
myst_enable_extensions = ["amsmath", "colon_fence", "deflist", "dollarmath", "tasklist"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]
templates_path = ["_templates"]

html_theme = "sphinx_rtd_theme"
html_title = project
html_baseurl = "https://fangpin.github.io/dl-framework/"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 3,
    "style_external_links": True,
}
html_show_sphinx = False
html_show_sourcelink = False
