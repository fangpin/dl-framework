#!/usr/bin/env python3
"""Check a Sphinx HTML build offline: python doc_scripts/check_docs.py BUILD_DIR.

HTTP(S) links, scripts and stylesheets are allowed without fetching them. Remote
images are errors: documentation images must not depend on a viewer's login.
Inline data resources and mailto/tel navigation are allowed. Root-relative URLs
must include this repository's GitHub Pages prefix, /dl-framework/.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ATTRIBUTES = {"a": "href", "img": "src", "script": "src", "link": "href"}
HTML_SUFFIXES = {".html", ".htm"}
PROJECT_PREFIX = "/dl-framework"


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id") is not None:
            self.anchors.add(attrs["id"])
        if tag == "a" and attrs.get("name") is not None:
            self.anchors.add(attrs["name"])
        attribute = ATTRIBUTES.get(tag)
        if attribute in attrs:
            line, column = self.getpos()
            self.links.append((tag, attrs[attribute] or "", line, column + 1))


def _decode(value):
    # unquote_plus would incorrectly turn literal '+' in paths/anchors into spaces.
    if re.search(r"%(?![0-9a-fA-F]{2})", value):
        raise ValueError("invalid percent escape")
    return unquote(value, encoding="utf-8", errors="strict")


def _inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("path escapes build directory")
    return resolved


def _load_page(path, cache):
    if path not in cache:
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        page.close()
        cache[path] = page
    return cache[path]


def _check_link(root, source, tag, url, cache):
    url = url.strip()
    if not url and tag != "a":
        raise ValueError("empty resource URL")
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme in {"http", "https"} or (not scheme and parsed.netloc):
        if not parsed.hostname:
            raise ValueError("external URL has no host")
        if tag == "img":
            raise ValueError("external image is not allowed; store it locally")
        return
    if tag == "a" and scheme in {"mailto", "tel", "ftp"}:
        return
    if tag != "a" and scheme == "data":
        return
    if scheme:
        raise ValueError(f"unsupported URL scheme: {scheme}")

    path = _decode(parsed.path)
    fragment = _decode(parsed.fragment)
    if "\x00" in path or "\\" in path:
        raise ValueError("invalid local URL path")
    if path.startswith("/"):
        if path != PROJECT_PREFIX and not path.startswith(PROJECT_PREFIX + "/"):
            raise ValueError(f"root-relative URL is outside Pages prefix {PROJECT_PREFIX}/")
        path = path[len(PROJECT_PREFIX):] or "/"
        target = root / path.lstrip("/")
    elif path:
        target = source.parent / path
    else:
        # Empty href, '?q=...' and '#...' refer to the current page.
        target = source
    target = _inside(root, target)
    if path.endswith("/") or target.is_dir():
        target = _inside(root, target / "index.html")
    if not target.is_file():
        raise ValueError(f"missing file: {target.relative_to(root).as_posix()}")
    if fragment and target.suffix.lower() in HTML_SUFFIXES:
        if fragment not in _load_page(target, cache).anchors:
            raise ValueError(
                f"missing anchor #{fragment} in {target.relative_to(root).as_posix()}"
            )


def check_docs(build_dir):
    """Return human-readable errors, with source paths relative to build_dir."""
    root = Path(build_dir).resolve()
    if not root.is_dir():
        return [f"build directory does not exist: {build_dir}"]
    sources = sorted(
        path for path in root.rglob("*")
        if path.suffix.lower() in HTML_SUFFIXES and not path.is_dir()
    )
    if not sources:
        return ["no HTML files found in build directory"]
    errors = []
    cache = {}
    for source in sources:
        relative = source.relative_to(root).as_posix()
        try:
            page = _load_page(_inside(root, source), cache)
        except (OSError, UnicodeError, ValueError, RuntimeError) as error:
            errors.append(f"{relative}: {error}")
            continue
        for tag, url, line, column in page.links:
            try:
                _check_link(root, source, tag, url, cache)
            except (OSError, UnicodeError, ValueError, RuntimeError) as error:
                errors.append(
                    f"{relative}:{line}:{column}: "
                    f"{tag}[{ATTRIBUTES[tag]}]={url!r}: {error}"
                )
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, help="Sphinx HTML output directory")
    args = parser.parse_args(argv)
    errors = check_docs(args.build_dir)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(f"Documentation link check failed: {len(errors)} error(s).", file=sys.stderr)
        return 1
    print("Documentation link check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
