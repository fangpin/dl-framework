#!/usr/bin/env python3
"""Import a Lark document into Sphinx/MyST without rewriting technical prose.

Usage: python doc_scripts/sync_lark_doc.py --doc URL [--title TITLE]
       python doc_scripts/sync_lark_doc.py --from-file export.md

--from-file skips ONLY the document fetch; all assets still require user OAuth.
Supports Feishu/Lark /file/TOKEN Markdown images (PNG/JPEG/GIF/WebP) and standalone
whiteboard blocks exported as safe, static SVG. Other images, sheets/bitables and
unsupported embeds fail closed. No HTTP client or auth command is used.
Successful fetch JSON, including comments/reference_map,
is private to the ignored .cache/lark directory; only document.content is public.
index.md, chapters/, assets/images/ are exclusively managed. Other source files
are untouched. Failed builds leave private staging files for diagnosis/recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from html.parser import HTMLParser
from urllib.parse import urlsplit
from xml.etree import ElementTree

from markdown_it import MarkdownIt
from markdown_it.rules_inline import image as image_rule
from mdit_py_plugins.amsmath import amsmath_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TITLE = "Needle 深度学习框架"
GITHUB = "https://github.com/fangpin/dl-framework"
MANAGED = ("index.md", "chapters", "assets/images")
TOC = "\n```{contents} 本页目录\n:depth: 2\n:local: true\n```\n"
WHITEBOARD_RE = re.compile(
    r'''([ \t]{0,3})<whiteboard[ \t]+token=["']([A-Za-z0-9_-]+)["'][ \t]*>'''
    r'''[ \t]*</whiteboard>([ \t]*)'''
)


class SyncError(ValueError):
    """An actionable import failure, safe to print without CLI credentials."""


def run_lark_cli(argv: list[str], cwd: Path) -> dict:
    """Single mockable CLI boundary; never print/persist stdout or stderr errors."""
    proc = subprocess.run(
        ["lark-cli", *argv], cwd=cwd, capture_output=True, text=True,
        env={**os.environ, "LARKSUITE_CLI_NO_SKILLS_NOTIFIER": "1",
             "LARKSUITE_CLI_NO_UPDATE_NOTIFIER": "1"},
    )
    try:
        payload = json.loads(proc.stdout if proc.returncode == 0 else proc.stderr)
    except (ValueError, TypeError):
        raise SyncError(f"lark-cli {argv[1]}: invalid JSON (exit {proc.returncode})") from None
    if proc.returncode != 0 or not isinstance(payload, dict) or payload.get("ok") is not True:
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        code = error.get("code") if isinstance(error, dict) else None
        detail = f", API code {code}" if type(code) is int else ""
        raise SyncError(f"lark-cli {argv[1]} failed (exit {proc.returncode}{detail}); "
                        "check user authorization/CLI separately")
    return payload


def checked_path(base: Path, relative: str | Path) -> Path:
    """Reject traversal and every symlink component, including in-tree symlinks."""
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise SyncError("unsafe path: absolute path or traversal")
    path = base
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise SyncError(f"symlink is not allowed: {path}")
    if path.resolve() != path or not path.is_relative_to(base):
        raise SyncError("path escapes its managed root")
    return path


def check_tree(path: Path) -> None:
    for item in [path, *path.rglob("*")]:
        if item.is_symlink() or (item.exists() and not (item.is_dir() or item.is_file())):
            raise SyncError(f"unsafe managed tree entry: {item}")


def cache_directory(root: Path) -> Path:
    cache = checked_path(root, ".cache/lark")
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    cache.chmod(0o700)
    # A local ignore file works even if the repository has no .cache ignore rule.
    ignore = checked_path(cache, ".gitignore")
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    elif ignore.read_text(encoding="utf-8") != "*\n":
        raise SyncError(".cache/lark/.gitignore must contain only '*' to keep responses private")
    return cache


def fetch_lark_markdown(doc: str, root: Path, cache: Path) -> str:
    payload = run_lark_cli([
        "docs", "+fetch", "--doc", doc, "--doc-format", "markdown",
        "--as", "user", "--format", "json",
    ], cwd=root)
    try:
        content = payload["data"]["document"]["content"]
    except (KeyError, TypeError):
        raise SyncError("fetch response has no document.content") from None
    if not isinstance(content, str):
        raise SyncError("document.content is not Markdown text")
    target = checked_path(cache, "fetch.json")
    # Atomic replacement also avoids following a pre-existing hard link.
    fd, temporary = tempfile.mkstemp(prefix="fetch-", suffix=".json", dir=cache)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    checked_path(cache, Path(temporary).name).replace(checked_path(cache, target.name))
    return content


def parser() -> MarkdownIt:
    """Record image source spans using Markdown's parser, not an alt-text regex."""
    md = MarkdownIt("commonmark").use(dollarmath_plugin).use(amsmath_plugin)

    def image_with_span(state, silent):
        start = state.pos
        if not image_rule(state, silent):
            return False
        if not silent:
            token = state.tokens[-1]
            end = start + 2 + len(token.content) + 1  # immediately after alt's ']'
            if state.src[end:end + 1] == "(":
                begin = end + 1
                while state.src[begin:begin + 1] in {" ", "\t", "\n"}:
                    begin += 1
                destination = md.helpers.parseLinkDestination(state.src, begin, state.posMax)
                token.meta["span"] = (begin, destination.pos)
                token.meta["destination_only"] = True
            else:  # Convert reference images in place; don't rewrite shared link definitions.
                token.meta["span"] = (start, state.pos)
        return True

    def whiteboard_block(state, start_line, end_line, silent):
        # CommonMark treats adjacent unknown opening/closing tags as inline HTML.
        # Recognize this Lark block explicitly, after code/HTML-comment rules.
        if state.is_code_block(start_line):
            return False
        line = state.src[state.bMarks[start_line]:state.eMarks[start_line]]
        if not WHITEBOARD_RE.fullmatch(line):
            return False
        if silent:
            return True
        token = state.push("html_block", "", 0)
        token.map = [start_line, start_line + 1]
        token.content = state.getLines(start_line, start_line + 1, state.blkIndent, True)
        state.line = start_line + 1
        return True

    md.inline.ruler.at("image", image_with_span)
    md.block.ruler.after("html_block", "lark_whiteboard", whiteboard_block, {"alt": ["paragraph"]})
    return md


class ResourceGuard(HTMLParser):
    def __init__(self, allow_whiteboards=False):
        super().__init__()
        self.allow_whiteboards = allow_whiteboards
        self.whiteboards = []

    def handle_starttag(self, tag, attrs):
        if tag == "whiteboard" and self.allow_whiteboards:
            self.whiteboards.append(self.getpos())
            return
        attrs = dict(attrs)
        if tag in {"sheet", "whiteboard", "bitable", "img", "source", "iframe", "object", "embed"} or (
            tag == "cite" and attrs.get("file-type") in {"sheet", "sheets", "bitable"}
        ):
            raise SyncError(f"unsupported embedded resource <{tag}>; export it explicitly first")


def file_token(url: str) -> str:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        trusted = any(host == suffix or host.endswith("." + suffix)
                      for suffix in ("feishu.cn", "larkoffice.com", "larksuite.com"))
        match = re.fullmatch(r"/file/([A-Za-z0-9_-]+)", parsed.path)
        if (parsed.scheme not in {"https", "http"} or not trusted or not match
                or parsed.username is not None or parsed.password is not None or parsed.port):
            raise ValueError
    except ValueError:
        raise SyncError("unsupported image URL; expected a Feishu/Lark /file/TOKEN image") from None
    return match.group(1)


def image_extension(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:6] in {b"GIF87a", b"GIF89a"}:
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise SyncError("downloaded media is not PNG/JPEG/GIF/WebP (magic mismatch)")


def download_image(token: str, downloads: Path, images: Path) -> str:
    basename = "image-" + hashlib.sha256(token.encode()).hexdigest()[:16]
    payload = run_lark_cli([
        "docs", "+media-download", "--as", "user", "--token", token,
        "--output", basename, "--format", "json",
    ], cwd=downloads)
    response = payload.get("data")
    saved = response.get("saved_path") if isinstance(response, dict) else None
    if not isinstance(saved, str) or not saved or "\\" in saved:
        raise SyncError("media response has no valid saved_path")
    path = Path(saved)
    if path.is_absolute():
        try:
            path = path.relative_to(downloads)
        except ValueError:
            raise SyncError("media saved_path escapes download directory") from None
    path = checked_path(downloads, path)
    if path.parent != downloads or path.stem != basename or not path.is_file():
        raise SyncError("media saved_path has an unexpected name or is missing")
    data = path.read_bytes()
    name = basename + image_extension(data)
    checked_path(images, name).write_bytes(data)
    return name


def is_safe_whiteboard_svg(data: bytes) -> bool:
    """Pure validation: static SVG only; no execution, CSS or external resources."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    if "\x00" in text or "<?" in text or re.search(r"<!DOCTYPE\b", text, re.IGNORECASE):
        return False
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return False

    def local_name(name):
        return name.rsplit("}", 1)[-1].lower()

    def external_url(value):
        return any(not m[1].strip().strip("'\"").strip().startswith("#")
                   for m in re.finditer(r"url\s*\(([^)]*)\)", value, re.IGNORECASE))

    svg_namespace = "{http://www.w3.org/2000/svg}"
    if root.tag not in {"svg", svg_namespace + "svg"}:
        return False
    prohibited = {"script", "foreignobject", "style", "animate", "animatemotion",
                  "animatetransform", "discard", "set", "handler", "listener",
                  "iframe", "object", "embed", "audio", "video", "link", "meta"}
    for element in root.iter():
        if ((element.tag.startswith("{") and not element.tag.startswith(svg_namespace))
                or local_name(element.tag) in prohibited):
            return False
        for name, value in element.attrib.items():
            attribute = local_name(name)
            if (name == "{http://www.w3.org/XML/1998/namespace}base"
                    or attribute.startswith("on") or attribute == "style" or "\\" in value
                    or re.search(r"(?:https?:)?//", value, re.IGNORECASE) or external_url(value)
                    or (attribute in {"href", "src"} and not value.lstrip().startswith("#"))):
                return False
    return True


def download_whiteboard(token: str, downloads: Path, images: Path) -> str:
    """Export once to a fixed basename, then validate/copy without trusting CLI paths."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise SyncError("invalid whiteboard token")
    name = "whiteboard-" + hashlib.sha256(token.encode()).hexdigest()[:16] + ".svg"
    checked_path(downloads, name)  # Verify before the CLI can write its output.
    run_lark_cli([
        "whiteboard", "+export", "--whiteboard-token", token, "--output-type", "svg",
        "--output", name, "--as", "user", "--format", "json",
    ], cwd=downloads)
    output = checked_path(downloads, name)
    if not output.is_file():
        raise SyncError("whiteboard export did not create the requested SVG file")
    data = output.read_bytes()
    if not is_safe_whiteboard_svg(data):
        raise SyncError("whiteboard export is an unsafe or invalid SVG")
    checked_path(images, name).write_bytes(data)
    return name


def source_positions(text: str, inline, offsets: list[int]) -> list[int]:
    """Map parser-stripped list/quote prefixes back to untouched source characters."""
    cursor, end = offsets[inline.map[0]], offsets[inline.map[1]]
    positions = []
    for line in inline.content.splitlines(keepends=True):
        body = line.removesuffix("\n")
        start = text.find(body, cursor, end)
        if start < 0:
            raise SyncError("cannot safely map Markdown image to its source")
        positions.extend(range(start, start + len(body)))
        cursor = start + len(body)
        if line.endswith("\n"):
            cursor = text.index("\n", cursor, end)
            positions.append(cursor)
            cursor += 1
    return positions


def localize_images(text: str, tokens, first_chapter: int, downloads: Path, images: Path) -> str:
    lines, offsets = text.splitlines(keepends=True), [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits, downloaded, whiteboards = [], {}, {}
    for block in tokens:
        if block.type == "html_block":
            guard = ResourceGuard(allow_whiteboards=block.level == 0)
            guard.feed(block.content)  # HTML comments never produce start-tag callbacks.
            for line_number, _column in guard.whiteboards:
                row = block.map[0] + line_number - 1
                line = lines[row].rstrip("\r\n")
                match = WHITEBOARD_RE.fullmatch(line)
                if not match:
                    raise SyncError("whiteboard must be a standalone top-level line with a token")
                token = match[2]
                if token not in whiteboards:
                    whiteboards[token] = download_whiteboard(token, downloads, images)
                prefix = "" if row < first_chapter else "../"
                replacement = match[1] + "![飞书画板](" + prefix + "assets/images/" + whiteboards[token] + ")" + match[3]
                edits.append((offsets[row], offsets[row] + len(line), replacement))
        if block.type != "inline":
            continue
        for child in block.children or []:
            if child.type == "html_inline":
                ResourceGuard().feed(child.content)
            if child.type != "image":
                continue
            token = file_token(child.attrGet("src"))
            if token not in downloaded:
                downloaded[token] = download_image(token, downloads, images)
            prefix = "" if block.map[0] < first_chapter else "../"
            replacement = prefix + "assets/images/" + downloaded[token]
            if not child.meta.get("destination_only"):
                title = child.attrGet("title")
                suffix = ' "' + title.replace("\\", "\\\\").replace('"', '\\"') + '"' if title else ""
                replacement = f"![{child.content}]({replacement}{suffix})"
            positions = source_positions(text, block, offsets)
            start, end = child.meta["span"]
            begin, finish = positions[start], positions[end - 1] + 1
            if text[begin:finish] != block.content[start:end]:
                raise SyncError("image source spans container prefixes; export a single-line image")
            edits.append((begin, finish, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def split_chapters(text: str):
    """Only top-level parsed H1 headings split chapters, including Setext headings."""
    tokens = parser().parse(text)
    headings = [(item.map, tokens[i + 1].content) for i, item in enumerate(tokens)
                if item.type == "heading_open" and item.tag == "h1" and item.level == 0]
    lines = text.splitlines(keepends=True)
    chapters = []
    for i, (span, heading) in enumerate(headings):
        end = headings[i + 1][0][0] if i + 1 < len(headings) else len(lines)
        body = "".join(lines[span[0]:span[1]]) + TOC + "".join(lines[span[1]:end])
        slug = re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", heading).lower()).strip("-")
        chapters.append((f"{i + 1:02d}-{slug[:70] or 'chapter'}", body))
    return "".join(lines[:headings[0][0][0] if headings else len(lines)]), chapters


def build_source(markdown: str, title: str | None, stage: Path) -> int:
    match = re.match(r"\A\s*<title>(.*?)</title>[ \t]*\n?", markdown, re.DOTALL)
    title = title or (html.unescape(match[1]).strip() if match else "") or DEFAULT_TITLE
    if "\n" in title or "\r" in title:
        raise SyncError("book title must be one line")
    text = markdown[match.end():] if match else markdown
    if not text.strip():
        raise SyncError("document has no body")
    md, env = parser(), {}
    tokens = md.parse(text, env)
    headings = [t.map[0] for t in tokens if t.type == "heading_open" and t.tag == "h1" and t.level == 0]
    images, downloads = stage / "source/assets/images", stage / "downloads"
    images.mkdir(parents=True)
    downloads.mkdir()
    text = localize_images(text, tokens, headings[0] if headings else len(text.splitlines()), downloads, images)
    preface, chapters = split_chapters(text)
    # Carry reference definitions across chapter boundaries without duplicating them.
    original_lines = (markdown[match.end():] if match else markdown).splitlines(keepends=True)

    def complete_page(content):
        page_env = {}
        md.parse(content, page_env)
        for key, ref in env.get("references", {}).items():
            if key not in page_env.get("references", {}):
                content += "\n\n" + "".join(original_lines[ref["map"][0]:ref["map"][1]])
        # Chapter boundaries in a single document carry separating blank lines.
        # Standalone files need only one final newline; leave spaces/code intact.
        return content.rstrip("\n") + "\n"

    chapter_dir = stage / "source/chapters"
    chapter_dir.mkdir()
    for slug, content in chapters:
        (chapter_dir / f"{slug}.md").write_text(complete_page(content), encoding="utf-8")
    links = f"> **[GitHub 源码]({GITHUB})**\n"
    toc = "```{toctree}\n:maxdepth: 2\n:caption: 目录\n\n" + "\n".join("chapters/" + slug for slug, _ in chapters) + "\n```\n"
    index = complete_page(f"# {title}\n\n{links}\n{preface}\n{toc}")
    (stage / "source/index.md").write_text(index, encoding="utf-8")
    validate_stage(stage)
    return len(chapters)


def validate_stage(stage: Path) -> None:
    """Reparse final pages and prove every rendered image is staged and local."""
    check_tree(stage)
    source = checked_path(stage, "source")
    for page in source.rglob("*.md"):
        for block in parser().parse(page.read_text(encoding="utf-8")):
            if block.type == "html_block":
                ResourceGuard().feed(block.content)
            for image in block.children or []:
                if image.type == "html_inline":
                    ResourceGuard().feed(image.content)
                if image.type != "image":
                    continue
                url = urlsplit(image.attrGet("src"))
                path = (page.parent / url.path).resolve()
                if url.scheme or url.netloc or not path.is_relative_to(source / "assets/images"):
                    raise SyncError("staged page contains an unlocalized image")
                if not path.is_file():
                    raise SyncError("staged page contains a missing or invalid image")
                data = path.read_bytes()
                if path.suffix == ".svg":
                    if not is_safe_whiteboard_svg(data):
                        raise SyncError("staged page contains an unsafe or invalid SVG")
                elif path.suffix != image_extension(data):
                    raise SyncError("staged page contains a missing or invalid image")


def managed_target(root: Path, relative: str) -> Path:
    if relative not in MANAGED:
        raise SyncError("not an explicitly managed target")
    source = checked_path(root, "docs/source")
    target = checked_path(source, relative)
    check_tree(target)
    if target.exists() and (target.is_file() != (relative == "index.md")):
        raise SyncError(f"unexpected managed target type: {relative}")
    return target


def publish(root: Path, stage: Path) -> None:
    """Preflight every target, then rename with rollback on ordinary I/O failures."""
    for relative in MANAGED:
        managed_target(root, relative)
        incoming = checked_path(stage, "source/" + relative)
        check_tree(incoming)
        if not incoming.exists():
            raise SyncError("incomplete staged source")
    backed_up, installed = [], []
    try:
        for relative in MANAGED:
            target = managed_target(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = checked_path(stage, "backup/" + relative)
            backup.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.replace(backup)
                backed_up.append(relative)
            checked_path(stage, "source/" + relative).replace(managed_target(root, relative))
            installed.append(relative)
    except OSError:
        for relative in reversed(MANAGED):
            target = managed_target(root, relative)
            if relative in installed:
                target.replace(checked_path(stage, "source/" + relative))
            if relative in backed_up:
                checked_path(stage, "backup/" + relative).replace(managed_target(root, relative))
        raise  # Keep private backups if rollback itself fails; don't swallow the error.


def sync(doc=None, from_file=None, title=None, root=ROOT) -> int:
    root = Path(root).resolve()
    if not from_file and not doc:
        raise SyncError("pass --doc URL or --from-file PATH; no default document URL is stored")
    if doc is not None and (any(c in doc for c in "\r\n<>") or urlsplit(doc).scheme not in {"http", "https"}):
        raise SyncError("--doc must be a document URL")
    for relative in MANAGED:
        managed_target(root, relative)
    cache = cache_directory(root)
    markdown = Path(from_file).read_text(encoding="utf-8") if from_file else fetch_lark_markdown(doc, root, cache)
    stage = Path(tempfile.mkdtemp(prefix="sync-", dir=cache))
    count = build_source(markdown, title, stage)
    publish(root, stage)
    checked = checked_path(cache, stage.name)
    check_tree(checked)
    shutil.rmtree(checked)  # Only this verified, private, freshly allocated staging tree.
    return count


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--doc", help="source document URL, required unless --from-file is given")
    cli.add_argument("--from-file", type=Path, help="local Markdown; media still needs user OAuth")
    cli.add_argument("--title", help="override <title>; default: Needle 深度学习框架")
    args = cli.parse_args(argv)
    try:
        count = sync(args.doc, args.from_file, args.title)
    except (SyncError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Synced {count} chapter(s) to docs/source.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
