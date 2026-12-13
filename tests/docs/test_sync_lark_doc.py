"""Offline importer tests: CLI responses and downloads are always mocked."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "doc_scripts/sync_lark_doc.py"
SPEC = importlib.util.spec_from_file_location("sync_lark_doc", SCRIPT)
sync_doc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync_doc)
PNG = b"\x89PNG\r\n\x1a\n" + b"test image"
URL = "https://bytedance.larkoffice.com/file/ExampleToken"
DOC_URL = "https://example.invalid/private-source"
SVG = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
       b'<defs><clipPath id="clip"><rect width="10" height="10"/></clipPath></defs>'
       b'<g clip-path="url(#clip)"><text x="1" y="5">Needle</text></g></svg>')
BOARD = '<whiteboard token="BoardToken"></whiteboard>'


class SyncDocTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="sync-lark-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "docs/source"
        self.source.mkdir(parents=True)
        self.write("docs/source/conf.py", "# handwritten configuration\n")
        self.write("docs/source/manual.md", "handwritten page\n")
        self.write("docs/source/assets/keep.txt", "handwritten asset\n")
        self.write("docs/source/index.md", "old index\n")
        self.write("docs/source/chapters/old.md", "old chapter\n")
        self.write("docs/source/assets/images/old.png", "old image\n")
        # Tests fail immediately if any unmocked subprocess/network path is added.
        self.no_cli = patch.object(sync_doc.subprocess, "run", side_effect=AssertionError("real CLI forbidden"))
        self.no_cli.start()
        self.addCleanup(self.no_cli.stop)
        for target in ("urllib.request.urlopen", "socket.create_connection"):
            guard = patch(target, side_effect=AssertionError("network forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def snapshot(self):
        return {p.relative_to(self.source).as_posix(): p.read_bytes()
                for p in self.source.rglob("*") if p.is_file()}

    def media(self, argv, cwd):
        self.assertEqual(argv[:4], ["docs", "+media-download", "--as", "user"])
        self.assertIn("--format", argv)
        name = argv[argv.index("--output") + 1]
        self.assertEqual(Path(name).name, name)
        self.assertNotIn(".", name)
        saved = cwd / (name + ".wrong-extension")
        saved.write_bytes(PNG)
        return {"ok": True, "data": {"saved_path": str(saved)}}

    def whiteboard(self, argv, cwd):
        token = argv[argv.index("--whiteboard-token") + 1]
        name = "whiteboard-" + sync_doc.hashlib.sha256(token.encode()).hexdigest()[:16] + ".svg"
        self.assertEqual(argv, [
            "whiteboard", "+export", "--whiteboard-token", token, "--output-type", "svg",
            "--output", name, "--as", "user", "--format", "json",
        ])
        self.assertEqual(cwd.name, "downloads")
        (cwd / name).write_bytes(SVG)
        return {"ok": True, "data": {}}

    def import_text(self, text, **kwargs):
        path = self.write("input.md", text)
        return sync_doc.sync(from_file=path, root=self.root, **kwargs)

    def test_split_uses_h1_parser_not_fence_or_indentation_regex(self):
        text = """Preface.

# 第一章 Tensor

## Detail

~~~~python
# fake heading
``` nested fence, not the closer
![example](https://invalid.test/file.png)
~~~~

    # indented fake heading

> # Quoted heading remains inside chapter

- # Listed heading remains inside chapter

Setext H1
=========

Second chapter.
"""
        preface, chapters = sync_doc.split_chapters(text)
        self.assertEqual(preface, "Preface.\n\n")
        self.assertEqual([name for name, _ in chapters], ["01-tensor", "02-setext-h1"])
        self.assertIn("# fake heading", chapters[0][1])
        self.assertIn("本页目录", chapters[0][1])
        self.assertTrue(chapters[1][1].startswith("Setext H1\n=========\n\n```{contents}"))

    def test_title_preface_navigation_and_replacement_scope(self):
        count = self.import_text("<title>Needle &amp; 自动微分</title>\n前言。\n\n# Tensor 张量\n\n## 用法\n原技术文字。\n")
        self.assertEqual(count, 1)
        index = (self.source / "index.md").read_text()
        self.assertTrue(index.startswith("# Needle & 自动微分\n"))
        self.assertIn(sync_doc.GITHUB, index)
        self.assertNotIn(DOC_URL, index)
        self.assertNotIn("飞书原文", index)
        self.assertIn("chapters/01-tensor", index)
        self.assertIn("前言。", index)
        self.assertFalse((self.source / "chapters/old.md").exists())
        self.assertFalse((self.source / "assets/images/old.png").exists())
        self.assertEqual((self.source / "conf.py").read_text(), "# handwritten configuration\n")
        self.assertEqual((self.source / "manual.md").read_text(), "handwritten page\n")
        self.assertEqual((self.source / "assets/keep.txt").read_text(), "handwritten asset\n")

    def test_title_override_and_chinese_fallback(self):
        self.import_text("# 第一章\nbody", title="指定书名")
        self.assertTrue((self.source / "index.md").read_text().startswith("# 指定书名\n"))
        self.import_text("# 第一章\nbody")
        self.assertTrue((self.source / "index.md").read_text().startswith("# Needle 深度学习框架\n"))
        self.assertTrue((self.source / "chapters/01-chapter.md").exists())

    def test_no_h1_keeps_preface_and_does_not_invent_chapters(self):
        self.assertEqual(self.import_text("Preface only, with $x^2$.\n"), 0)
        self.assertIn("Preface only, with $x^2$.", (self.source / "index.md").read_text())
        self.assertEqual(list((self.source / "chapters").iterdir()), [])

    def test_nested_alt_and_page_relative_paths_deduplicate_downloads(self):
        image = f'![shape [N, [C]]]({URL} "Tensor shape")'
        text = f"<title>Book</title>\n{image}\n\n# Tensor\n\n{image}\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media) as cli:
            self.import_text(text)
        self.assertEqual(cli.call_count, 1)
        image_files = list((self.source / "assets/images").iterdir())
        self.assertEqual(len(image_files), 1)
        name = image_files[0].name
        self.assertTrue(name.endswith(".png"))  # Magic, not the supplied extension.
        self.assertEqual(image_files[0].read_bytes(), PNG)
        self.assertIn(f'![shape [N, [C]]](assets/images/{name} "Tensor shape")',
                      (self.source / "index.md").read_text())
        self.assertIn(f'![shape [N, [C]]](../assets/images/{name} "Tensor shape")',
                      (self.source / "chapters/01-tensor.md").read_text())

    def test_code_math_and_escaped_samples_are_byte_preserved(self):
        sample = f"![same [alt]]({URL})"
        code = f"```python\n# not a chapter\n{sample}\nprint('\\n')\n```"
        formula = f"$$\nx_{{i}} = a \\cdot b\n{sample}\n$$"
        body = f"{code}\n\n    {sample}\n\n`{sample}` then {sample}\n\n\\{sample}\n\n{formula}\n\n$y = x^2$\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media) as cli:
            self.import_text("# Tensor\n\n" + body)
        self.assertEqual(cli.call_count, 1)
        output = (self.source / "chapters/01-tensor.md").read_text()
        self.assertIn(code, output)
        self.assertIn(formula, output)
        self.assertIn(f"    {sample}", output)
        self.assertIn(f"`{sample}` then ![same [alt]](../assets/images/", output)
        self.assertIn("\\" + sample, output)
        self.assertIn("$y = x^2$", output)

    def test_images_in_lists_quotes_and_multiline_paragraphs(self):
        body = f"# Tensor\n\n- Item\n  ![a [b]]({URL})\n\n> Quoted\n> ![quoted]({URL})\n\nparagraph\n![third]({URL})\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media):
            self.import_text(body)
        output = (self.source / "chapters/01-tensor.md").read_text()
        self.assertIn("  ![a [b]](../assets/images/", output)
        self.assertIn("> ![quoted](../assets/images/", output)
        self.assertIn("paragraph\n![third](../assets/images/", output)

    def test_reference_images_and_cross_chapter_link_definitions(self):
        body = f'# One\n\n![shape [N]][pic]\n\n[normal][site]\n\n# Two\n\n[pic]: {URL} "caption"\n[site]: https://example.org\n'
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media):
            self.import_text(body)
        output = (self.source / "chapters/01-one.md").read_text()
        self.assertIn('![shape [N]](../assets/images/', output)
        self.assertIn('"caption")', output)
        self.assertIn('[site]: https://example.org', output)
        second = (self.source / "chapters/02-two.md").read_text()
        self.assertEqual(second.count('[site]: https://example.org'), 1)
        self.assertEqual(second.count('[pic]: '), 1)
        parsed = sync_doc.parser().parse(output)
        images = [c for t in parsed for c in (t.children or []) if c.type == "image"]
        self.assertTrue(all(c.attrGet("src").startswith("../assets/images/") for c in images))

    def test_fetch_command_and_private_full_response_without_comments_in_body(self):
        payload = {"ok": True, "identity": "user", "data": {"document": {
            "content": "<title>Fetched</title>\n# Chapter\nPublic text.\n",
            "reference_map": {"comments": {"c1": {"data": "PRIVATE COMMENT"}},
                              "image": {"r1": {"token": "private-reference"}}}}}}
        with patch.object(sync_doc, "run_lark_cli", return_value=payload) as cli:
            sync_doc.sync(doc=DOC_URL, root=self.root)
        cli.assert_called_once_with([
            "docs", "+fetch", "--doc", DOC_URL, "--doc-format", "markdown",
            "--as", "user", "--format", "json",
        ], cwd=self.root)
        cached = self.root / ".cache/lark/fetch.json"
        self.assertEqual(json.loads(cached.read_text()), payload)
        self.assertEqual(cached.stat().st_mode & 0o777, 0o600)
        self.assertEqual(cached.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual((cached.parent / ".gitignore").read_text(), "*\n")
        public = b"".join(self.snapshot().values())
        self.assertNotIn(b"PRIVATE COMMENT", public)
        self.assertNotIn(b"private-reference", public)
        self.assertFalse(list(self.source.rglob("*.json")))

    def test_code_trailing_whitespace_is_preserved(self):
        body = "```text\nlast code line with spaces   "
        self.import_text("# One\n\n" + body)
        self.assertIn(body, (self.source / "chapters/01-one.md").read_text())

    def test_stage_validation_precedes_publication(self):
        before = self.snapshot()
        with patch.object(sync_doc, "localize_images", side_effect=lambda text, *args: text):
            with self.assertRaisesRegex(sync_doc.SyncError, "unlocalized"):
                self.import_text(f"# One\n![x]({URL})")
        self.assertEqual(self.snapshot(), before)
        stage = self.root / "stage"
        page = self.write("stage/source/chapters/one.md", "# One\n![x](../assets/images/missing.png)\n")
        with self.assertRaisesRegex(sync_doc.SyncError, "missing or invalid"):
            sync_doc.validate_stage(stage)
        page.write_text("# One\n![x](../assets/images/bad.png)\n")
        self.write("stage/source/assets/images/bad.png", "<html>not an image</html>")
        with self.assertRaisesRegex(sync_doc.SyncError, "magic mismatch"):
            sync_doc.validate_stage(stage)

    def test_repeat_import_is_byte_stable(self):
        text = f"<title>Book</title>\nPreface\n\n# Tensor\n\n![x [y]]({URL})\n\n## Shape\n$N \\times C$\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media):
            self.import_text(text)
            before = self.snapshot()
            self.import_text(text)
        self.assertEqual(self.snapshot(), before)

    def test_from_file_skips_fetch_but_still_downloads_media(self):
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media) as cli:
            self.import_text(f"# One\n![image]({URL})\n")
        self.assertEqual(cli.call_count, 1)
        self.assertEqual(cli.call_args.args[0][1], "+media-download")

    def test_cli_requires_literal_ok_true_and_exit_zero(self):
        cases = [(0, '{"code": 0}'), (0, '{"ok": 1}'), (0, '{"ok": false}'),
                 (0, 'notice\n{"ok": true}'), (0, '[]'), (3, '{"ok": true}')]
        for status, output in cases:
            with self.subTest(status=status, output=output), patch.object(
                sync_doc.subprocess, "run", return_value=subprocess.CompletedProcess([], status, output, output)
            ), self.assertRaises(sync_doc.SyncError):
                sync_doc.run_lark_cli(["docs", "+fetch"], self.root)
        with patch.object(sync_doc.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, '{"ok": true}', "secret")):
            self.assertEqual(sync_doc.run_lark_cli(["docs", "+fetch"], self.root), {"ok": True})

    def test_cli_errors_do_not_echo_credentials_and_include_failure_code(self):
        error = {"ok": False, "error": {"code": 403, "message": "accessToken=SECRET", "hint": "SECRET"}}
        with patch.object(sync_doc.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "SECRET", json.dumps(error))):
            with self.assertRaises(sync_doc.SyncError) as caught:
                sync_doc.run_lark_cli(["docs", "+media-download"], self.root)
        self.assertIn("API code 403", str(caught.exception))
        self.assertNotIn("SECRET", str(caught.exception))
        self.assertEqual(list(self.root.rglob("*.json")), [])

    def test_whiteboards_localize_with_page_paths_deduplicate_and_remain_stable(self):
        text = f"<title>Book</title>\nPreface\n\n{BOARD}\n\n# One\n\n{BOARD}\n\n# Two\n\n{BOARD}\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.whiteboard) as cli:
            self.import_text(text)
            before = self.snapshot()
            self.import_text(text)
        self.assertEqual(cli.call_count, 2)  # Once per transaction, not per occurrence.
        files = list((self.source / "assets/images").iterdir())
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].read_bytes(), SVG)
        self.assertIn(f"![飞书画板](assets/images/{files[0].name})", (self.source / "index.md").read_text())
        for name in ("01-one", "02-two"):
            self.assertIn(f"![飞书画板](../assets/images/{files[0].name})",
                          (self.source / f"chapters/{name}.md").read_text())
        self.assertEqual(self.snapshot(), before)

    def test_whiteboard_code_math_comments_and_surrounding_text_are_untouched(self):
        code = f"````xml\n{BOARD}\n``` nested fence\n````"
        comment = f"<!--\n{BOARD}\n-->"
        inline = f"`{BOARD}`"
        formula = f"$$\nx_i = a \\cdot b\n{BOARD}\n$$"
        original = f"# One\n\nBefore: technical text, \\* and $x^2$.\n\n{code}\n\n{comment}\n\n{inline}\n\n    {BOARD}\n\n{formula}\n\n  {BOARD}  \n\nAfter: 张量公式。\n"
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.whiteboard) as cli:
            self.import_text(original)
        self.assertEqual(cli.call_count, 1)
        output = (self.source / "chapters/01-one.md").read_text()
        for protected in (code, comment, inline, formula, "    " + BOARD):
            self.assertIn(protected, output)
        name = next((self.source / "assets/images").iterdir()).name
        restored = output.replace(sync_doc.TOC, "", 1).replace(
            f"![飞书画板](../assets/images/{name})", BOARD)
        self.assertEqual(restored, original)

    def test_svg_accepts_static_local_references_and_utf8_text(self):
        for data in (SVG, b'\xef\xbb\xbf' + SVG, b'<svg/>',
                     b'<svg xmlns:xlink="http://www.w3.org/1999/xlink"><use xlink:href="#local"/></svg>',
                     '<svg><text>中文公式 ∇</text></svg>'.encode()):
            with self.subTest(data=data):
                self.assertTrue(sync_doc.is_safe_whiteboard_svg(data))

    def test_svg_rejects_execution_css_dynamic_content_and_external_fetch(self):
        unsafe = [
            b'not SVG', b'<html/>', b'<svg>', b'\xff', b'<svg>\x00</svg>',
            b'<?xml version="1.0"?><svg/>', b'<?xml-stylesheet href="https://evil"?><svg/>',
            b'<!DOCTYPE svg [<!ENTITY secret SYSTEM "file:///etc/passwd">]><svg>&secret;</svg>',
            b'<svg><script>alert(1)</script></svg>',
            b'<svg><foreignObject><iframe src="https://evil"/></foreignObject></svg>',
            b'<svg xmlns="http://www.w3.org/1999/xhtml"><img srcset="https://evil"/></svg>',
            b'<svg><img xmlns="http://www.w3.org/1999/xhtml" srcset="https://evil"/></svg>',
            b'<svg><handler>javascript</handler></svg>',
            b'<svg><iframe srcdoc="payload"/></svg>',
            b'<svg><style>@import "https://evil";</style></svg>',
            b'<svg onload="alert(1)"/>', b'<svg style="fill: red"/>',
            b'<svg xml:base="https://evil"/>',
            b'<svg><use href="https://evil/image.svg"/></svg>',
            b'<svg><use href="//evil/image.svg"/></svg>',
            b'<svg><use href="data:image/svg+xml,payload"/></svg>',
            b'<svg><use href="javascript:alert(1)"/></svg>',
            b'<svg><use href="relative.svg#part"/></svg>',
            b'<svg><image src="file:///etc/passwd"/></svg>',
            b'<svg><path fill="url(https://evil)"/></svg>',
            b'<svg><path fill="URL ( &quot;relative.svg&quot; )"/></svg>',
            b'<svg><path fill="url(#safe) url(/outside)"/></svg>',
            b'<svg><path fill="url(\\65vil)"/></svg>',
        ]
        for tag in ("animate", "animateMotion", "animateTransform", "discard", "set"):
            unsafe.append(f'<svg><{tag}/></svg>'.encode())
        for data in unsafe:
            with self.subTest(data=data):
                self.assertFalse(sync_doc.is_safe_whiteboard_svg(data))

    def test_whiteboard_export_failures_preserve_old_public_tree(self):
        before = self.snapshot()
        def fake(kind):
            def response(argv, cwd):
                name = argv[argv.index("--output") + 1]
                if kind == "authorization":
                    raise sync_doc.SyncError("whiteboard authorization required")
                if kind == "io":
                    raise OSError("whiteboard export I/O failure")
                if kind == "unsafe":
                    (cwd / name).write_bytes(b'<svg onload="alert(1)"/>')
                elif kind == "wrong-name":
                    (cwd / "elsewhere.svg").write_bytes(SVG)
                elif kind == "outside":
                    return {"ok": True, "data": {"saved_path": str(self.root / "outside.svg")}}
                elif kind == "symlink":
                    (cwd / name).symlink_to(self.root / "outside.svg")
                elif kind == "directory":
                    (cwd / name).mkdir()
                return {"ok": True, "data": {}}
            return response
        (self.root / "outside.svg").write_bytes(SVG)
        for kind in ("authorization", "io", "unsafe", "wrong-name", "outside", "symlink", "directory", "missing"):
            with self.subTest(kind=kind), patch.object(sync_doc, "run_lark_cli", side_effect=fake(kind)):
                with self.assertRaises((sync_doc.SyncError, OSError)):
                    self.import_text(f"# One\n\n{BOARD}\n")
                self.assertEqual(self.snapshot(), before)
                self.assertEqual((self.root / "outside.svg").read_bytes(), SVG)

    def test_whiteboard_download_path_and_token_are_checked_before_cli(self):
        images = self.root / "images"
        images.mkdir()
        downloads = self.root / "downloads"
        downloads.mkdir()
        outside = self.root / "outside"
        outside.mkdir()
        name = "whiteboard-" + sync_doc.hashlib.sha256(b"BoardToken").hexdigest()[:16] + ".svg"
        (downloads / name).symlink_to(outside / "file.svg")
        with self.assertRaises(sync_doc.SyncError):
            sync_doc.download_whiteboard("BoardToken", downloads, images)
        for token in ("../outside", "/absolute", "Board/Token", "Board%2fToken", ""):
            with self.subTest(token=token), self.assertRaises(sync_doc.SyncError):
                sync_doc.download_whiteboard(token, downloads, images)
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(sync_doc.SyncError):
            sync_doc.download_whiteboard("BoardToken", linked, images)
        self.assertEqual(list(outside.iterdir()), [])

    def test_only_standalone_parser_html_blocks_are_whiteboard_resources(self):
        invalid = [f"before {BOARD}", f"{BOARD} after", f"{BOARD}{BOARD}",
                   "> " + BOARD, "- " + BOARD, '<whiteboard></whiteboard>',
                   '<whiteboard token="../escape"></whiteboard>',
                   '<whiteboard token="BoardToken">hidden text</whiteboard>',
                   '<whiteboard token="BoardToken" extra="unsupported"></whiteboard>']
        before = self.snapshot()
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(sync_doc.SyncError):
                self.import_text("# One\n\n" + text + "\n")
            self.assertEqual(self.snapshot(), before)

    def test_whiteboard_failure_after_another_asset_download_is_transactional(self):
        before = self.snapshot()
        def response(argv, cwd):
            if argv[0] == "docs":
                return self.media(argv, cwd)
            raise sync_doc.SyncError("whiteboard authorization required")
        with patch.object(sync_doc, "run_lark_cli", side_effect=response), self.assertRaises(sync_doc.SyncError):
            self.import_text(f"# One\n\n![x]({URL})\n\n# Two\n\n{BOARD}\n")
        self.assertEqual(self.snapshot(), before)

    def test_stage_rejects_unconverted_whiteboards_and_failed_svg_recheck(self):
        before = self.snapshot()
        with patch.object(sync_doc, "localize_images", side_effect=lambda text, *args: text):
            with self.assertRaisesRegex(sync_doc.SyncError, "unsupported embedded resource"):
                self.import_text(f"# One\n\n{BOARD}\n")
        self.assertEqual(self.snapshot(), before)
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.whiteboard), patch.object(
            sync_doc, "is_safe_whiteboard_svg", side_effect=[True, False]
        ):
            with self.assertRaisesRegex(sync_doc.SyncError, "unsafe or invalid SVG"):
                self.import_text(f"# One\n\n{BOARD}\n")
        self.assertEqual(self.snapshot(), before)

    def test_stage_revalidates_svg_bytes_before_publication(self):
        stage = self.root / "stage"
        self.write("stage/source/chapters/one.md", "# One\n![board](../assets/images/board.svg)\n")
        svg = self.root / "stage/source/assets/images/board.svg"
        svg.parent.mkdir(parents=True)
        svg.write_bytes(SVG)
        sync_doc.validate_stage(stage)
        svg.write_bytes(b'<svg><script>alert(1)</script></svg>')
        with self.assertRaisesRegex(sync_doc.SyncError, "unsafe or invalid SVG"):
            sync_doc.validate_stage(stage)

    def test_unsupported_resources_fail_without_changing_old_public_tree(self):
        examples = [
            "![x](https://example.org/image.png)", "![x](//example.org/image.png)",
            "![x](local.png)", "![x](data:image/png;base64,AA==)",
            '<sheet token="secret" sheet-id="123"/>', '<whiteboard token="secret"/>',
            '<bitable token="secret"/>', '<cite file-type="sheets" token="secret"/>',
            '<img src="https://example.org/pic.png">',
        ]
        for resource in examples:
            with self.subTest(resource=resource):
                before = self.snapshot()
                with self.assertRaises(sync_doc.SyncError):
                    self.import_text("# One\n\n" + resource)
                self.assertEqual(self.snapshot(), before)

    def test_embedded_resource_code_examples_are_not_resources(self):
        code = '```xml\n<sheet token="x"/>\n<whiteboard token="x"/>\n<bitable token="x"/>\n```'
        self.import_text("# One\n\n" + code + '\n\n`<img src="remote">`\n')
        self.assertIn(code, (self.source / "chapters/01-one.md").read_text())

    def test_resource_failure_after_successful_download_is_transactional(self):
        before = self.snapshot()
        with patch.object(sync_doc, "run_lark_cli", side_effect=self.media), self.assertRaises(sync_doc.SyncError):
            self.import_text(f"# One\n![x]({URL})\n\n# Two\n![bad](https://outside.test/image.png)\n")
        self.assertEqual(self.snapshot(), before)

    def test_media_failure_magic_and_path_validation(self):
        before = self.snapshot()
        def response(kind):
            def fake(argv, cwd):
                name = argv[argv.index("--output") + 1]
                if kind == "cli-failure":
                    raise sync_doc.SyncError("authorization required")
                if kind == "missing":
                    return {"ok": True, "data": {}}
                if kind == "outside":
                    return {"ok": True, "data": {"saved_path": str(self.root / "input.md")}}
                if kind == "traversal":
                    return {"ok": True, "data": {"saved_path": "../" + name}}
                if kind == "symlink":
                    (cwd / name).symlink_to(self.root / "input.md")
                    return {"ok": True, "data": {"saved_path": name}}
                path = cwd / ("wrong-name.png" if kind == "name" else name + ".png")
                path.write_bytes(b"<html>login</html>" if kind == "magic" else PNG)
                return {"ok": True, "data": {"saved_path": path.name, "content_type": "image/png"}}
            return fake
        for kind in ("cli-failure", "missing", "outside", "traversal", "symlink", "name", "magic"):
            with self.subTest(kind=kind), patch.object(sync_doc, "run_lark_cli", side_effect=response(kind)):
                with self.assertRaises(sync_doc.SyncError):
                    self.import_text(f"# One\n![x]({URL})")
                self.assertEqual(self.snapshot(), before)

    def test_supported_magic_signatures_and_strict_gif(self):
        for magic, suffix in ((PNG, ".png"), (b"\xff\xd8\xff\x00", ".jpg"),
                              (b"GIF87a123", ".gif"), (b"GIF89a123", ".gif"),
                              (b"RIFF1234WEBP", ".webp")):
            self.assertEqual(sync_doc.image_extension(magic), suffix)
        for data in (b"GIFbad", b"<svg></svg>", b"RIFF1234AVI ", b""):
            with self.assertRaises(sync_doc.SyncError):
                sync_doc.image_extension(data)

    def test_media_url_allowlist_and_token_validation(self):
        for domain in ("feishu.cn", "team.feishu.cn", "larkoffice.com", "tenant.larksuite.com"):
            self.assertEqual(sync_doc.file_token(f"https://{domain}/file/Tok_123-abc?download=1"), "Tok_123-abc")
        for url in ("https://evil-larkoffice.com/file/T", "https://larkoffice.com.evil/file/T",
                    "https://user:secret@larkoffice.com/file/T", "https://larkoffice.com:443/file/T",
                    "https://larkoffice.com/file/../T", "https://larkoffice.com/file/T/extra",
                    "https://larkoffice.com/file/%2e%2e", "https://larkoffice.com/file/T%2fpath",
                    "file:///file/T", "https://[broken"):
            with self.subTest(url=url), self.assertRaises(sync_doc.SyncError):
                sync_doc.file_token(url)

    def test_symlinks_in_managed_paths_and_cache_are_rejected_before_cli(self):
        for relative in ("docs", "docs/source", "docs/source/index.md", "docs/source/chapters",
                         "docs/source/assets", "docs/source/assets/images", ".cache"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                outside = root / "outside"
                outside.mkdir()
                link = root / relative
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(outside, target_is_directory=True)
                with self.assertRaises(sync_doc.SyncError):
                    sync_doc.sync(doc=DOC_URL, root=root)
                self.assertEqual(list(outside.iterdir()), [])
        # Also reject links inside a managed directory, not only its root.
        outside = self.write("outside.txt", "do not touch")
        (self.source / "chapters/linked.md").symlink_to(outside)
        with self.assertRaises(sync_doc.SyncError):
            self.import_text("# One\nbody")
        self.assertEqual(outside.read_text(), "do not touch")

    def test_cache_ignore_exceptions_are_rejected_before_fetch(self):
        self.write(".cache/lark/.gitignore", "*\n!fetch.json\n")
        before = self.snapshot()
        with self.assertRaisesRegex(sync_doc.SyncError, "keep responses private"):
            sync_doc.sync(doc=DOC_URL, root=self.root)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / ".cache/lark/fetch.json").exists())

    def test_invalid_or_empty_input_never_modifies_public_source(self):
        before = self.snapshot()
        for text in ("", "<title>Only title</title>\n"):
            with self.assertRaises(sync_doc.SyncError):
                self.import_text(text)
            self.assertEqual(self.snapshot(), before)
        with self.assertRaises(sync_doc.SyncError):
            sync_doc.managed_target(self.root, "conf.py")
        with self.assertRaises(sync_doc.SyncError):
            sync_doc.checked_path(self.root, "../outside")

    def test_failed_publish_rolls_back_all_replaced_targets(self):
        before = self.snapshot()
        original = Path.replace
        def fail_chapter_once(path, destination):
            if path.name == "chapters" and path.parent.name == "source" and "sync-" in str(path):
                raise OSError("simulated installation failure")
            return original(path, destination)
        with patch.object(Path, "replace", fail_chapter_once), self.assertRaisesRegex(OSError, "simulated"):
            self.import_text("# One\nnew body")
        self.assertEqual(self.snapshot(), before)

    def test_source_url_is_never_added_to_generated_pages(self):
        self.import_text("# One\nPublic text.\n", doc=DOC_URL)
        public = b"".join(self.snapshot().values())
        self.assertNotIn(DOC_URL.encode(), public)
        self.assertNotIn("飞书原文".encode(), public)

    def test_missing_source_fails_before_cli_or_publication(self):
        before = self.snapshot()
        with self.assertRaisesRegex(sync_doc.SyncError, "pass --doc URL or --from-file PATH"):
            sync_doc.sync(root=self.root)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / ".cache").exists())
        with patch("sys.stderr", new_callable=io.StringIO) as output:
            self.assertEqual(sync_doc.main([]), 1)
        self.assertIn("no default document URL is stored", output.getvalue())

    def test_main_defaults_options_and_safe_failure_status(self):
        with patch.object(sync_doc, "sync", return_value=2) as sync, patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(sync_doc.main([]), 0)
            sync.assert_called_once_with(None, None, None)
        with patch.object(sync_doc, "sync", return_value=1) as sync, patch("sys.stdout", new_callable=io.StringIO):
            sync_doc.main(["--doc", DOC_URL, "--from-file", "input.md", "--title", "Book"])
            sync.assert_called_once_with(DOC_URL, Path("input.md"), "Book")
        with patch.object(sync_doc, "sync", side_effect=sync_doc.SyncError("authorization required")), patch("sys.stderr", new_callable=io.StringIO) as output:
            self.assertEqual(sync_doc.main([]), 1)
            self.assertIn("authorization required", output.getvalue())


if __name__ == "__main__":
    unittest.main()
