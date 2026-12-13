"""Offline tests; run with python3 -m unittest discover -s tests/docs -v."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import quote


SCRIPT = Path(__file__).resolve().parents[2] / "doc_scripts" / "check_docs.py"
SPEC = importlib.util.spec_from_file_location("check_docs", SCRIPT)
check_docs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_docs)


class CheckDocsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="check-docs-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "html"
        self.root.mkdir()

    def write(self, name, content=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def assert_valid(self):
        self.assertEqual(check_docs.check_docs(self.root), [])

    def test_local_assets_and_links_are_relative_to_each_page(self):
        self.write("index.html", '<a href="guide/start.html#intro">Guide</a>')
        self.write("_images/plot.svg", "<svg/>")
        self.write("_static/app.js", "// script")
        self.write("_static/style.css", "body {}")
        self.write("guide/next.html", '<a name="legacy"></a>')
        self.write("guide/start.html", '''<h1 id="intro">Intro</h1>
<a href="next.html#legacy">Next</a>
<a href="../index.html">Home</a>
<img src="../_images/plot.svg?version=1#view" />
<script src="../_static/app.js?v=1"></script>
<link href="../_static/style.css" rel="stylesheet">
''')
        self.assert_valid()

    def test_url_encoding_and_html_entities(self):
        filename = "topic + 中文 #?.html"
        fragment = "章节 + & detail"
        self.write(filename, '<h1 id="章节 + &amp; detail">Title</h1>')
        self.write("a&b.html", '<a name="old+anchor"></a>')
        self.write("image + 中文.svg", "<svg/>")
        self.write("index.html", (
            f'<a href="{quote(filename)}?q=ignored#{quote(fragment)}">Topic</a>'
            '<a href="a&amp;b.html#old+anchor">Legacy</a>'
            '<img src="image%20+%20%E4%B8%AD%E6%96%87.svg">'
        ))
        self.assert_valid()

    def test_percent_decoding_happens_once(self):
        self.write("literal%20.html", '<h1 id="literal%20">Title</h1>')
        self.write("index.html", '<a href="literal%2520.html#literal%2520">Link</a>')
        self.assert_valid()

    def test_missing_image_reports_relative_source_and_line(self):
        self.write("guide/start.html", '<h1>Title</h1>\n<img src="missing.png">')
        errors = check_docs.check_docs(self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn("guide/start.html:2:1: img[src]='missing.png'", errors[0])
        self.assertIn("missing file: guide/missing.png", errors[0])
        self.assertNotIn(str(self.root), errors[0])

    def test_missing_links_scripts_and_stylesheets(self):
        for tag, attribute, filename in (
            ("a", "href", "absent.html"),
            ("script", "src", "absent.js"),
            ("link", "href", "absent.css"),
        ):
            with self.subTest(tag=tag):
                self.write("index.html", f'<{tag} {attribute}="{filename}">')
                errors = check_docs.check_docs(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn(f"missing file: {filename}", errors[0])

    def test_missing_anchors_in_current_and_other_pages(self):
        self.write("target.html", '<h1 id="present">Title</h1>')
        self.write("index.html", '<a href="#absent">Here</a>\n'
                   '<a href="target.html#absent">There</a>')
        errors = check_docs.check_docs(self.root)
        self.assertEqual(len(errors), 2)
        self.assertIn("missing anchor #absent in index.html", errors[0])
        self.assertIn("missing anchor #absent in target.html", errors[1])

    def test_github_pages_prefix_and_root_relative_paths(self):
        self.write("index.html", '<h1 id="home">Home</h1>')
        self.write("_static/style.css", "")
        self.write("guide/topic.html", '''<a href="/dl-framework/#home">Home</a>
<a href="/dl-framework">Home without slash</a>
<a href="/dl-framework/index.html#home">Index</a>
<a href="/%64l-framework/index.html#home">Encoded prefix</a>
<link href="/dl-framework/_static/style.css" rel="stylesheet">
''')
        self.assert_valid()

    def test_root_relative_urls_must_include_the_project_prefix(self):
        self.write("dl-framework-other/page.html", "")
        for url in ("/dl-framework-other/page.html", "/index.html", "/../outside.html"):
            with self.subTest(url=url):
                self.write("index.html", f'<a href="{url}">Link</a>')
                errors = check_docs.check_docs(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn("outside Pages prefix /dl-framework/", errors[0])

    def test_directory_links_resolve_to_index_html(self):
        self.write("guide/index.html", '<h1 id="start">Start</h1>')
        self.write("index.html", '''<h1 id="home">Home</h1>
<a href="guide/#start">Guide</a>
<a href="guide#start">Guide without slash</a>
<a href="./#home">Home</a>
<a href="/dl-framework/guide/#start">Project guide</a>
''')
        self.assert_valid()
        (self.root / "empty").mkdir()
        self.write("index.html", '<a href="empty/">Empty</a>')
        self.assertIn("missing file: empty/index.html", check_docs.check_docs(self.root)[0])

    def test_sphinx_search_genindex_and_top_links(self):
        self.write("genindex.html", '<h2 id="A">A</h2>')
        self.write("search.html", '<a href="?q=term&amp;check_keywords=yes">Search</a>')
        self.write("index.html", '''<a href="genindex.html#A">Index</a>
<a href="search.html?q=hello+world&amp;check_keywords=yes">Search</a>
<a href="#">Top</a><a href="index.html#">Top again</a>
<a href="">Current</a><a href="?q=hello">Current query</a>
''')
        self.assert_valid()

    def test_external_navigation_and_inline_resources_need_no_network(self):
        self.write("index.html", '''<a href="https://example.org/missing#unchecked">Web</a>
<a href="http://example.org/">HTTP</a><a href="//example.org/">Relative scheme</a>
<a href="mailto:docs@example.org">Mail</a><a href="tel:+1234">Call</a>
<a href="ftp://example.org/file.zip">Download</a>
<img src="data:image/svg+xml,%3Csvg/%3E">
<script src="https://cdn.example.org/mathjax.js"></script>
<script src="data:text/javascript,void(0)"></script>
<link href="https://cdn.example.org/style.css" rel="stylesheet">
<link href="data:text/css,body%7B%7D" rel="stylesheet">
''')
        with patch("urllib.request.urlopen", side_effect=AssertionError("network access")), \
             patch("socket.create_connection", side_effect=AssertionError("network access")):
            self.assert_valid()

    def test_external_images_are_errors(self):
        for url in ("https://example.org/image.png", "http://example.org/image.png",
                    "//example.org/image.png"):
            with self.subTest(url=url):
                self.write("index.html", f'<img src="{url}">')
                errors = check_docs.check_docs(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn("external image is not allowed", errors[0])

    def test_paths_cannot_escape_build_directory(self):
        outside = Path(self.temporary.name) / "outside.html"
        outside.write_text("<h1>Outside</h1>", encoding="utf-8")
        for url in ("../outside.html", "%2e%2e/outside.html",
                    "/dl-framework/../outside.html",
                    "nested/../../outside.html", "..%2Foutside.html"):
            with self.subTest(url=url):
                self.write("index.html", f'<a href="{url}">Escape</a>')
                errors = check_docs.check_docs(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn("path escapes build directory", errors[0])

    def test_symlink_assets_and_directory_indexes_cannot_escape(self):
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        (outside / "index.html").write_text("", encoding="utf-8")
        (self.root / "image.png").symlink_to(outside / "index.html")
        (self.root / "linked").symlink_to(outside, target_is_directory=True)
        self.write("index.html", '<img src="image.png"><a href="linked/">Outside</a>')
        errors = check_docs.check_docs(self.root)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("path escapes build directory" in error for error in errors))

    def test_symlink_html_sources_cannot_escape(self):
        outside = Path(self.temporary.name) / "outside.html"
        outside.write_text("", encoding="utf-8")
        (self.root / "index.html").symlink_to(outside)
        self.assertIn("index.html: path escapes build directory",
                      check_docs.check_docs(self.root)[0])

    def test_malformed_local_urls_fail_cleanly(self):
        for url in ("bad%ZZ.html", "bad%.html", "%FF.html", "index.html#%ZZ",
                    "%00.html", "..%5Coutside.html", "file:///tmp/outside.html",
                    "javascript:alert(1)"):
            with self.subTest(url=url):
                self.write("index.html", f'<a href="{url}">Bad URL</a>')
                self.assertEqual(len(check_docs.check_docs(self.root)), 1)

    def test_empty_resource_urls_fail(self):
        self.write("index.html", '<img src=""><script src=""></script><link href="">')
        errors = check_docs.check_docs(self.root)
        self.assertEqual(len(errors), 3)
        self.assertTrue(all("empty resource URL" in error for error in errors))

    def test_checks_unreferenced_html_and_htm_pages(self):
        self.write("index.html", "")
        self.write("orphan/note.htm", '<script src="missing.js"></script>')
        errors = check_docs.check_docs(self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn("orphan/note.htm:1:1:", errors[0])

    def test_missing_or_empty_build_directory_fails(self):
        self.assertIn("no HTML files", check_docs.check_docs(self.root)[0])
        self.assertIn("build directory does not exist",
                      check_docs.check_docs(self.root / "missing")[0])

    def test_cli_success_and_failure_exit_codes(self):
        self.write("index.html", '<a href="#">Top</a>')
        command = [sys.executable, "-B", str(SCRIPT), str(self.root)]
        success = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertIn("link check passed", success.stdout)
        self.write("index.html", '<img src="missing.png">')
        failure = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(failure.returncode, 1)
        self.assertIn("index.html:1:1:", failure.stderr)
        self.assertIn("missing file: missing.png", failure.stderr)
        self.assertNotIn("Traceback", failure.stderr)


if __name__ == "__main__":
    unittest.main()
