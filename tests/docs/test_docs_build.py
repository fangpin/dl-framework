"""Exercise the real Sphinx configuration without network or Feishu credentials."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class DocsBuildTests(unittest.TestCase):
    def test_import_build_and_project_path_links(self):
        with tempfile.TemporaryDirectory(prefix="needle-docs-build-") as temporary:
            root = Path(temporary).resolve()
            source = root / "docs/source"
            source.mkdir(parents=True)
            shutil.copy2(ROOT / "docs/source/conf.py", source / "conf.py")
            shutil.copytree(ROOT / "docs/source/_templates", source / "_templates")
            shutil.copytree(ROOT / "doc_scripts", root / "doc_scripts", ignore=shutil.ignore_patterns("__pycache__"))
            input_file = root / "input.md"
            input_file.write_text(
                "<title>Needle 构建测试</title>\n前言。\n\n"
                "# 自动微分\n\n## 梯度\n\n"
                "$$\n\\frac{dy}{dx} = 2x\n$$\n\n"
                "```python\n# This is code, not a chapter.\nvalue.backward()\n```\n\n"
                "# 张量后端\n\n## NDArray\n\nshape 与 strides。\n\n"
                "```cmake\nif(CUDA_FOUND)\n  ...\nendif()\n```\n\n"
                '<callout emoji="📌">\n**提示**：保留公式 $x^2$。\n</callout>\n',
                encoding="utf-8",
            )
            private_source = "https://example.invalid/private-source"
            commands = [
                [sys.executable, "-B", "doc_scripts/sync_lark_doc.py", "--doc", private_source, "--from-file", str(input_file)],
                [sys.executable, "-B", "-m", "sphinx", "-b", "html", "-n", "-W", "--keep-going", "docs/source", "docs/_build/html"],
                [sys.executable, "-B", "doc_scripts/check_docs.py", "docs/_build/html"],
            ]
            for command in commands:
                result = subprocess.run(command, cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            build = root / "docs/_build/html"
            index = (build / "index.html").read_text(encoding="utf-8")
            chapter = (build / "chapters/01-chapter.html").read_text(encoding="utf-8")
            self.assertIn('lang="zh-CN"', index)
            self.assertIn("Needle 构建测试", index)
            self.assertIn("https://fangpin.github.io/dl-framework/", index)
            self.assertGreaterEqual(index.count("https://github.com/fangpin/dl-framework"), 2)
            self.assertIn("自动微分", chapter)
            self.assertIn("math notranslate", chapter)
            self.assertIn("mathjax", chapter.lower())
            self.assertIn("highlight-python", chapter)
            second = (build / "chapters/02-chapter.html").read_text(encoding="utf-8")
            self.assertIn("shape 与 strides", second)
            self.assertIn("highlight-cmake", second)
            self.assertIn("admonition", second)
            self.assertNotIn("<callout", second)
            self.assertTrue((build / "searchindex.js").is_file())
            self.assertTrue((build / "_static/css/theme.css").is_file())
            for page in build.rglob("*.html"):
                html = page.read_text(encoding="utf-8")
                self.assertNotIn(private_source, html)
                self.assertNotIn("飞书原文", html)


if __name__ == "__main__":
    unittest.main()
