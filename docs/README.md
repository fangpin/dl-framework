# 文档维护

在线阅读：<https://fangpin.github.io/dl-framework/>。

文档内容来自[飞书原文](https://bytedance.larkoffice.com/wiki/PzAYwzN6Oi2vpEkAmuoclGFfnrf)。本站沿用 [llm-infer-book](https://github.com/fangpin/llm-infer-book) 的 Sphinx + MyST + Read the Docs 主题，将 Markdown 按一级标题拆成章节。正文和图片保存在仓库中，GitHub Actions 构建时不访问飞书。

## 本地构建

文档环境独立于框架的 C++ / CUDA 构建，需要 Python 3.11 或更新版本。

在仓库根目录执行：

```bash
make -f doc.mk docs-install
make -f doc.mk docs
make -f doc.mk docs-serve
```

默认预览地址为 <http://127.0.0.1:8000/>。可以通过 `DOCS_PORT=8001` 更换端口，通过 `PYTHON=python3.12` 指定安装环境时使用的 Python。依赖版本见 [requirements-docs.txt](../requirements-docs.txt)。

`docs` 会执行文档工具测试、严格 Sphinx 构建和本地链接检查。它不会重新同步飞书内容，也不需要飞书登录。构建产物写入 `docs/_build/html`，不要提交该目录。

## 更新飞书内容

同步需要安装并授权 `lark-cli`。只构建现有文档时，不需要安装它。

```bash
npm install -g @larksuite/cli
lark-cli auth login --scope "docx:document:readonly wiki:wiki:readonly board:whiteboard:node:read"
make -f doc.mk docs-sync
make -f doc.mk docs
```

也可以传入本地 Markdown：

```bash
make -f doc.mk docs-sync FROM=/path/to/document.md
```

`FROM` 只跳过正文获取；如果 Markdown 中仍有飞书图片或画板，同步时仍需登录下载。同步范围为指定 Wiki 节点的正文，不递归导入子文档。

画板按 SVG 导出，构建时无需飞书登录。脚本支持飞书图片和独立画板块，遇到内嵌电子表格、多维表格或不支持的资源会报错，避免悄悄漏掉内容。

同步脚本管理 [首页](source/index.md)、[章节](source/chapters/) 和 [图片](source/assets/images/)。不要直接在这些生成文件中长期维护内容，否则下次同步会覆盖修改。[Sphinx 配置](source/conf.py) 和本说明不由同步脚本生成。

下载或转换失败时，脚本会报错，不会用缺失图片的结果覆盖现有正文。完整飞书响应缓存在 `.cache/lark/`，不应提交；公开文档不包含评论或登录凭证。

同步后请检查改动，确认原文、代码和公式没有丢失，并确认内容及图片允许公开，再提交生成的文档。飞书原文更新不会自动出现在 Pages 上，需要重新同步并推送。

## 发布 GitHub Pages

在 GitHub 仓库 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。

[部署工作流](../.github/workflows/docs.yml) 会在推送到 `master` 或 `main` 后构建和发布，也支持手动触发。Pull Request 只构建验证，不发布站点。无需配置飞书 token 或应用密钥。

站点地址为 <https://fangpin.github.io/dl-framework/>。Sphinx 使用相对链接，配置中的 `html_baseurl` 指向这个项目子路径。若迁移仓库，需要同时修改 [Sphinx 配置](source/conf.py)、两个 README 的站点入口及[链接检查器](../doc_scripts/check_docs.py) 中的项目路径。

正文图片随站点发布；数学公式由 MathJax 渲染，浏览器需要能访问 jsDelivr CDN。
