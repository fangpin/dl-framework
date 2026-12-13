# Documentation targets are separate from the C++/CUDA build.
# Usage: make -f doc.mk docs-install docs-html
DOCS_VENV ?= .venv-docs
DOCS_PY := $(DOCS_VENV)/bin/python
PYTHON ?= python3
DOCS_PORT ?= 8000
# Pass the source URL explicitly; do not store it in the repository.
DOC ?=

.PHONY: docs-install docs-sync docs-html docs docs-test docs-serve

docs-install:
	$(PYTHON) -c 'import sys; assert sys.version_info >= (3, 11), "Python >= 3.11 is required"'
	$(PYTHON) -m venv $(DOCS_VENV)
	$(DOCS_PY) -m pip install -r requirements-docs.txt

docs-sync:
	$(DOCS_PY) doc_scripts/sync_lark_doc.py $(if $(FROM),--from-file "$(FROM)",$(if $(DOC),--doc "$(DOC)"))

docs-test:
	$(DOCS_PY) -m unittest discover -s tests/docs -v

docs-html:
	$(DOCS_PY) -m sphinx -E -b html -n -W --keep-going docs/source docs/_build/html
	$(DOCS_PY) doc_scripts/check_docs.py docs/_build/html

docs: docs-test docs-html

docs-serve: docs-html
	$(DOCS_PY) -m http.server $(DOCS_PORT) --bind 127.0.0.1 --directory docs/_build/html
