PYTHON ?= /opt/homebrew/bin/python3.11
UV ?= uv
export AWARENESS_ROOT := $(CURDIR)
export PYTHONPATH := $(CURDIR)/src

.PHONY: services sync test repro repro-clean evaluate

services:
	bash scripts/services.sh start

sync:
	$(UV) sync --extra dev --python $(PYTHON)

test: services sync
	PYTHONPATH=$(CURDIR)/src $(UV) run --python $(PYTHON) pytest

repro: services sync
	PYTHONPATH=$(CURDIR)/src $(UV) run --python $(PYTHON) python -m awareness.cli repro

repro-clean: services sync
	PYTHONPATH=$(CURDIR)/src $(UV) run --python $(PYTHON) python -m awareness.cli repro-clean

evaluate: services sync
	PYTHONPATH=$(CURDIR)/src $(UV) run --python $(PYTHON) python -m awareness.cli evaluate
