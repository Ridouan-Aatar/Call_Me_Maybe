UV = python3 -m uv
PYTHON = $(UV) run python3
SRC = src

VENV = .venv

CACHE_DIR = .uv_cache
HF_CACHE = .huggingface_cache

FUNCTIONS_DEF ?= data/input/functions_definition.json
INPUT         ?= data/input/function_calling_tests.json
OUTPUT        ?= data/output/function_calls.json

install:
	pip install uv --quiet
	$(UV) sync --cache-dir $(CACHE_DIR)

run:
	$(PYTHON) -m $(SRC) \
		--functions_definition $(FUNCTIONS_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT)

run_smol:
	$(PYTHON) -m $(SRC) \
		--functions_definition $(FUNCTIONS_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT) \
		--use_smol

debug:
	$(PYTHON) -m pdb -m $(SRC) \
		--functions_definition $(FUNCTIONS_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT)

debug_smol:
	$(PYTHON) -m pdb -m $(SRC) \
		--functions_definition $(FUNCTIONS_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT) \ 
		--use_smol

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -name "*.pyc" -delete


fclean: clean
	find . -type d -name output -exec rm -rf {} +
	rm -rf $(VENV)
	rm -rf $(CACHE_DIR)
	rm -rf $(HF_CACHE)

lint:
	$(PYTHON) -m flake8 $(SRC)
	$(PYTHON) -m mypy $(SRC) --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(PYTHON) -m flake8 $(SRC)
	$(PYTHON) -m mypy $(SRC) --strict

.PHONY: install run debug clean lint lint-strict fclean
