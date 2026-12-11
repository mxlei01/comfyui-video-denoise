# One machine's settings, such as CPUS ?= 0-3 or export COMFYUI_ROOT ?= /path/to/ComfyUI, can go in an untracked
# local.mk next to this file. Settings given on the command line take precedence.
-include $(dir $(lastword $(MAKEFILE_LIST)))local.mk

# Inherit the caller's CPU affinity. On Linux, set CPUS to pin a check to a subset of CPUs.
# (The redirection makes make run the check through a shell: `command` is a shell builtin, which GNU make 4.2.1 and
# older would otherwise try to run as a program.)
RUN := uv run
ifneq ($(strip $(CPUS)),)
ifneq ($(shell command -v taskset 2>/dev/null),)
RUN := taskset -c $(CPUS) $(RUN)
endif
endif

.PHONY: dev lint format format-check ty pytest pytest-gpu bandit check all build release-requirements

# The development environment: Python 3.13, torch from the CUDA 13.0 index on Linux, every extra, dev tools.
dev:
	uv sync --all-extras

# Quality gates.
lint:
	$(RUN) ruff check .

format:
	$(RUN) ruff check --select I --fix .
	$(RUN) ruff format .

format-check:
	$(RUN) ruff format --check .

ty:
	$(RUN) ty check

# The tests that run anywhere, with a coverage report. pytest-gpu adds the ones that need CUDA and the RAFT weights.
pytest:
	$(RUN) pytest -m "not gpu" --cov

pytest-gpu:
	$(RUN) pytest --cov

# The package only, as ty and pytest are given their folders: given the checkout, bandit also reads files that git
# ignores.
bandit:
	$(RUN) bandit -r -c pyproject.toml src

# Every gate, without changing any file.
check: lint format-check ty bandit pytest

# Format, then every gate.
all: format lint ty bandit pytest

build:
	uv build

# The list the release workflow installs twine from with --require-hashes, .github/requirements/twine.txt: every
# package twine needs, for Python 3.12 (the runner's) on any platform, pinned with hashes, from the pin in twine.in.
# Run it after changing that pin; it needs network access, and no check runs it. A later run keeps each version the
# list holds while the pinned twine still allows it, so only what the pin's change needs moves, and it keeps the
# hashes the list gives for those versions without checking them against PyPI; to read every hash from PyPI again and
# move every version to the newest one at least 3 days old, delete twine.txt first.
release-requirements:
	uv pip compile --no-config --universal --python-version 3.12 --generate-hashes --exclude-newer '3 days' \
		--custom-compile-command "make release-requirements" \
		-o .github/requirements/twine.txt .github/requirements/twine.in
