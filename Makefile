# The one entrance for every command that a developer, an agent or CI runs.
#
#   make help      list the targets
#   make setup     first run on a fresh checkout
#   make check     what is quick: before every commit
#   make verify    everything: before a pull request
#
# A command is written here once. The workflows and the documents name the target, and
# tests/test_commands.py finds what goes around it. On Windows, run it in Git Bash.

.DEFAULT_GOAL := help
SHELL := /bin/bash

# NumPy would spread even small matrices over all cores, while the tests already use them.
export OPENBLAS_NUM_THREADS ?= 1

# What to test, and further options for the program that a target starts:
#   make test TESTS=src/pormake/packing ARGS="-x --durations=10"
TESTS ?=
ARGS ?=
# `PART=2/3` takes the second third of the tests.
PART ?=

SCRIPTS := .github/scripts
PYTEST := uv run pytest

.PHONY: help setup install install-lowest install-newest lock add \
	check verify format lint format-check types architecture \
	test test-browser test-network test-page browsers coverage coverage-table \
	web notebook data-nets data-bonds data-rods data-combinations check-combinations \
	data-metal-bonds data-space-groups picture site-pictures data-interface \
	data-results \
	build check-wheel version changelog stable stable-report release-check ci ci-trial ci-systems ci-checks

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@/ {printf "\n%s\n", substr($$0, 5); next} \
		/^[a-z-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

##@ Start
setup: install ## First run on a fresh checkout: dependencies and the git hook
	uvx pre-commit install

install: ## Install exactly what uv.lock says
	uv sync --locked

install-lowest: ## Install the oldest versions that pyproject.toml allows (changes uv.lock)
	uv sync --resolution lowest-direct --no-group types

install-newest: ## Install the newest versions (changes uv.lock)
	uv sync --upgrade

lock: ## Write uv.lock again after a change of pyproject.toml
	uv lock

add: ## Add a dependency: make add ARGS="--group dev NAME"
	uv add $(ARGS)

##@ Prove a change
check: lint format-check types architecture ## All that takes a minute or two

verify: check test ## All local checks that need no network after setup

format: ## Correct what ruff can correct, and format the code
	uv run ruff check --fix
	uv run ruff format

lint: ## Search for mistakes with ruff
	uv run ruff check

format-check: ## Tell what is not formatted
	uv run ruff format --check --diff

# One thread only. With several, the files come in another order every time, and some errors
# about lists that become arrays show up in some orders only.
types: ## Compare the annotations with the code
	uv run basedpyright

architecture: ## Test which part may use which, and that the Handbook is true
	$(PYTEST) tests/test_folders.py tests/test_libraries.py tests/test_outside_world.py \
		tests/test_choices.py tests/test_handbook.py tests/test_commands.py \
		src/pormake/web/tests/test_page_modules.py $(ARGS)

test: ## Run the tests that need no network (TESTS=folder PART=1/3 ARGS=options)
	$(PYTEST) -n auto $(if $(PART),--part $(PART)) $(ARGS) $(TESTS)

test-browser: ## Test 32-bit integers in Pyodide under Node
	npm --prefix $(SCRIPTS)/browser ci --ignore-scripts --no-audit --no-fund
	node $(SCRIPTS)/browser/run.mjs

test-network: ## Run the tests that fetch files of RCSR
	$(PYTEST) -m network -rs $(ARGS)

test-page: ## Test the page in a browser (BROWSER=program for another one than Chrome)
	$(if $(BROWSER),PORMAKE_TEST_BROWSER="$(BROWSER)") $(PYTEST) $(ARGS) \
		src/pormake/web/tests/test_web_page.py src/pormake/web/tests/test_web_render.py

browsers: ## Download Firefox and WebKit for test-page; it says where they are
	npx playwright install webkit firefox

coverage: ## Run all tests, slow ones included, and count the lines that they reach
	$(PYTEST) -m "not network" -n auto --durations=20 --cov=pormake --cov-report=term $(ARGS)

coverage-table: ## Print the last coverage as a table for GitHub
	@uv run coverage report --format=markdown

##@ Look at it
web: ## Open the web page
	uv run pormake web $(ARGS)

notebook: ## Open the example notebooks
	uv run --group notebook jupyter notebook example/notebook

##@ Write the data of the package again
data-nets: ## The index of the bundled nets
	uv run python $(SCRIPTS)/index_nets.py

data-bonds: ## Check bond types: ARGS="[--write] FILE..."
	uv run python $(SCRIPTS)/assign_bond_types.py $(ARGS)

data-rods: ## Add rods and sheets: ARGS="--dois dois.json --origin TEXT LIBRARY..."
	uv run python $(SCRIPTS)/add_periodic_blocks.py $(ARGS)

data-combinations: ## Build rods and sheets on their nets with their linkers: ARGS="NAME..."
	uv run python $(SCRIPTS)/try_periodic_blocks.py $(ARGS)

check-combinations: ## Whether those that could be built still can be
	uv run python $(SCRIPTS)/try_periodic_blocks.py --check $(ARGS)

data-metal-bonds: ## Print the table of metal bonds: ARGS="FOLDER --leave-out FILE..."
	@uv run python $(SCRIPTS)/measure_metal_bonds.py $(ARGS) | uv run ruff format -

data-space-groups: ## Compare the tables of space groups with pymatgen (ARGS=--write)
	uv run python $(SCRIPTS)/list_space_groups.py $(ARGS)

picture: ## Draw the picture of the README
	uv run python $(SCRIPTS)/draw_idea.py

site-pictures: ## Take the pictures of pormake.dartwork.io for the README, with Google Chrome
	uv run --with playwright python $(SCRIPTS)/shoot_site.py

data-interface: ## Record new names, options and blocks that scripts can use
	uv run python tests/interface.py

data-results: ## Record the structures that fixed inputs give, after a wanted change
	uv run python tests/results.py

##@ Release
build: ## Build the wheel and the source distribution
	uv build --clear

check-wheel: ## Use the wheel in a clean environment, away from the sources
	cd "$$(mktemp -d)" && uv run --isolated --no-project \
		--with "$$(ls "$(CURDIR)"/dist/*.whl)" \
		python "$(CURDIR)/$(SCRIPTS)/check_wheel.py"

version: ## Set the version: make version VERSION=X.Y.Z
	uv version $(VERSION)

changelog: ## Print the changelog of a version: make changelog VERSION=X.Y.Z
	@python3 $(SCRIPTS)/changelog_section.py $(VERSION)

stable: ## Measure a limit that a stable version has to reach: ARGS="builds --out FOLDER"
	uv run python $(SCRIPTS)/stable $(ARGS)

stable-report: ## Write docs/releases from what was measured: VERSION=X.Y.Z OUT=FOLDER
	python3 $(SCRIPTS)/stable/release.py report $(VERSION) $(OUT)

release-check: ## Tell whether a tag may be released: TAG=vX.Y.Z
	@version=$$(uv version --short) && if [ "$(TAG)" != "v$$version" ]; then \
		echo "error: the tag $(TAG) is not v$$version, the version in pyproject.toml" >&2; \
		exit 1; \
	fi
	@$(MAKE) --no-print-directory changelog VERSION=$(TAG:v%=%)
	@python3 $(SCRIPTS)/stable/release.py check $(TAG)

ci: ## Start all checks on GitHub by hand, macOS included: make ci BRANCH=name
	gh workflow run test.yaml --ref $(BRANCH)

ci-trial: ## Try 200 deliberate errors on GitHub: make ci-trial BRANCH=name SEED=number
	@case "$$SEED" in ""|*[!0-9]*) echo "Give a numeric trial SEED"; exit 1;; esac
	gh workflow run stable-checks.yaml --ref "$${BRANCH:?Give the branch to test}" -f seed="$$SEED" -f errors=200

ci-systems: ## Compare the five environments on a frozen branch
	gh workflow run stable-systems.yaml --ref "$${BRANCH:?Give the branch to measure}"

ci-checks: ## Measure 200 errors without a trial seed (DRAW defaults to 1)
	gh workflow run stable-checks.yaml --ref "$${BRANCH:?Give the branch to measure}" -f draw="$${DRAW:-1}" -f errors=200
