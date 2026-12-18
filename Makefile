.PHONY: setup smoke check pilot task-check grpo-smoke sft dev compare-dev grpo comparison controls panel heldout
SEED ?= 41
MANIFEST ?= runs/adapters.json
M4 := results/milestone-4
PANELS := $(addprefix $(M4)/,dev test ood_count ood_style)

setup:
	uv sync --locked

smoke:
	uv run python -m seeing.data smoke

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

pilot:
	uv run modal run modal_app.py::pilot

task-check:
	uv run modal run modal_app.py::task_check

grpo-smoke:
	uv run modal run modal_app.py::train --method grpo_smoke

sft grpo:
	uv run modal run modal_app.py::train --method $@ --seed $(SEED)

comparison:
	uv run modal run modal_app.py::comparison --sft "$(SFT)" --grpo "$(GRPO)"

controls:
	uv run modal run modal_app.py::controls

panel heldout:
	uv run modal run modal_app.py::$@ --manifest "$(MANIFEST)"

.PHONY: audit-panel report-panel
audit-panel:
	mkdir -p runs
	uv run python scripts/adapters.py results/milestone-2/sft results/milestone-3/grpo $(M4)/training/* --out runs/verify-manifest.json
	cmp runs/verify-manifest.json $(M4)/adapters.json
	uv run python scripts/audit.py $(PANELS)

report-panel:
	uv run python scripts/panel_report.py $(PANELS)

dev:
	uv run modal run modal_app.py::dev --adapter "$(ADAPTER)"

compare-dev:
	uv run python scripts/compare_dev.py results/milestone-2/dev/base.jsonl results/milestone-2/dev/sft.jsonl

.PHONY: report
report:
	uv run report/figures.py
	latexmk -cd -pdf -halt-on-error -interaction=nonstopmode -outdir=build report/main.tex
	cp report/build/main.pdf report/seeing-or-guessing.pdf
