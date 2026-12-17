.PHONY: setup smoke check pilot task-check grpo-smoke sft dev compare-dev grpo comparison controls panel heldout
SEED ?= 41
MANIFEST ?= runs/adapters.json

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

dev:
	uv run modal run modal_app.py::dev --adapter "$(ADAPTER)"

compare-dev:
	uv run python scripts/compare_dev.py results/milestone-2/dev/base.jsonl results/milestone-2/dev/sft.jsonl
