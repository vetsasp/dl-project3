.PHONY: setup smoke check pilot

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
