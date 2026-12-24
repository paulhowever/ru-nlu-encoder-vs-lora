.PHONY: setup data test lint demo

setup:
	uv sync

data:
	uv run python -m runlu.data

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

# A small encoder on 10% of train, on CPU: download, train, print the three metrics.
demo:
	uv run python -m runlu.run --config configs/rubert-tiny2.yaml --fraction 0.1 --epochs 20 \
		--device cpu --parts test --no-write
