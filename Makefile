# IlliquidIQ - one-command build and run. `make run` is the graded entry point.
IMAGE      ?= illiquidiq
CONFIG     ?= configs/fast.yaml
GIT_SHA    := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
UV         ?= uv

.PHONY: run ui run-local test test-invariants lint bench verify clean

## Build the pinned image and run the full pipeline offline; outputs land in ./out
run:
	docker build --build-arg GIT_SHA=$(GIT_SHA) -t $(IMAGE) .
	mkdir -p out
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" $(IMAGE)

## Browser GUI (Valuation Studio) at http://127.0.0.1:8000; trains first if ./out has no usable run
ui:
	docker build --build-arg GIT_SHA=$(GIT_SHA) -t $(IMAGE) .
	mkdir -p out
	docker run --rm -it -p 127.0.0.1:8000:8000 --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" $(IMAGE) serve --config configs/fast.yaml --host 0.0.0.0

## Same pipeline without Docker (fast inner loop)
run-local:
	$(UV) run illiquidiq run-all --config $(CONFIG) --out out

test:
	$(UV) run pytest -q --cov=illiquidiq --cov-report=term-missing

test-invariants:
	$(UV) run pytest -q tests/invariants

lint:
	$(UV) run ruff check . && $(UV) run ruff format --check . && $(UV) run mypy src/illiquidiq/core

bench:
	$(UV) run python benchmarks/bench_pricing.py && $(UV) run python benchmarks/bench_engine.py

## Pre-submission gate: clean clone, timed `make run`, word count, determinism
verify:
	bash scripts/verify.sh

clean:
	rm -rf out data/generated .pytest_cache .mypy_cache .ruff_cache
