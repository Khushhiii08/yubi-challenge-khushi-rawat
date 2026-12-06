PYTHON ?= python3
SEED ?= 20261206
MODE ?= full
IMAGE ?= yubi-voice-safety:latest

.PHONY: run test bench quick docker-build docker-run

test:
	$(PYTHON) -m pytest -q

bench:
	$(PYTHON) -m src.main --mode full --seed $(SEED) --output-dir results

quick:
	$(PYTHON) -m pytest -q && $(PYTHON) -m src.main --mode quick --seed $(SEED) --output-dir results/quick

run:
	$(PYTHON) -m pytest -q && $(PYTHON) -m src.main --mode $(MODE) --seed $(SEED) --output-dir results

docker-build:
	docker build -t $(IMAGE) .

docker-run: docker-build
	docker run --rm --network=none $(IMAGE)
