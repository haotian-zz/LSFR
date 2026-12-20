# Shortcuts around docker compose. `make help` lists them.
COMPOSE ?= docker compose
DATASET ?= musique

.PHONY: help build test smoke tables reproduce reproduce-all shell clean

help:
	@echo "make build          build the image"
	@echo "make test           unit tests (no downloads)"
	@echo "make smoke          end-to-end run on a toy corpus, CPU is enough"
	@echo "make tables         print every table of the paper from results/"
	@echo "make reproduce      GPU: LSFR and Top-70 on one dataset (DATASET=musique)"
	@echo "make reproduce-all  GPU: the same on all three datasets"
	@echo "make shell          a shell inside the image"

build:
	$(COMPOSE) build lsfr

test: build
	$(COMPOSE) run --rm test

smoke: build
	$(COMPOSE) run --rm smoke

tables: build
	$(COMPOSE) run --rm tables

reproduce: build
	$(COMPOSE) run --rm reproduce $(DATASET)

reproduce-all: build
	$(COMPOSE) run --rm reproduce hotpotqa 2wiki musique

shell: build
	$(COMPOSE) run --rm shell

clean:
	rm -rf workspace/outputs
