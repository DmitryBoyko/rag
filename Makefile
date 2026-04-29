COMPOSE = docker compose

.PHONY: up down logs test smoke

up:
	$(COMPOSE) --profile cpu-dev up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100

test:
	$(COMPOSE) run --rm api pytest -q

smoke:
	$(COMPOSE) --profile cpu-dev up -d --build
	$(COMPOSE) exec -T api python scripts/smoke_test.py
