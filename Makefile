.PHONY: help up down ps logs test

COMPOSE := docker compose -f infrastructure/docker-compose.yml

help:
	@echo "Nomikos targets:"
	@echo "  make up     Auto-generate infrastructure/.env (if missing) and start the Compose stack"
	@echo "  make down   Stop and remove the Compose stack"
	@echo "  make ps     Show Compose service status"
	@echo "  make logs   Tail Compose logs"
	@echo "  make test   Run unit, export, and Hugging Face test suites"

up:
	@if [ ! -f infrastructure/.env ]; then \
		cp infrastructure/.env.compose.example infrastructure/.env; \
		python3 -c 'import pathlib, secrets; p = pathlib.Path("infrastructure/.env"); t = p.read_text(); t = t.replace("replace-with-strong-local-db-password", secrets.token_hex(16)).replace("replace-with-a-random-secret-at-least-32-characters-long", secrets.token_hex(32)).replace("replace-with-a-random-webhook-secret", secrets.token_hex(24)); p.write_text(t)'; \
		echo "Generated infrastructure/.env with local random secrets."; \
	fi
	@$(COMPOSE) up --build

down:
	@$(COMPOSE) down

ps:
	@$(COMPOSE) ps

logs:
	@$(COMPOSE) logs -f

test:
	@uv run --group test --group platform --group inference --group export pytest tests/nomikos/unit tests/inference/unit tests/export tests/hf -q
