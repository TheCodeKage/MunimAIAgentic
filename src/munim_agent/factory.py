"""Provider factory building InMemoryLedgerProvider or HttpLedgerProvider from MunimConfig."""

from __future__ import annotations

from munim_agent.config import MunimConfig
from munim_agent.http_provider import HttpLedgerProvider
from munim_agent.provider import ConfirmHandler, InMemoryLedgerProvider, LedgerProvider


def build_provider(
    config: MunimConfig,
    initial_users: list[str] | None = None,
    confirm_handler: ConfirmHandler | None = None,
) -> LedgerProvider:
    """Instantiate the configured LedgerProvider."""
    if config.ledger_provider == "http":
        return HttpLedgerProvider.from_yaml(config.ledger_api_config_path)
    return InMemoryLedgerProvider(
        initial_users=initial_users,
        fuzzy_match_threshold=config.fuzzy_match_threshold,
        exact_match_threshold=config.exact_match_threshold,
        confirm_handler=confirm_handler,
    )
