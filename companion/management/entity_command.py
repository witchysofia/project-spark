"""Shared mixin for entity-scoped Django management commands (`--entity` / `--all-entities`).

In single-entity mode (default when `entities/registry.json` does not exist):
- Commands execute cleanly with `entity_context(None)` without requiring any extra flags.

In multi-entity mode (`entities/registry.json` present with >=1 entities):
- Requires `--entity <slug|alias|id>` OR `--all-entities` (refuses ambiguous unscoped runs).
- Wraps each entity execution cleanly inside `with entity_context(ctx):`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from django.core.management.base import CommandError

from companion.entities import (
    EntityContext,
    entity_context,
    is_multi_entity_mode,
    list_entities,
    resolve_entity,
)


class EntityScopedCommandMixin:
    """Mixin adding `--entity` and `--all-entities` flags to entity-scoped `BaseCommand`s."""

    def add_entity_arguments(self, parser: Any) -> None:
        parser.add_argument(
            "--entity",
            dest="entity",
            default="",
            help=(
                "Target entity slug, alias, or entity_id "
                "(required in multi-entity mode unless --all-entities is set)."
            ),
        )
        parser.add_argument(
            "--all-entities",
            dest="all_entities",
            action="store_true",
            default=False,
            help="Run this command sequentially across every enabled entity in multi-entity mode.",
        )

    def resolve_entity_targets(self, options: dict[str, Any]) -> list[EntityContext | None]:
        raw_entity = str(options.get("entity") or "").strip()
        all_entities = bool(options.get("all_entities", False))

        if raw_entity and all_entities:
            raise CommandError("Specify either --entity <slug> or --all-entities, not both.")

        if raw_entity:
            ctx = resolve_entity(raw_entity)
            if ctx is None:
                raise CommandError(f"Unknown entity {raw_entity!r} in entities/registry.json.")
            return [ctx]

        if all_entities:
            if not is_multi_entity_mode():
                return [None]
            targets = list_entities(enabled_only=True)
            if not targets:
                raise CommandError("No enabled entities found in entities/registry.json.")
            return targets

        if is_multi_entity_mode():
            available = ", ".join(e.slug for e in list_entities(enabled_only=True))
            raise CommandError(
                "Multi-entity mode is active. Pass --entity <slug> or --all-entities "
                f"(available: {available or 'none'})."
            )
        return [None]

    def run_for_entities(
        self,
        options: dict[str, Any],
        callback: Callable[[EntityContext | None], Any],
    ) -> list[Any]:
        targets = self.resolve_entity_targets(options)
        results: list[Any] = []
        for ctx in targets:
            if ctx is not None and hasattr(self, "stdout"):
                self.stdout.write(f"=== Entity: {ctx.slug} ({ctx.entity_id}) ===")
            with entity_context(ctx):
                results.append(callback(ctx))
        return results
