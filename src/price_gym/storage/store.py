"""DynamoDB state store with automatic local in-memory fallback for dev & tests."""

from __future__ import annotations

import os
import time
from decimal import Decimal
from typing import Any

from price_gym.api.schemas import GuardrailConfig, RepricingAuditRecord


def _to_dynamodb(value: Any) -> Any:
    """Recursively convert Python floats into Decimals for DynamoDB serialization."""
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamodb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb(v) for v in value]
    return value


def _from_dynamodb(value: Any) -> Any:
    """Recursively convert DynamoDB Decimals back into standard Python ints/floats."""
    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)
    if isinstance(value, dict):
        return {k: _from_dynamodb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamodb(v) for v in value]
    return value


class StateStore:
    """Single-table state store for guardrail configs, audit logs, and rate limits.

    Uses Amazon DynamoDB (`pk`, `sk`) when `DYNAMODB_TABLE_NAME` is configured and
    `boto3` is available; otherwise falls back seamlessly to an in-memory store.
    """

    PK_CONFIG = "CONFIG"
    SK_GUARDRAILS = "GUARDRAILS"
    PK_AUDIT = "AUDIT"
    PK_RATELIMIT = "RATELIMIT"
    SK_FLASH_SALE = "FLASH_SALE"

    def __init__(
        self,
        table_name: str | None = None,
        region_name: str | None = None,
    ) -> None:
        self.table_name = table_name or os.environ.get("DYNAMODB_TABLE_NAME")
        self.region_name = region_name or os.environ.get("AWS_REGION", "us-east-1")
        self._table: Any | None = None

        # In-memory fallback state for local dev and unit tests
        self._memory_config: GuardrailConfig = GuardrailConfig()
        self._memory_audits: list[dict[str, Any]] = []
        self._memory_flash_sale_ts: float = 0.0

        if self.table_name:
            try:
                import boto3  # type: ignore[import-untyped]

                dynamodb = boto3.resource("dynamodb", region_name=self.region_name)
                self._table = dynamodb.Table(self.table_name)
            except Exception:
                self._table = None

    @property
    def backend(self) -> str:
        """Return active storage backend identifier ('dynamodb' or 'memory')."""
        return "dynamodb" if self._table is not None else "memory"

    def get_guardrail_config(self) -> GuardrailConfig:
        """Retrieve current guardrail configuration (defaults if not yet persisted)."""
        if self._table is None:
            return self._memory_config.model_copy()

        resp = self._table.get_item(
            Key={"pk": self.PK_CONFIG, "sk": self.SK_GUARDRAILS}
        )
        item = resp.get("Item")
        if not item:
            return GuardrailConfig()

        clean = _from_dynamodb(item)
        return GuardrailConfig(
            shadow_mode=bool(clean.get("shadow_mode", True)),
            min_margin_pct=float(clean.get("min_margin_pct", 0.15)),
            max_daily_change_pct=float(clean.get("max_daily_change_pct", 0.15)),
        )

    def save_guardrail_config(self, config: GuardrailConfig) -> GuardrailConfig:
        """Persist updated guardrail configuration."""
        if self._table is None:
            self._memory_config = config.model_copy()
            return self._memory_config.model_copy()

        item = {
            "pk": self.PK_CONFIG,
            "sk": self.SK_GUARDRAILS,
            **config.model_dump(),
        }
        self._table.put_item(Item=_to_dynamodb(item))
        return config.model_copy()

    def append_audit_record(self, record: RepricingAuditRecord) -> RepricingAuditRecord:
        """Store an immutable repricing audit record keyed by timestamp and SKU."""
        payload = record.model_dump()
        if self._table is None:
            self._memory_audits.append(payload)
            return record

        sk = f"{record.timestamp}#{record.sku}"
        item = {"pk": self.PK_AUDIT, "sk": sk, **payload}
        self._table.put_item(Item=_to_dynamodb(item))
        return record

    def list_audit_records(self, limit: int = 50) -> list[RepricingAuditRecord]:
        """Return the latest `limit` repricing audit records (newest first)."""
        if self._table is None:
            ordered = sorted(
                self._memory_audits,
                key=lambda r: (r["timestamp"], r["sku"]),
                reverse=True,
            )[:limit]
            return [RepricingAuditRecord(**r) for r in ordered]

        from boto3.dynamodb.conditions import Key  # type: ignore[import-untyped]

        resp = self._table.query(
            KeyConditionExpression=Key("pk").eq(self.PK_AUDIT),
            ScanIndexForward=False,
            Limit=limit,
        )
        items = [_from_dynamodb(i) for i in resp.get("Items", [])]
        records: list[RepricingAuditRecord] = []
        for item in items:
            item.pop("pk", None)
            item.pop("sk", None)
            records.append(RepricingAuditRecord(**item))
        return records

    def check_and_update_flash_sale_cooldown(
        self, cooldown_seconds: int = 30, now: float | None = None
    ) -> tuple[bool, float]:
        """Enforce a global cooldown for simulated flash sales.

        Returns:
            (allowed, retry_after_seconds). If allowed is True, the timestamp is updated.
        """
        current_ts = float(now if now is not None else time.time())

        if self._table is None:
            elapsed = current_ts - self._memory_flash_sale_ts
            if self._memory_flash_sale_ts > 0.0 and elapsed < cooldown_seconds:
                return False, round(cooldown_seconds - elapsed, 2)
            self._memory_flash_sale_ts = current_ts
            return True, 0.0

        resp = self._table.get_item(
            Key={"pk": self.PK_RATELIMIT, "sk": self.SK_FLASH_SALE}
        )
        item = resp.get("Item")
        last_ts = (
            float(_from_dynamodb(item.get("last_triggered_epoch", 0.0)))
            if item
            else 0.0
        )
        elapsed = current_ts - last_ts
        if last_ts > 0.0 and elapsed < cooldown_seconds:
            return False, round(cooldown_seconds - elapsed, 2)

        self._table.put_item(
            Item=_to_dynamodb(
                {
                    "pk": self.PK_RATELIMIT,
                    "sk": self.SK_FLASH_SALE,
                    "last_triggered_epoch": current_ts,
                }
            )
        )
        return True, 0.0


_default_store: StateStore | None = None


def get_state_store() -> StateStore:
    """Return a singleton StateStore instance for the current process."""
    global _default_store
    if _default_store is None:
        _default_store = StateStore()
    return _default_store
