"""State persistence layer (DynamoDB with automatic local in-memory fallback)."""

from price_gym.storage.store import StateStore, get_state_store

__all__ = ["StateStore", "get_state_store"]
