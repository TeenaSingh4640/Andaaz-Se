"""Storage abstraction over DynamoDB (Live AWS / LocalStack) and in-memory dicts (unit tests)."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Any, Protocol


def _to_ddb(val: Any) -> Any:
    """Recursively convert Python floats to Decimal for boto3 DynamoDB."""
    if isinstance(val, float):
        return Decimal(str(val))
    if isinstance(val, dict):
        return {k: _to_ddb(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_to_ddb(v) for v in val]
    return val


def _from_ddb(val: Any) -> Any:
    """Recursively convert DynamoDB Decimals back to int/float for JSON & Pydantic."""
    if isinstance(val, Decimal):
        return int(val) if val % 1 == 0 else float(val)
    if isinstance(val, dict):
        return {k: _from_ddb(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_from_ddb(v) for v in val]
    return val

from boto3.dynamodb.conditions import Attr, Key

from backend.shared.aws_clients import make_dynamodb_resource
from backend.shared.config import AppConfig, load_config


class RecipeStore(Protocol):
    def save_recipe(self, item: dict[str, Any]) -> None: ...
    def get_recipe(self, recipe_id: str) -> dict[str, Any] | None: ...
    def list_recipes(self, owner_id: str | None = None) -> list[dict[str, Any]]: ...
    def update_recipe(self, recipe_id: str, updates: dict[str, Any]) -> None: ...
    def save_moment(self, item: dict[str, Any]) -> None: ...
    def get_moments(self, recipe_id: str) -> list[dict[str, Any]]: ...
    def get_moment(self, recipe_id: str, moment_id: str) -> dict[str, Any] | None: ...
    def save_dadi_unit(self, item: dict[str, Any]) -> None: ...
    def get_dadi_units(self, family_id: str) -> list[dict[str, Any]]: ...
    def get_custom_folders(self, family_id: str) -> list[str]: ...
    def save_custom_folders(self, family_id: str, folders: list[str]) -> None: ...
    def delete_recipe_data(self, recipe_id: str) -> None: ...


class InMemoryRecipeStore:
    """Fast deterministic store for unit tests and local demo fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.recipes: dict[str, dict[str, Any]] = {}
        self.moments: dict[str, dict[str, dict[str, Any]]] = {}
        self.dadi_units: dict[str, dict[str, dict[str, Any]]] = {}
        self.custom_folders: dict[str, list[str]] = {}

    def save_recipe(self, item: dict[str, Any]) -> None:
        with self._lock:
            self.recipes[item["recipe_id"]] = dict(item)

    def get_recipe(self, recipe_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self.recipes.get(recipe_id)
            return dict(rec) if rec else None

    def list_recipes(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [
                dict(r)
                for r in self.recipes.values()
                if owner_id is None or r.get("owner_id") == owner_id
            ]
            items.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
            return items

    def update_recipe(self, recipe_id: str, updates: dict[str, Any]) -> None:
        with self._lock:
            rec = self.recipes.setdefault(recipe_id, {"recipe_id": recipe_id})
            rec.update(updates)

    def save_moment(self, item: dict[str, Any]) -> None:
        with self._lock:
            rec_moments = self.moments.setdefault(item["recipe_id"], {})
            rec_moments[item["moment_id"]] = dict(item)

    def get_moments(self, recipe_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(m) for m in self.moments.get(recipe_id, {}).values()]

    def get_moment(self, recipe_id: str, moment_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self.moments.get(recipe_id, {}).get(moment_id)
            return dict(m) if m else None

    def save_dadi_unit(self, item: dict[str, Any]) -> None:
        with self._lock:
            fam = self.dadi_units.setdefault(item["family_id"], {})
            fam[item["unit_name"]] = dict(item)

    def get_dadi_units(self, family_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(u) for u in self.dadi_units.get(family_id, {}).values()]

    def get_custom_folders(self, family_id: str) -> list[str]:
        with self._lock:
            return list(self.custom_folders.get(family_id, []))

    def save_custom_folders(self, family_id: str, folders: list[str]) -> None:
        with self._lock:
            seen: list[str] = []
            for f in folders:
                clean = f.strip()
                if clean and clean not in seen:
                    seen.append(clean)
            self.custom_folders[family_id] = seen

    def delete_recipe_data(self, recipe_id: str) -> None:
        with self._lock:
            self.recipes.pop(recipe_id, None)
            self.moments.pop(recipe_id, None)


class DynamoRecipeStore:
    """DynamoDB-backed store for LocalStack and live AWS."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.cfg = config or load_config()
        ddb = make_dynamodb_resource(self.cfg)
        self.recipes_table = ddb.Table(self.cfg.recipes_table)
        self.moments_table = ddb.Table(self.cfg.moments_table)
        self.dadi_units_table = ddb.Table(self.cfg.dadi_units_table)

    def save_recipe(self, item: dict[str, Any]) -> None:
        self.recipes_table.put_item(Item=_to_ddb(item))

    def get_recipe(self, recipe_id: str) -> dict[str, Any] | None:
        resp = self.recipes_table.get_item(Key={"recipe_id": recipe_id})
        item = resp.get("Item")
        return _from_ddb(item) if item else None

    def list_recipes(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        if owner_id is not None:
            resp = self.recipes_table.scan(
                FilterExpression=Attr("owner_id").eq(owner_id)
            )
        else:
            resp = self.recipes_table.scan()
        items = [_from_ddb(r) for r in resp.get("Items", [])]
        items.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        return items

    def update_recipe(self, recipe_id: str, updates: dict[str, Any]) -> None:
        if not updates:
            return
        expr_parts = []
        names: dict[str, str] = {}
        values: dict[str, Any] = {}
        for idx, (k, v) in enumerate(updates.items()):
            nk = f"#k{idx}"
            vk = f":v{idx}"
            names[nk] = k
            values[vk] = _to_ddb(v)
            expr_parts.append(f"{nk} = {vk}")
        self.recipes_table.update_item(
            Key={"recipe_id": recipe_id},
            UpdateExpression="SET " + ", ".join(expr_parts),
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
        )

    def save_moment(self, item: dict[str, Any]) -> None:
        self.moments_table.put_item(Item=_to_ddb(item))

    def get_moments(self, recipe_id: str) -> list[dict[str, Any]]:
        resp = self.moments_table.query(
            KeyConditionExpression=Key("recipe_id").eq(recipe_id)
        )
        return [_from_ddb(m) for m in resp.get("Items", [])]

    def get_moment(self, recipe_id: str, moment_id: str) -> dict[str, Any] | None:
        resp = self.moments_table.get_item(
            Key={"recipe_id": recipe_id, "moment_id": moment_id}
        )
        item = resp.get("Item")
        return _from_ddb(item) if item else None

    def save_dadi_unit(self, item: dict[str, Any]) -> None:
        self.dadi_units_table.put_item(Item=_to_ddb(item))

    def get_dadi_units(self, family_id: str) -> list[dict[str, Any]]:
        resp = self.dadi_units_table.query(
            KeyConditionExpression=Key("family_id").eq(family_id)
        )
        return [
            _from_ddb(item)
            for item in resp.get("Items", [])
            if item.get("unit_name") != "__custom_folders__"
        ]

    def get_custom_folders(self, family_id: str) -> list[str]:
        resp = self.dadi_units_table.get_item(
            Key={"family_id": family_id, "unit_name": "__custom_folders__"}
        )
        item = resp.get("Item") or {}
        return list(item.get("folders", []))

    def save_custom_folders(self, family_id: str, folders: list[str]) -> None:
        seen: list[str] = []
        for f in folders:
            clean = f.strip()
            if clean and clean not in seen:
                seen.append(clean)
        self.dadi_units_table.put_item(
            Item={
                "family_id": family_id,
                "unit_name": "__custom_folders__",
                "folders": seen,
            }
        )

    def delete_recipe_data(self, recipe_id: str) -> None:
        moments = self.get_moments(recipe_id)
        with self.moments_table.batch_writer() as batch:
            for m in moments:
                batch.delete_item(
                    Key={"recipe_id": recipe_id, "moment_id": m["moment_id"]}
                )
        self.recipes_table.delete_item(Key={"recipe_id": recipe_id})


_DEFAULT_STORE: RecipeStore | None = None


def get_store(store: RecipeStore | None = None) -> RecipeStore:
    global _DEFAULT_STORE
    if store is not None:
        return store
    if _DEFAULT_STORE is None:
        cfg = load_config()
        if cfg.use_mock_llm and not cfg.localstack_endpoint and cfg.recipes_table == "AndaazSeRecipes":
            # In pure local unit tests without LocalStack/AWS table env, use InMemoryRecipeStore unless overridden
            _DEFAULT_STORE = InMemoryRecipeStore()
        else:
            _DEFAULT_STORE = DynamoRecipeStore(cfg)
    return _DEFAULT_STORE


def set_default_store(store: RecipeStore | None) -> None:
    global _DEFAULT_STORE
    _DEFAULT_STORE = store
