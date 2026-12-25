"""Shopify Admin GraphQL API client with AWS SSM support and local demo fallback."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Literal

import httpx

from price_gym.api.schemas import ShopifyProduct

logger = logging.getLogger(__name__)

_PLACEHOLDER_DOMAINS = {"", "your-dev-store.myshopify.com"}
_PLACEHOLDER_TOKENS = {"", "shpat_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"}

_PRODUCTS_QUERY = """
query GetProducts($first: Int!) {
  products(first: $first) {
    edges {
      node {
        id
        title
        variants(first: 5) {
          edges {
            node {
              id
              sku
              price
              inventoryQuantity
              inventoryItem {
                id
                unitCost {
                  amount
                }
              }
            }
          }
        }
      }
    }
  }
}
"""

_BULK_UPDATE_PRICE_MUTATION = """
mutation ProductVariantsBulkUpdate($productId: ID!, $variants: [ProductVariantsBulkInput!]!) {
  productVariantsBulkUpdate(productId: $productId, variants: $variants) {
    productVariants {
      id
      price
    }
    userErrors {
      field
      message
    }
  }
}
"""

_LOCATIONS_QUERY = """
query GetPrimaryLocation {
  locations(first: 1) {
    edges {
      node {
        id
      }
    }
  }
}
"""

_ADJUST_INVENTORY_MUTATION = """
mutation InventoryAdjustQuantities($input: InventoryAdjustQuantitiesInput!) {
  inventoryAdjustQuantities(input: $input) {
    userErrors {
      field
      message
    }
  }
}
"""


def _default_demo_products() -> list[ShopifyProduct]:
    """Realistic seasonal catalog used when Shopify credentials are not configured."""
    return [
        ShopifyProduct(
            product_id="gid://shopify/Product/1001",
            variant_id="gid://shopify/ProductVariant/2001",
            inventory_item_id="gid://shopify/InventoryItem/3001",
            title="Alpine Insulated Winter Parka",
            sku="PG-PARKA-001",
            current_price=62.00,
            unit_cost=25.00,
            inventory_quantity=310,
            initial_inventory=500,
            rolling_7d_demand=6.4,
            comp_price=60.50,
        ),
        ShopifyProduct(
            product_id="gid://shopify/Product/1002",
            variant_id="gid://shopify/ProductVariant/2002",
            inventory_item_id="gid://shopify/InventoryItem/3002",
            title="Merino Trail Running Hoodie",
            sku="PG-HOODIE-002",
            current_price=58.00,
            unit_cost=24.00,
            inventory_quantity=185,
            initial_inventory=500,
            rolling_7d_demand=7.8,
            comp_price=61.00,
        ),
        ShopifyProduct(
            product_id="gid://shopify/Product/1003",
            variant_id="gid://shopify/ProductVariant/2003",
            inventory_item_id="gid://shopify/InventoryItem/3003",
            title="All-Weather Commuter Shell",
            sku="PG-SHELL-003",
            current_price=64.50,
            unit_cost=26.50,
            inventory_quantity=420,
            initial_inventory=500,
            rolling_7d_demand=4.2,
            comp_price=59.00,
        ),
    ]


def _load_ssm_parameter(name: str, region_name: str) -> str | None:
    """Fetch a SecureString parameter from AWS SSM Parameter Store."""
    try:
        import boto3  # type: ignore[import-untyped]

        ssm = boto3.client("ssm", region_name=region_name)
        resp = ssm.get_parameter(Name=name, WithDecryption=True)
        return str(resp["Parameter"]["Value"]).strip()
    except Exception as exc:
        logger.warning("Failed to fetch SSM parameter %s: %s", name, exc)
        return None


class ShopifyClient:
    """Shopify Admin GraphQL API client with graceful mock demo mode fallback."""

    def __init__(
        self,
        store_domain: str | None = None,
        admin_token: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        api_version: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_version = api_version or os.environ.get("SHOPIFY_API_VERSION", "2025-01")
        self._http_client = http_client
        self._demo_products: list[ShopifyProduct] = _default_demo_products()
        self._token_expires_at: float = 0.0

        domain = store_domain if store_domain is not None else os.environ.get("SHOPIFY_STORE_DOMAIN", "")
        token = admin_token if admin_token is not None else os.environ.get("SHOPIFY_ADMIN_TOKEN", "")
        cid = client_id if client_id is not None else os.environ.get("SHOPIFY_CLIENT_ID", "")
        csec = client_secret if client_secret is not None else os.environ.get("SHOPIFY_CLIENT_SECRET", "")

        # Fall back to AWS SSM Parameter Store when running inside AWS Lambda
        in_aws = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or os.environ.get("USE_AWS_SSM"))
        if in_aws:
            region = os.environ.get("AWS_REGION", "us-east-1")
            if domain in _PLACEHOLDER_DOMAINS:
                domain = _load_ssm_parameter("/pricegym/shopify/store_domain", region) or domain
            if token in _PLACEHOLDER_TOKENS and not (cid and csec):
                token = _load_ssm_parameter("/pricegym/shopify/admin_token", region) or token
                cid = _load_ssm_parameter("/pricegym/shopify/client_id", region) or cid
                csec = _load_ssm_parameter("/pricegym/shopify/client_secret", region) or csec

        domain = domain.strip().removeprefix("https://").removeprefix("http://").rstrip("/")
        token = token.strip()
        cid = cid.strip()
        csec = csec.strip()

        has_static_token = token not in _PLACEHOLDER_TOKENS
        has_client_creds = bool(cid and csec)

        if domain in _PLACEHOLDER_DOMAINS or not (has_static_token or has_client_creds):
            self.store_domain: str | None = None
            self.admin_token: str | None = None
            self.client_id: str | None = None
            self.client_secret: str | None = None
            self.mode: Literal["live", "demo"] = "demo"
            logger.info("Shopify credentials not configured; running in safe demo mode.")
        else:
            self.store_domain = domain
            self.admin_token = token if has_static_token else None
            self.client_id = cid if has_client_creds else None
            self.client_secret = csec if has_client_creds else None
            self.mode = "live"

    @property
    def graphql_url(self) -> str:
        if not self.store_domain:
            raise RuntimeError("Shopify store_domain is not configured.")
        return f"https://{self.store_domain}/admin/api/{self.api_version}/graphql.json"

    def _get_access_token(self) -> str:
        """Return a valid Admin API token, exchanging client_credentials if needed."""
        if self.admin_token and (
            not self.client_id or time.time() < self._token_expires_at - 60.0
        ):
            return self.admin_token

        if not (self.store_domain and self.client_id and self.client_secret):
            raise RuntimeError("No valid Shopify Admin token or Client Credentials configured.")

        oauth_url = f"https://{self.store_domain}/admin/oauth/access_token"
        payload = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "client_credentials",
        }
        if self._http_client is not None:
            resp = self._http_client.post(oauth_url, json=payload)
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(oauth_url, json=payload)

        resp.raise_for_status()
        body = resp.json()
        access_token = str(body["access_token"])
        expires_in = float(body.get("expires_in", 86400))
        self.admin_token = access_token
        self._token_expires_at = time.time() + expires_in
        logger.info("Obtained Shopify Admin API token via client_credentials (expires_in=%.0fs).", expires_in)
        return access_token

    def _post_graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute an authenticated Shopify Admin GraphQL request."""
        if not self.store_domain or self.mode != "live":
            raise RuntimeError("Cannot call Shopify GraphQL API in demo mode.")

        token = self._get_access_token()
        headers = {
            "X-Shopify-Access-Token": token,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables

        if self._http_client is not None:
            resp = self._http_client.post(self.graphql_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(self.graphql_url, json=payload, headers=headers)

        resp.raise_for_status()
        body: dict[str, Any] = resp.json()
        if body.get("errors"):
            raise RuntimeError(f"Shopify GraphQL error: {body['errors']}")
        return body.get("data", {})

    def fetch_products(self, limit: int = 20) -> list[ShopifyProduct]:
        """Fetch live Shopify products/variants or return demo catalog."""
        if self.mode == "demo":
            return [p.model_copy() for p in self._demo_products[:limit]]

        data = self._post_graphql(_PRODUCTS_QUERY, {"first": limit})
        products: list[ShopifyProduct] = []

        for edge in data.get("products", {}).get("edges", []):
            node = edge.get("node", {})
            product_id = str(node.get("id", ""))
            title = str(node.get("title", "Untitled SKU"))
            for v_edge in node.get("variants", {}).get("edges", []):
                v_node = v_edge.get("node", {})
                variant_id = str(v_node.get("id", ""))
                sku = str(v_node.get("sku") or variant_id.rsplit("/", 1)[-1])
                price = float(v_node.get("price", 60.0))
                inv_qty = int(v_node.get("inventoryQuantity", 0))
                inv_item = v_node.get("inventoryItem") or {}
                inv_item_id = inv_item.get("id")
                unit_cost_raw = (inv_item.get("unitCost") or {}).get("amount")
                unit_cost = float(unit_cost_raw) if unit_cost_raw is not None else round(price * 0.42, 2)

                products.append(
                    ShopifyProduct(
                        product_id=product_id,
                        variant_id=variant_id,
                        inventory_item_id=str(inv_item_id) if inv_item_id else None,
                        title=title,
                        sku=sku,
                        current_price=round(price, 2),
                        unit_cost=round(unit_cost, 2),
                        inventory_quantity=max(inv_qty, 0),
                        initial_inventory=max(500, inv_qty),
                        rolling_7d_demand=6.5,
                        comp_price=round(price, 2),
                    )
                )
        return products

    def update_variant_price(
        self, product_id: str, variant_id: str, new_price: float
    ) -> dict[str, Any]:
        """Update a Shopify product variant's price via productVariantsBulkUpdate."""
        rounded = round(float(new_price), 2)

        if self.mode == "demo":
            for idx, prod in enumerate(self._demo_products):
                if prod.variant_id == variant_id:
                    updated = prod.model_copy(update={"current_price": rounded})
                    self._demo_products[idx] = updated
                    return {"variant_id": variant_id, "price": f"{rounded:.2f}", "mode": "demo"}
            raise KeyError(f"Demo variant '{variant_id}' not found.")

        data = self._post_graphql(
            _BULK_UPDATE_PRICE_MUTATION,
            {
                "productId": product_id,
                "variants": [{"id": variant_id, "price": f"{rounded:.2f}"}],
            },
        )
        result = data.get("productVariantsBulkUpdate", {})
        user_errors = result.get("userErrors") or []
        if user_errors:
            raise RuntimeError(f"Shopify price update rejected: {user_errors}")
        return result

    def adjust_inventory(
        self, sku: str | None = None, delta: int = -15
    ) -> tuple[ShopifyProduct, ShopifyProduct]:
        """Adjust inventory for a target SKU (default: first SKU) and return (before, after)."""
        products = self.fetch_products()
        if not products:
            raise RuntimeError("No products available to adjust inventory.")

        target = next((p for p in products if sku and p.sku == sku), products[0])
        before = target.model_copy()
        new_qty = max(0, target.inventory_quantity + int(delta))
        actual_delta = new_qty - target.inventory_quantity

        if self.mode == "demo":
            for idx, prod in enumerate(self._demo_products):
                if prod.variant_id == target.variant_id:
                    after = prod.model_copy(update={"inventory_quantity": new_qty})
                    self._demo_products[idx] = after
                    return before, after
            raise KeyError(f"Demo SKU '{target.sku}' not found.")

        if not target.inventory_item_id:
            raise RuntimeError(f"SKU '{target.sku}' is missing inventory_item_id.")

        loc_data = self._post_graphql(_LOCATIONS_QUERY)
        loc_edges = loc_data.get("locations", {}).get("edges", [])
        if not loc_edges:
            raise RuntimeError("No Shopify fulfillment location found for inventory adjustment.")
        location_id = str(loc_edges[0]["node"]["id"])

        adj_data = self._post_graphql(
            _ADJUST_INVENTORY_MUTATION,
            {
                "input": {
                    "reason": "correction",
                    "name": "available",
                    "changes": [
                        {
                            "delta": actual_delta,
                            "inventoryItemId": target.inventory_item_id,
                            "locationId": location_id,
                        }
                    ],
                }
            },
        )
        user_errors = adj_data.get("inventoryAdjustQuantities", {}).get("userErrors") or []
        if user_errors:
            raise RuntimeError(f"Shopify inventory adjustment rejected: {user_errors}")

        after = target.model_copy(update={"inventory_quantity": new_qty})
        return before, after


_default_shopify_client: ShopifyClient | None = None


def get_shopify_client() -> ShopifyClient:
    """Return a singleton ShopifyClient instance for the current process."""
    global _default_shopify_client
    if _default_shopify_client is None:
        _default_shopify_client = ShopifyClient()
    return _default_shopify_client
