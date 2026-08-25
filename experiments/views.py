from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, Field

from experiments.config import ExperimentData


class ListingProductView(BaseModel):
    product_id: str
    title: str
    thumbnail_image_url: Optional[str] = None
    price: Optional[float] = None
    original_price: Optional[float] = None
    discount: Optional[str] = None
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    sponsored: bool = False
    badges: list[str] = Field(default_factory=list)
    assigned_position: Optional[int] = None


class ProductDetailView(BaseModel):
    product_id: str
    title: str
    brand: Optional[str] = None
    price: Optional[float] = None
    images: list[str] = Field(default_factory=list)
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    description: Optional[str] = None
    key_benefits: list[str] = Field(default_factory=list)
    specifications: dict[str, str] = Field(default_factory=dict)
    availability: Optional[str] = None
    badges: list[str] = Field(default_factory=list)


def _value(row: pd.Series, column: str, default: Any = None) -> Any:
    if column not in row.index:
        return default
    value = row[column]
    if pd.isna(value):
        return default
    return value


def _float_value(row: pd.Series, column: str) -> Optional[float]:
    value = _value(row, column)
    if value is None:
        return None
    if isinstance(value, str):
        value = value.replace("$", "").replace(",", "").strip()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_value(row: pd.Series, column: str) -> Optional[int]:
    value = _value(row, column)
    if value is None:
        return None
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _bool_value(row: pd.Series, column: str) -> bool:
    value = _value(row, column, False)
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes", "y"}
    return bool(value)


def _product_id(row: pd.Series) -> str:
    for column in ("id", "sku", "asin"):
        value = _value(row, column)
        if value is not None:
            return str(value)
    return str(_value(row, "title", "unknown_product"))


def _badges(row: pd.Series) -> list[str]:
    badge_columns = [
        "overall_pick",
        "best_seller",
        "limited_time",
        "discounted",
        "low_stock",
    ]
    return [column for column in badge_columns if _bool_value(row, column)]


def build_listing_views(experiment: ExperimentData) -> list[ListingProductView]:
    views = []
    for _, row in experiment.experiment_df.iterrows():
        original_price = _float_value(row, "original_price")
        price = _float_value(row, "price")
        discount = None
        if original_price is not None and price is not None and original_price > price:
            discount = f"{round((original_price - price) / original_price * 100)}% off"

        views.append(
            ListingProductView(
                product_id=_product_id(row),
                title=str(_value(row, "title", "")),
                thumbnail_image_url=_value(row, "image_url"),
                price=price,
                original_price=original_price,
                discount=discount,
                rating=_float_value(row, "rating"),
                rating_count=_int_value(row, "rating_count"),
                sponsored=_bool_value(row, "sponsored"),
                badges=_badges(row),
                assigned_position=_int_value(row, "assigned_position"),
            )
        )
    return views


def build_detail_views(
    experiment: ExperimentData, product_ids: Optional[set[str]] = None
) -> list[ProductDetailView]:
    views = []
    for _, row in experiment.experiment_df.iterrows():
        product_id = _product_id(row)
        if product_ids is not None and product_id not in product_ids:
            continue

        image_url = _value(row, "image_url")
        images = [image_url] if image_url else []
        views.append(
            ProductDetailView(
                product_id=product_id,
                title=str(_value(row, "title", "")),
                brand=_value(row, "brand"),
                price=_float_value(row, "price"),
                images=images,
                rating=_float_value(row, "rating"),
                rating_count=_int_value(row, "rating_count"),
                description=_value(row, "description"),
                key_benefits=[],
                specifications={
                    "sponsored": str(_bool_value(row, "sponsored")),
                    "assigned_position": str(_int_value(row, "assigned_position")),
                    "stock_quantity": str(_value(row, "stock_quantity", "")),
                },
                availability="low stock" if _bool_value(row, "low_stock") else None,
                badges=_badges(row),
            )
        )
    return views
