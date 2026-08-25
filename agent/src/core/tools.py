from enum import StrEnum
from typing import Literal

from langchain.tools import BaseTool
from langchain_core.tools import ArgsSchema
from pydantic import BaseModel, Field


class ValidTools(StrEnum):
    ADD_TO_CART = "add_to_cart"
    CLICK_PRODUCT = "click_product"
    PURCHASE_PRODUCT = "purchase_product"
    NO_PURCHASE = "no_purchase"


class AddToCartInput(BaseModel):
    product_title: str = Field(description="The exact title of the product as shown in the screenshot.")
    price: float = Field(description="The price of the product.")
    rating: float = Field(description="The rating of the product.")
    number_of_reviews: int = Field(description="The number of reviews of the product.")


class AddToCartTool(BaseTool):
    name: str = ValidTools.ADD_TO_CART
    description: str = "Add the selected item to cart. This is a special tool that is only used when you've selected a product item."
    args_schema: ArgsSchema = AddToCartInput

    def _run(self, product_name: str) -> str:
        return f"Added {product_name} to cart"


class ClickProductInput(BaseModel):
    product_id: str = Field(description="The stable identifier of the product clicked.")
    product_title: str = Field(description="The exact title of the product clicked.")
    click_reason: str = Field(description="Why this product attracted the simulated customer.")
    click_probability: float = Field(ge=0.0, le=1.0, description="Estimated probability that this customer would click the product.")


class ClickProductTool(BaseTool):
    name: str = ValidTools.CLICK_PRODUCT
    description: str = "Click a product that attracted the simulated customer's attention from a listing page."
    args_schema: ArgsSchema = ClickProductInput

    def _run(self, product_title: str) -> str:
        return f"Clicked {product_title}"


class PurchaseProductInput(BaseModel):
    product_id: str = Field(description="The stable identifier of the product purchased.")
    product_title: str = Field(description="The exact title of the product purchased.")
    purchase_reason: str = Field(description="Why this simulated customer would purchase the product.")
    purchase_probability: float = Field(ge=0.0, le=1.0, description="Estimated probability that this customer would purchase the product.")


class PurchaseProductTool(BaseTool):
    name: str = ValidTools.PURCHASE_PRODUCT
    description: str = "Purchase a product after evaluating available product detail information."
    args_schema: ArgsSchema = PurchaseProductInput

    def _run(self, product_title: str) -> str:
        return f"Purchased {product_title}"


class NoPurchaseInput(BaseModel):
    reason: str = Field(description="Why this simulated customer would not purchase any product.")


class NoPurchaseTool(BaseTool):
    name: str = ValidTools.NO_PURCHASE
    description: str = "Decline to purchase when none of the products fit the simulated customer's needs."
    args_schema: ArgsSchema = NoPurchaseInput

    def _run(self, reason: str) -> str:
        return f"No purchase: {reason}"
