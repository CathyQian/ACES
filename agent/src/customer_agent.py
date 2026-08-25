import json
from enum import StrEnum
from typing import Optional

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from agent.src.core.mllm import LMMAgent
from agent.src.core.tools import (
    ClickProductInput,
    ClickProductTool,
    NoPurchaseTool,
    PurchaseProductInput,
    PurchaseProductTool,
    ValidTools,
)
from agent.src.typedefs import EngineParams
from experiments.personas import CustomerPersona
from experiments.views import ListingProductView, ProductDetailView


class SimulationMode(StrEnum):
    CTR_ONLY = "ctr_only"
    PURCHASE_ONLY = "purchase_only"
    CTR_AND_PURCHASE = "ctr_and_purchase"


class CustomerSimulationResult(BaseModel):
    clicked_products: list[ClickProductInput] = Field(default_factory=list)
    purchased_product: Optional[PurchaseProductInput] = None
    no_purchase_reason: Optional[str] = None
    raw_responses: list[AIMessage] = Field(default_factory=list)


class CustomerAgent:
    def __init__(
        self,
        engine_params: EngineParams,
        persona: CustomerPersona,
        max_clicks: int = 1,
        mock: bool = False,
    ):
        self.engine_params = engine_params
        self.persona = persona
        self.max_clicks = max_clicks
        self.mock = mock

    async def run(
        self,
        *,
        query: str,
        mode: SimulationMode,
        listing_products: list[ListingProductView],
        detail_products: list[ProductDetailView],
    ) -> CustomerSimulationResult:
        if self.mock:
            return self._mock_result(mode, listing_products, detail_products)

        result = CustomerSimulationResult()

        clicked_ids: set[str] = set()
        if mode in {SimulationMode.CTR_ONLY, SimulationMode.CTR_AND_PURCHASE}:
            click_response = await self._run_click_stage(query, listing_products)
            result.raw_responses.append(click_response)
            result.clicked_products.extend(self._extract_clicks(click_response))
            clicked_ids = {click.product_id for click in result.clicked_products}

        if mode in {SimulationMode.PURCHASE_ONLY, SimulationMode.CTR_AND_PURCHASE}:
            purchase_candidates = detail_products
            if mode == SimulationMode.CTR_AND_PURCHASE and clicked_ids:
                purchase_candidates = [
                    product
                    for product in detail_products
                    if product.product_id in clicked_ids
                ]
            purchase_response = await self._run_purchase_stage(
                query, purchase_candidates
            )
            result.raw_responses.append(purchase_response)
            purchase, no_purchase_reason = self._extract_purchase(purchase_response)
            result.purchased_product = purchase
            result.no_purchase_reason = no_purchase_reason

        return result

    async def _run_click_stage(
        self, query: str, listing_products: list[ListingProductView]
    ) -> AIMessage:
        agent = LMMAgent(
            engine_params=self.engine_params,
            system_prompt=self._system_prompt(),
            tools=[ClickProductTool()],
        )
        agent.add_message(
            text_content=self._click_prompt(query, listing_products),
            role="user",
        )
        return await agent.aget_response()

    async def _run_purchase_stage(
        self, query: str, detail_products: list[ProductDetailView]
    ) -> AIMessage:
        agent = LMMAgent(
            engine_params=self.engine_params,
            system_prompt=self._system_prompt(),
            tools=[PurchaseProductTool(), NoPurchaseTool()],
        )
        agent.add_message(
            text_content=self._purchase_prompt(query, detail_products),
            role="user",
        )
        return await agent.aget_response()

    def _system_prompt(self) -> str:
        return (
            "You simulate a realistic e-commerce customer. Stay consistent with "
            "this customer persona and use the provided tool for the final action.\n\n"
            f"Persona: {self.persona.display_name}\n{self.persona.prompt}"
        )

    def _click_prompt(
        self, query: str, listing_products: list[ListingProductView]
    ) -> str:
        product_json = json.dumps(
            [product.model_dump(mode="json") for product in listing_products],
            indent=2,
        )
        return (
            f"You are viewing a listing page for: {query}.\n"
            "Only use listing-page signals such as thumbnail image URL, title, "
            "price, discount, ratings, review counts, badges, sponsored status, "
            "and position. Do not assume detail-page information.\n"
            f"Click up to {self.max_clicks} product(s) you would inspect. "
            "If you would click only one, call the click_product tool once.\n\n"
            f"Products:\n{product_json}"
        )

    def _purchase_prompt(
        self, query: str, detail_products: list[ProductDetailView]
    ) -> str:
        product_json = json.dumps(
            [product.model_dump(mode="json") for product in detail_products],
            indent=2,
        )
        return (
            f"You are evaluating product detail information for: {query}.\n"
            "Use the richer detail-page data available here, including images, "
            "description, benefits, specs, availability, price, rating, and "
            "review count. Purchase one product only if this persona would buy it; "
            "otherwise use no_purchase.\n\n"
            f"Products:\n{product_json}"
        )

    def _extract_clicks(self, response: AIMessage) -> list[ClickProductInput]:
        clicks = []
        for tool_call in response.tool_calls[: self.max_clicks]:
            if tool_call["name"] == ValidTools.CLICK_PRODUCT:
                clicks.append(ClickProductInput.model_validate(tool_call["args"]))
        return clicks

    def _extract_purchase(
        self, response: AIMessage
    ) -> tuple[Optional[PurchaseProductInput], Optional[str]]:
        for tool_call in response.tool_calls:
            if tool_call["name"] == ValidTools.PURCHASE_PRODUCT:
                return (
                    PurchaseProductInput.model_validate(tool_call["args"]),
                    None,
                )
            if tool_call["name"] == ValidTools.NO_PURCHASE:
                return None, str(tool_call["args"].get("reason", ""))
        return None, "Model did not call purchase_product or no_purchase."

    def _mock_result(
        self,
        mode: SimulationMode,
        listing_products: list[ListingProductView],
        detail_products: list[ProductDetailView],
    ) -> CustomerSimulationResult:
        result = CustomerSimulationResult()
        if mode in {SimulationMode.CTR_ONLY, SimulationMode.CTR_AND_PURCHASE}:
            click_target = self._best_listing_product(listing_products)
            if click_target:
                result.clicked_products.append(
                    ClickProductInput(
                        product_id=click_target.product_id,
                        product_title=click_target.title,
                        click_reason="Mock customer clicked the strongest listing candidate.",
                        click_probability=0.75,
                    )
                )

        if mode in {SimulationMode.PURCHASE_ONLY, SimulationMode.CTR_AND_PURCHASE}:
            purchase_target = self._best_detail_product(detail_products)
            if purchase_target:
                result.purchased_product = PurchaseProductInput(
                    product_id=purchase_target.product_id,
                    product_title=purchase_target.title,
                    purchase_reason="Mock customer purchased the strongest detail candidate.",
                    purchase_probability=0.65,
                )
            else:
                result.no_purchase_reason = "No detail products were available."
        return result

    @staticmethod
    def _best_listing_product(
        listing_products: list[ListingProductView],
    ) -> Optional[ListingProductView]:
        if not listing_products:
            return None
        return max(
            listing_products,
            key=lambda product: (
                product.rating or 0,
                product.rating_count or 0,
                -(product.price or 0),
            ),
        )

    @staticmethod
    def _best_detail_product(
        detail_products: list[ProductDetailView],
    ) -> Optional[ProductDetailView]:
        if not detail_products:
            return None
        return max(
            detail_products,
            key=lambda product: (
                product.rating or 0,
                product.rating_count or 0,
                -(product.price or 0),
            ),
        )
