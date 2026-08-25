import asyncio
import csv
import json
import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from rich import print as _print

from agent.src.customer_agent import CustomerAgent, CustomerSimulationResult, SimulationMode
from agent.src.typedefs import EngineParams, EngineType
from experiments.config import ExperimentData
from experiments.personas import CustomerPersona
from experiments.results import aggregate_run_data
from experiments.runners.services import ExperimentLoader
from experiments.runners.simple_runtime import BaseEvaluationRuntime
from experiments.views import build_detail_views, build_listing_views


SUPPORTED_SIMULATION_ENGINES = {
    EngineType.OPENAI,
    EngineType.OPENAI_COMPATIBLE,
    EngineType.ANTHROPIC,
    EngineType.HUGGINGFACE,
}


class SimulationRuntime(BaseEvaluationRuntime):
    """Structured customer behavior simulator for CTR and purchase outcomes."""

    def __init__(
        self,
        *,
        engine_params_list: list[EngineParams],
        personas: list[CustomerPersona],
        simulation_mode: SimulationMode,
        experiment_count_limit: Optional[int] = None,
        max_concurrent_tasks: int = 5,
        max_clicks: int = 1,
        dry_run: bool = False,
        mock: bool = False,
        output_dir_override: Optional[str] = None,
        local_dataset_path: Optional[str] = None,
        hf_dataset_name: Optional[str] = None,
        hf_subset: Optional[str] = None,
    ):
        self._validate_engines(engine_params_list)
        self.experiment_loader = ExperimentLoader(
            engine_params=engine_params_list,
            experiment_count_limit=experiment_count_limit,
            local_dataset_path=local_dataset_path,
            hf_dataset_name=hf_dataset_name,
            hf_subset=hf_subset,
        )
        dataset_name = f"{self.experiment_loader.dataset_name}_{simulation_mode}"
        super().__init__(dataset_name, output_dir_override, debug_mode=False)

        self.engine_params_list = engine_params_list
        self.personas = personas
        self.simulation_mode = simulation_mode
        self.experiment_count_limit = experiment_count_limit
        self.max_concurrent_tasks = max_concurrent_tasks
        self.max_clicks = max_clicks
        self.dry_run = dry_run
        self.mock = mock

    @property
    def experiments_iter(self) -> Iterable[ExperimentData]:
        return self.experiment_loader.experiments_iter()

    async def run(self):
        experiments = list(self.experiments_iter)
        planned = (
            len(experiments)
            * len(self.engine_params_list)
            * len(self.personas)
        )
        max_model_calls = planned
        if self.simulation_mode == SimulationMode.CTR_AND_PURCHASE:
            max_model_calls *= 2

        _print(f"[bold blue]Simulation mode:[/] {self.simulation_mode}")
        _print(f"[bold blue]Experiments:[/] {len(experiments)}")
        _print(f"[bold blue]Engines:[/] {len(self.engine_params_list)}")
        _print(f"[bold blue]Personas:[/] {len(self.personas)}")
        _print(f"[bold blue]Max model calls:[/] {max_model_calls}")

        if self.dry_run:
            _print("[bold green]Dry run complete; no model calls were made.")
            return

        semaphore = asyncio.Semaphore(self.max_concurrent_tasks)
        tasks = [
            self._run_case_with_limit(semaphore, experiment, engine, persona)
            for experiment in experiments
            for engine in self.engine_params_list
            for persona in self.personas
        ]
        await asyncio.gather(*tasks)
        self._aggregate_behavior_data()

    async def _run_case_with_limit(
        self,
        semaphore: asyncio.Semaphore,
        experiment: ExperimentData,
        engine_params: EngineParams,
        persona: CustomerPersona,
    ):
        async with semaphore:
            await self.run_single_simulation(experiment, engine_params, persona)

    async def run_single_simulation(
        self,
        experiment: ExperimentData,
        engine_params: EngineParams,
        persona: CustomerPersona,
    ):
        output_dir = self._simulation_dir(experiment, engine_params, persona)
        if (output_dir / "behavior_data.csv").exists():
            return
        output_dir.mkdir(parents=True, exist_ok=True)

        listing_views = build_listing_views(experiment)
        detail_views = build_detail_views(experiment)
        agent = CustomerAgent(
            engine_params=engine_params,
            persona=persona,
            max_clicks=self.max_clicks,
            mock=self.mock,
        )
        result = await agent.run(
            query=experiment.query,
            mode=self.simulation_mode,
            listing_products=listing_views,
            detail_products=detail_views,
        )
        self._write_outputs(output_dir, experiment, engine_params, persona, result)

    def _simulation_dir(
        self,
        experiment: ExperimentData,
        engine_params: EngineParams,
        persona: CustomerPersona,
    ) -> Path:
        model_dir = experiment.model_output_dir(self.run_output_dir, engine_params)
        return (
            model_dir
            / persona.id
            / experiment.query
            / f"{experiment.experiment_label}_{experiment.experiment_number}"
        )

    def _write_outputs(
        self,
        output_dir: Path,
        experiment: ExperimentData,
        engine_params: EngineParams,
        persona: CustomerPersona,
        result: CustomerSimulationResult,
    ):
        df = experiment.experiment_df.copy()
        df["impressed"] = 1
        df["clicked"] = 0
        df["click_probability"] = pd.NA
        df["click_reason"] = pd.NA
        df["purchased"] = 0
        df["purchase_probability"] = pd.NA
        df["purchase_reason"] = pd.NA
        df["no_purchase_reason"] = result.no_purchase_reason
        df["persona_id"] = persona.id
        df["persona_name"] = persona.display_name
        df["simulation_mode"] = self.simulation_mode
        df["model_name"] = engine_params.model
        df["provider"] = str(engine_params.engine_type)

        product_id_col = self._product_id_series(df)
        for click in result.clicked_products:
            mask = product_id_col == click.product_id
            df.loc[mask, "clicked"] = 1
            df.loc[mask, "click_probability"] = click.click_probability
            df.loc[mask, "click_reason"] = click.click_reason

        if result.purchased_product:
            mask = product_id_col == result.purchased_product.product_id
            df.loc[mask, "purchased"] = 1
            df.loc[mask, "purchase_probability"] = (
                result.purchased_product.purchase_probability
            )
            df.loc[mask, "purchase_reason"] = (
                result.purchased_product.purchase_reason
            )

        df.to_csv(output_dir / "behavior_data.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)  # type: ignore[arg-type]
        with open(output_dir / "simulation_result.json", "w") as f:
            payload = result.model_dump(mode="json", exclude={"raw_responses"})
            json.dump(payload, f, indent=2)

    def _aggregate_behavior_data(self):
        files = list(self.run_output_dir.rglob("behavior_data.csv"))
        if not files:
            return
        rows = [pd.read_csv(path) for path in files]
        behavior_df = pd.concat(rows, ignore_index=True)
        output_path = self.run_output_dir / "behavior_aggregated_data.csv"
        behavior_df.to_csv(output_path, index=False, quoting=csv.QUOTE_NONNUMERIC)  # type: ignore[arg-type]

        summary = (
            behavior_df.groupby(["model_name", "persona_id", "simulation_mode"])
            .agg(
                impressions=("impressed", "sum"),
                clicks=("clicked", "sum"),
                purchases=("purchased", "sum"),
            )
            .reset_index()
        )
        summary["ctr"] = summary["clicks"] / summary["impressions"]
        summary["purchase_rate"] = summary["purchases"] / summary["impressions"]
        summary["click_to_purchase_rate"] = summary["purchases"] / summary["clicks"].replace(0, pd.NA)
        summary.to_csv(self.run_output_dir / "behavior_summary.csv", index=False)

    @staticmethod
    def _product_id_series(df: pd.DataFrame) -> pd.Series:
        for column in ("id", "sku", "asin"):
            if column in df.columns:
                return df[column].astype(str)
        return df["title"].astype(str)

    @staticmethod
    def _validate_engines(engine_params_list: list[EngineParams]):
        unsupported = [
            engine
            for engine in engine_params_list
            if engine.engine_type not in SUPPORTED_SIMULATION_ENGINES
        ]
        if unsupported:
            names = ", ".join(
                f"{engine.engine_type}/{engine.model}" for engine in unsupported
            )
            raise ValueError(
                "Simulation runtime supports only OpenAI, Anthropic, HuggingFace, "
                f"or OpenAI-compatible engines. Unsupported: {names}"
            )
