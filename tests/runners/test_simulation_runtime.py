from unittest.mock import Mock, patch

import pandas as pd
import pytest

from agent.src.customer_agent import CustomerAgent, SimulationMode
from agent.src.typedefs import EngineParams, EngineType
from experiments.config import ExperimentData
from experiments.personas import CustomerPersona
from experiments.runners.simulation_runtime import SimulationRuntime
from experiments.views import build_detail_views, build_listing_views


@pytest.fixture
def sample_behavior_experiment() -> ExperimentData:
    return ExperimentData(
        query="dog food",
        experiment_label="control",
        experiment_number=1,
        dataset_name="test_dataset",
        experiment_df=pd.DataFrame(
            [
                {
                    "id": "p1",
                    "title": "Budget Dog Food",
                    "image_url": "https://example.com/1.jpg",
                    "price": 12.0,
                    "original_price": 15.0,
                    "rating": 4.1,
                    "rating_count": 100,
                    "sponsored": False,
                    "assigned_position": 1,
                },
                {
                    "id": "p2",
                    "title": "Premium Dog Food",
                    "image_url": "https://example.com/2.jpg",
                    "price": 25.0,
                    "original_price": 25.0,
                    "rating": 4.8,
                    "rating_count": 500,
                    "sponsored": True,
                    "assigned_position": 2,
                },
            ]
        ),
    )


@pytest.fixture
def sample_persona() -> CustomerPersona:
    return CustomerPersona(
        id="balanced",
        display_name="Balanced Customer",
        prompt="Balance price, quality, and social proof.",
    )


@pytest.fixture
def sample_engine() -> EngineParams:
    return EngineParams(
        engine_type=EngineType.OPENAI,
        model="gpt-4o",
        display_name="GPT-4o",
        api_key="test-key",
    )


def test_listing_view_uses_listing_level_fields(sample_behavior_experiment):
    views = build_listing_views(sample_behavior_experiment)

    assert len(views) == 2
    assert views[0].product_id == "p1"
    assert views[0].discount == "20% off"
    assert views[0].thumbnail_image_url == "https://example.com/1.jpg"


def test_detail_view_can_filter_to_clicked_products(sample_behavior_experiment):
    views = build_detail_views(sample_behavior_experiment, product_ids={"p2"})

    assert len(views) == 1
    assert views[0].product_id == "p2"
    assert views[0].images == ["https://example.com/2.jpg"]


@pytest.mark.asyncio
async def test_mock_customer_agent_ctr_and_purchase(
    sample_behavior_experiment, sample_engine, sample_persona
):
    agent = CustomerAgent(sample_engine, sample_persona, mock=True)

    result = await agent.run(
        query=sample_behavior_experiment.query,
        mode=SimulationMode.CTR_AND_PURCHASE,
        listing_products=build_listing_views(sample_behavior_experiment),
        detail_products=build_detail_views(sample_behavior_experiment),
    )

    assert [click.product_id for click in result.clicked_products] == ["p2"]
    assert result.purchased_product is not None
    assert result.purchased_product.product_id == "p2"


@pytest.mark.asyncio
async def test_simulation_runtime_writes_behavior_outputs(
    tmp_path, sample_behavior_experiment, sample_engine, sample_persona
):
    loader = Mock()
    loader.dataset_name = "test_dataset"
    loader.dataset_path = None
    loader.screenshots_dir = None
    loader.experiments_iter.return_value = iter([sample_behavior_experiment])

    with patch(
        "experiments.runners.simulation_runtime.ExperimentLoader",
        return_value=loader,
    ):
        runtime = SimulationRuntime(
            engine_params_list=[sample_engine],
            personas=[sample_persona],
            simulation_mode=SimulationMode.CTR_AND_PURCHASE,
            experiment_count_limit=1,
            mock=True,
            output_dir_override=str(tmp_path / "run"),
            hf_dataset_name="test/dataset",
            hf_subset="rating",
        )
        await runtime.run()

    behavior_files = list(runtime.run_output_dir.rglob("behavior_data.csv"))
    assert len(behavior_files) == 1

    behavior_df = pd.read_csv(behavior_files[0])
    assert behavior_df["impressed"].sum() == 2
    assert behavior_df["clicked"].sum() == 1
    assert behavior_df["purchased"].sum() == 1
    assert (runtime.run_output_dir / "behavior_aggregated_data.csv").exists()
    assert (runtime.run_output_dir / "behavior_summary.csv").exists()


@pytest.mark.asyncio
async def test_simulation_runtime_dry_run_skips_outputs(
    tmp_path, sample_behavior_experiment, sample_engine, sample_persona
):
    loader = Mock()
    loader.dataset_name = "test_dataset"
    loader.dataset_path = None
    loader.screenshots_dir = None
    loader.experiments_iter.return_value = iter([sample_behavior_experiment])

    with patch(
        "experiments.runners.simulation_runtime.ExperimentLoader",
        return_value=loader,
    ):
        runtime = SimulationRuntime(
            engine_params_list=[sample_engine],
            personas=[sample_persona],
            simulation_mode=SimulationMode.CTR_ONLY,
            dry_run=True,
            output_dir_override=str(tmp_path / "dry_run"),
            hf_dataset_name="test/dataset",
            hf_subset="rating",
        )
        await runtime.run()

    assert not list(runtime.run_output_dir.rglob("behavior_data.csv"))
