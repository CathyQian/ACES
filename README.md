# ACES: Agentic e-CommercE Simulator

[![arXiv](https://img.shields.io/badge/arXiv-2508.02630-b31b1b.svg)](https://arxiv.org/abs/2508.02630)

ACES is a sandbox environment for studying how autonomous AI agents behave when shopping in e-commerce settings. It pairs a platform-agnostic Vision-Language Model (VLM) agent with a fully programmable mock marketplace to enable controlled experiments on AI shopping behavior.

## Overview

ACES enables researchers to:
- Test AI agents' basic rationality and instruction-following capabilities
- Measure product selection patterns and market shares under AI-mediated shopping
- Study how agents respond to platform design elements (rankings, badges, promotions)
- Examine strategic dynamics between AI buyers and sellers

The framework consists of:
- **VLM Shopping Agent**: A browser-based agent that can navigate, evaluate products, and make purchases
- **Mock E-commerce Platform**: A controllable environment with randomizable product attributes, positions, and promotional elements

## Getting Started

### Prerequisites

This project uses `uv` for dependency management and execution.

- Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/):
  
  For macOS and Linux:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
  
  For Windows (PowerShell):
  ```powershell
  irm https://astral.sh/uv/install.ps1 | iex
  ```
  
- Install dependencies:
  ```bash
  uv sync --all-packages
  ```
  
  To use the `analysis` functionality or development-dependencies:
  ```bash
  # installs BOTH dev and analysis dependencies
  uv sync --all-groups --all-packages
  
  # installs only dev
  uv sync --dev --all-packages
  ```
  
  Use the `uv sync --all-groups --all-packages` by default to install _all_ dependencies for various workflows.

- Create an `.env` file with required API keys. Use `.env.sample` as a template:
  ```bash
  cp .env.sample .env
  # Edit .env with your API keys
  ```
  
  For AWS Bedrock models, configure the following environment variables:
  - `AWS_REGION`: The AWS region where your Bedrock models are available (e.g., `us-east-1`)
  - `AWS_ACCESS_KEY_ID`: Your AWS access key ID (optional if using default credentials)
  - `AWS_SECRET_ACCESS_KEY`: Your AWS secret access key (optional if using default credentials)
  - `AWS_SESSION_TOKEN`: AWS session token for temporary credentials (optional)
  - `AWS_CREDENTIALS_PROFILE_NAME`: AWS profile name if using AWS SSO or named profiles (optional)
  
  If no AWS credentials are provided in the `.env` file, the default AWS credential chain will be used (e.g., IAM role, AWS CLI configuration, or environment variables).

## Running Experiments

### Datasets

The ACES evaluation datasets are available on Hugging Face:

- **ACE-BB Dataset:** https://huggingface.co/datasets/My-Custom-AI/ACE-BB
- **ACE-RS Dataset:** https://huggingface.co/datasets/My-Custom-AI/ACE-RS
- **ACE-SR Dataset:** https://huggingface.co/datasets/My-Custom-AI/ACE-SR

#### Dataset Configuration

When running experiments, use the `--hf-dataset` argument with one of these shorthand strings:
- `"bb"` - Choice Behavior & Biases
- `"sr"` - Seller's Reaction 
- `"rs"` - Rationality Suite

### Experiment Subsets

Use the `--subset` argument to run specific experiment types. Valid subset names depend on the dataset:

#### For "bb" (Choice Behavior & Biases):
```bash
# Run choice behavior experiments
uv run run.py --hf-dataset bb --subset choice_behavior

# Run market share experiments
uv run run.py --hf-dataset bb --subset market_share
```

#### For "sr" (Seller's Reaction):
```bash
# No subset required - runs title change experiments
uv run run.py --hf-dataset sr
```

#### For "rs" (Rationality Suite):
```bash
# Run absolute and random price experiments
uv run run.py --hf-dataset rs --subset absolute_and_random_price

# Run instruction following experiments
uv run run.py --hf-dataset rs --subset instruction_following

# Run rating experiments
uv run run.py --hf-dataset rs --subset rating

# Run relative price experiments
uv run run.py --hf-dataset rs --subset relative_price
```

### Model Selection

Use `--include` and `--exclude` to control which models are evaluated:

```bash
# Combine dataset, subset, and model selection
uv run run.py --hf-dataset rs --subset rating --include gpt-4o
```

### Runtime Types

ACERS-v1 supports two main runtime modes:

#### Screenshot Runtime (Default)
Uses pre-captured screenshots from the dataset for faster evaluation:
```bash
uv run run.py --runtime-type screenshot
```

#### Batch Runtime
Processes experiments in batches using provider-specific batch APIs:
```bash
uv run run.py --runtime-type batch
```

### Advanced Options

```bash
# Enable debug mode for detailed logging
uv run run.py --debug

# Force resubmission of batches (batch runtime only)
uv run run.py --runtime-type batch --force-submit
```

## Running Customer Behavior Simulations

ACES also includes a structured customer behavior simulator for estimating how LLM-based agents may simulate product clicks and purchases. This path is separate from the legacy screenshot choice runtime: it exposes structured listing-page fields for click simulation and richer product-detail fields for purchase simulation.

### Simulation Modes

Use `--simulation-mode` to run one of three behavior modes:

| Mode | What it simulates | Data exposed |
|------|-------------------|--------------|
| `ctr_only` | Which product a simulated customer would click | Listing-page fields: thumbnail URL, title, price, original price, discount, rating, review count, sponsored flag, badges, and position |
| `purchase_only` | Which product a simulated customer would purchase | Detail-page fields: title, brand, price, image URLs, rating, review count, description, benefits/specs when available, availability, and badges |
| `ctr_and_purchase` | Full funnel from click to purchase | Listing-page fields first, then detail-page fields for purchase evaluation |

Example dry run with no model calls:

```bash
uv run run.py \
  --simulation-mode ctr_and_purchase \
  --hf-dataset rs \
  --subset rating \
  --include gpt-4o \
  --experiment-count-limit 1 \
  --persona-limit 1 \
  --dry-run
```

Example zero-token mock run that writes behavior outputs:

```bash
uv run run.py \
  --simulation-mode ctr_and_purchase \
  --hf-dataset rs \
  --subset rating \
  --include gpt-4o \
  --experiment-count-limit 1 \
  --persona-limit 1 \
  --mock-agent
```

Example small real CTR run:

```bash
uv run run.py \
  --simulation-mode ctr_only \
  --hf-dataset rs \
  --subset rating \
  --include gpt-4o \
  --experiment-count-limit 1 \
  --persona-limit 1 \
  --max-clicks 1
```

### Personas

Customer personas are loaded from:

```text
config/personas/customer_personas.yaml
```

The default file defines 10 simulated customer types, including budget-sensitive, premium-quality, visual impulse, brand-loyal, deal-hunting, skeptical, convenience-first, spec-driven, social-proof, and balanced customers.

Use `--persona-limit` for cheap local tests:

```bash
--persona-limit 1
```

### Open Source Models

For local or open-source models such as Qwen, use an OpenAI-compatible endpoint and a model YAML with `engine_type: openai_compatible`:

```yaml
engine_type: openai_compatible
model: Qwen/Qwen2.5-VL-7B-Instruct
display_name: Qwen2.5-VL-7B
temperature: 0.0
base_url: http://localhost:8000/v1
api_key: dummy
```

The behavior simulator intentionally supports a narrower provider surface: OpenAI, Anthropic, Hugging Face, and OpenAI-compatible endpoints.

## Output

All experiment results are stored in the `experiment_logs/` directory, organized by dataset and model configuration. Results include:
- Detailed interaction logs and agent reasoning traces
- Final purchase decisions
- Aggregated results in `aggregated_experiment_data.csv`

Customer behavior simulation outputs are also stored under `experiment_logs/`. They include:

- `behavior_data.csv`: product-level impressions, clicks, purchases, probabilities, reasons, model, persona, and simulation mode
- `simulation_result.json`: structured per-run click/purchase result
- `behavior_aggregated_data.csv`: combined product-level behavior rows for the run
- `behavior_summary.csv`: aggregate impressions, clicks, purchases, CTR, purchase rate, and click-to-purchase rate

## Analysis

The `analysis` CLI processes experiment output data to generate summary statistics and model coefficients.

To use the `analysis` script, the `analysis` dependency group needs to be installed. Be sure to use the `uv sync --all-groups` or `uv sync --group analysis`
to install the required dependencies.

```
 Usage: analysis [OPTIONS] COMMAND [ARGS]...

 Analysis CLI for experiment data.

╭─ Options ────────────────────────────────────────────────────────────────────╮
│ --install-completion          Install completion for the current shell.      │
│ --show-completion             Show completion for the current shell, to copy │
│                               it or customize the installation.              │
│ --help                        Show this message and exit.                    │
╰──────────────────────────────────────────────────────────────────────────────╯
╭─ Commands ───────────────────────────────────────────────────────────────────╮
│ market-share        Analyze market share from a CSV file.                    │
│ choice-model        Generate a choice-model from a CSV file.                 │
│ rationality-suite   Rationality suite sanity checks                          │
╰──────────────────────────────────────────────────────────────────────────────╯
```

### Sub-command to Dataset Mapping

| Analysis Command                | Dataset                       | Subset                              |
|---------------------------------|-------------------------------|-------------------------------------|
| `market-share`                  | bb (Choice Behavior & Biases) | `market_share` or `choice_behavior` |
| `choice-model`                  | bb (Choice Behavior & Biases) | `choice_behavior`                   |
| `rationality-suite price`       | rs (Rationality Suite)        | `relative_price`                    |
| `rationality-suite rating`      | rs (Rationality Suite)        | `rating`                            |
| `rationality-suite instruction` | rs (Rationality Suite)        | `instruction_following`             |
| `rationality-suite ar_price`    | rs (Rationality Suite)        | `absolute_and_random_price`         |

### Usage Examples

```bash
# Analyze market share from bb dataset results
uv run analysis market-share experiment_logs/aggregated_experiment_data.csv

# Generate choice model coefficients
uv run analysis choice-model experiment_logs/aggregated_experiment_data.csv

# Run rationality suite sanity checks
uv run analysis rationality-suite price experiment_logs/aggregated_experiment_data.csv
uv run analysis rationality-suite rating experiment_logs/aggregated_experiment_data.csv
```

The `artifacts/analysis/` directory is the target output location of result CSV.

## Repository Layout

```
agent/          # VLM wrapper & tool interface
sandbox/        # mock storefront (Flask + HTML/CSS)
experiments/    # datasets, batching & analysis helpers
config/         # model/provider YAMLs
run.py          # experiment entry‑point
```

## Citation

If you use ACES in your research, please cite:

```bibtex
@article{allouah2025aces,
  title={What is your AI Agent buying? Evaluation, Implications and Emerging Questions for Agentic e-Commerce},
  author={Allouah, Amine and Besbes, Omar and Figueroa, Josué D and Kanoria, Yash and Kumar, Akshit},
  journal={arXiv preprint arXiv:2508.02630},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please open a GitHub issue or contact the authors through the paper correspondence information.
