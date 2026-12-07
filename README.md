# Distribution Intelligence & Inventory Optimization Engine

An AI-driven demand forecasting and constrained linear optimization engine for perishable FMCG supply chains. It decouples demand uncertainty modeling (XGBoost) from operational dispatch decisions (FEFO-Constrained Linear Programming) to minimize transport costs, stockouts, and expiry waste.

## Architecture

1. **Data & Feature Pipeline (`src/data_pipeline/`)**: Generates/ingests daily SKU-store sales, batch-level warehouse inventory with expiry dates, and logistics matrices; engineers strictly backward-shifted lag and rolling features (zero data leakage).
2. **Forecasting Layer (`src/forecasting/`)**: Modular `BaseForecaster` interface currently powered by a global `XGBRegressor` with chronological train/test splits and recursive 7-day horizon forecasting.
3. **Optimization & Risk Layer (`src/optimization/`)**:
   - **Risk Engine**: Computes Days of Cover to flag stockout and expiry risks.
   - **FEFO-LP Solver (`PuLP`)**: Optimizes warehouse-to-store batch shipments while enforcing First-Expired, First-Out (FEFO) ordering, route/storage capacities, and hard shelf-life feasibility blocks.
4. **What-If Simulator & Dashboard (`src/simulation/`, `app/dashboard.py`)**: Interactive Streamlit + Plotly interface to simulate demand spikes, warehouse outages, and freight cost changes against a naive equal-split baseline.

## Benchmark Results (MVP)

| KPI | FEFO LP | Naive Baseline | Delta |
| :--- | :---: | :---: | :---: |
| **Total Objective Cost** | 3,076,756 | 3,229,794 | **-153,038** |
| **Fill Rate (%)** | 63.01% | 61.93% | **+1.08 pts** |
| **Expiry Waste Units** | 553 | 1,777 | **-1,224 (-68.9%)** |
| **Expired in Transit** | **0** | 3,539 | **-3,539 (-100%)** |

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Run the full pipeline
uv run python -m src.data_pipeline.generator
uv run python -m src.data_pipeline.preprocessor
uv run python -m src.forecasting.xgboost_model
uv run python -m src.optimization.risk_engine
uv run python -m src.optimization.lp_optimizer

# 3. Run the test suite
uv run pytest -v

# 4. Launch the interactive dashboard
uv run streamlit run app/dashboard.py
