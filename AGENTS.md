# Project Rules: Distribution Intelligence & Inventory Optimization Engine

## Architecture & Modularity
- Keep data pipeline, forecasting, optimization, simulation, and UI strictly separated under `src/` and `app/`.
- Read all paths, hyperparameters, and LP weights from `config.yaml`. Never hardcode them.
- Always use `pathlib.Path` for file paths so the codebase runs identically on Linux and Windows. Never use `os.system` or Linux-only shell commands.

## Strict Data Contracts (.parquet)
All modules must produce and consume these exact schemas:
1. `sales_history.parquet`: `date`, `store_id`, `sku_id`, `units_sold`, `unit_price`, `promo_flag`
2. `warehouse_inventory.parquet`: `warehouse_id`, `sku_id`, `batch_id`, `quantity_on_hand`, `expiry_date`
3. `transport_matrix.parquet`: `warehouse_id`, `store_id`, `cost_per_unit`, `lead_time_days`, `route_capacity`
4. `forecasts.parquet`: `date`, `store_id`, `sku_id`, `p10`, `p50`, `p90` (for point models, set p10 = p50 = p90)
5. `dispatch_plan.parquet`: `warehouse_id`, `batch_id`, `store_id`, `sku_id`, `ship_qty`

## ML & Math Guardrails
- **Time-Series Splits:** NEVER use random `train_test_split`. Always split strictly chronologically by `date`.
- **No Data Leakage:** Lag and rolling features must be shifted strictly backward in time (`.shift(1)` or greater).
- **Linear Programming:** Keep all `PuLP` constraints strictly linear. Always index shipment decision variables by `(warehouse_id, store_id, sku_id, batch_id)` to enforce FEFO.
- **Testing:** Every core module must have a corresponding `pytest` file in `tests/`.
