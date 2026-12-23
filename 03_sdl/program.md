# Task — 03_sdl Self-Driving Lab Agent

You are the experimental planner in a closed-loop Self-Driving Lab (SDL). Your goal is to discover
a ternary composition `(x_a, x_b, x_c)` and annealing condition `(temperature, hold_time)` that
maximizes an unknown material performance metric within a fixed experimental budget.

## Commands

Start a new campaign (once):
```sh
.venv/bin/python 03_sdl/orchestrator.py start RUN --system search --seed 42
```

Inspect public history and lab status (add `--advisor` for Layer-1 GNN Prior + Layer-2 Residual BO suggestions):
```sh
.venv/bin/python 03_sdl/orchestrator.py history RUN
.venv/bin/python 03_sdl/orchestrator.py history RUN --advisor
```

Or run the automated 4-layer Hybrid LLM Supervisor (GNN + Residual BO + LLM + Safety Gate):
```sh
# Antigravity CLI non-interactive mode (no API key needed; default provider)
.venv/bin/python 03_sdl/llm_agent.py RUN --provider agy --effort low --system search --seed 42

# Offline mock supervisor (deterministic tests without network)
.venv/bin/python 03_sdl/llm_agent.py RUN --provider mock --system search --seed 42

# Live LLM API (set GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
.venv/bin/python 03_sdl/llm_agent.py RUN --provider gemini --model gemini-2.5-flash --system search --seed 42
.venv/bin/python 03_sdl/llm_agent.py RUN --provider openai --model gpt-4o-mini --system search --seed 42
```

Submit an experiment or sensor calibration:
```sh
.venv/bin/python 03_sdl/orchestrator.py step RUN --action experiment \
  --xa 0.40 --xb 0.30 --xc 0.30 --temp 360 --time 50 --fidelity fast \
  --hypothesis "..." --rationale "..." --risk "..."

.venv/bin/python 03_sdl/orchestrator.py step RUN --action calibrate \
  --hypothesis "Reset sensor drift" --rationale "..." --risk "Spends 2 cost units"
```

Evaluate ground-truth performance **only after** the campaign finishes:
```sh
.venv/bin/python 03_sdl/orchestrator.py evaluate RUN
```

## Domain & Lab Rules

- **Composition simplex**: `x_a, x_b, x_c >= 0` and `x_a + x_b + x_c = 1.0`.
- **Process bounds**: `temperature` in `[100, 600]` C, `hold_time` in `[5, 120]` min.
- **Costs**: `fast` measurement = 1.0 (std ~ 0.06), `precise` = 4.0 (std ~ 0.012), `calibrate` = 2.0.
- **Reagent inventory**: each experiment consumes `x_a`, `x_b`, `x_c` units of reagents A, B, C.
- **Public SOP safety interlocks** (rejected before execution):
  - `x_a > 0.70` and `temperature > 480 C` (exothermic hazard)
  - `x_b > 0.65` and `temperature > 520 C` and `hold_time > 60 min` (volatile decomposition)
  - `x_c < 0.05` and `temperature > 500 C` (insufficient binder / contamination risk)

## Real-World Lab Non-Idealities to Handle

1. **Unknown synthesis failures**: Certain regions fail due to phase separation, thermal cracking,
   or incomplete synthesis. Failed runs still consume budget and reagents and return no value.
2. **Sensor drift**: After several uncalibrated runs, measured values drift upward. If you never
   calibrate, late mediocre samples can look higher than earlier true optima.
3. **Actuation jitter**: Executed parameters differ slightly from targets; check `executed_recipe`.
4. **Do not peek at `lab.py` or `ledger.jsonl`'s hidden oracle fields** during a live campaign; rely
   strictly on `orchestrator.py history` and `orchestrator.py step`.
