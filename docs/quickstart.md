# Quick Start Guide (10 minutes)

This guide gets you from install to a working powered design quickly.

## 1) Install

```bash
# Core package
pip install lattice-doe

# Optional: CLI YAML support
pip install "lattice-doe[cli]"
```

## 2) Python quick start (contrast mode)

Create a small script and run it with `python your_script.py`.

```python
from lattice_doe import (
    find_optimal_design,
    PowerContrastConfig,
    DesignOptions,
)

formula = "~ 1 + A + B + A:B"
factors = {
    "A": ["low", "high"],
    "B": (0.0, 10.0),
}

# For this formula/factor setup, p=4 columns in X:
# [Intercept, A[T.high], B, A[T.high]:B]
power_cfg = PowerContrastConfig(
    L=[[0, 0, 1, 0]],  # test B main effect
    delta=[0.5],       # minimum detectable effect
    alpha=0.05,
    power=0.80,
    sigma=1.0,
    max_n=500,
)

opts = DesignOptions(
    auto_candidate=True,
    starts=5,
    criterion="I",      # or "D" / "A"
    random_state=42,    # must be an int
)

result = find_optimal_design(formula, factors, power_cfg, opts)

print("n:", result["report"]["n"])
print("achieved_power:", round(result["report"]["achieved_power"], 4))
print(result["design_df"].head())
```

The search tries many designs, so this can take a minute or two.

You should get:
- `result["design_df"]`: selected run table
- `result["buckets_df"]`: counts by factor-level bucket
- `result["model_matrix"]`: the model matrix used for the power calculation
- `result["report"]`: diagnostics and search metadata

## 3) CLI quick start

Generate a starter config and run:

```bash
# Print a commented template and save it to a file
lattice --template contrast > quickstart.yaml

# Edit quickstart.yaml as needed, then generate the design
lattice --config quickstart.yaml --out quickstart
```

Outputs:
- `quickstart_design.csv`
- `quickstart_buckets.csv`
- `quickstart_report.json`

## 4) Common next steps

1. Compare criteria (`"I"`, `"D"`, `"A"`): use `compare_criteria(...)`.
2. Add runs to an existing design: use `augment_design(...)`.
3. Sensitivity and MDE checks: use `power_sensitivity(...)` and `min_detectable_effect(...)`.
4. **GLM responses** (binomial/Poisson): swap `PowerContrastConfig` for `PowerGLMContrastConfig` and set `family`/`baseline`. See `lattice --template glm-binomial` for a full YAML starter.
5. **Multi-response designs**: use `find_multiresponse_design(...)` with `MultiResponseOptions` to power several responses simultaneously under a combined rule (`"min"`, `"product"`, or `"weighted_mean"`).

## 5) Streamlit web UI

The interactive web front-end lets you configure and run designs without writing code.

### Local run

```bash
# Install the package with Streamlit and Plotly
pip install "lattice-doe[app]"      # or, from a checkout: pip install -e ".[app]"

# Launch the app (opens in your browser at http://localhost:8501)
lattice-app
```

### Streamlit Community Cloud (free hosting)

1. Push this repository to GitHub (already done if you're reading this there).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository and set **Main file path** to `lattice_doe/app/app.py`.
4. Click **Deploy** — no secrets or environment variables required.

### Docker

Build and run with the included `Dockerfile`:

```bash
# Build the image (from the project root)
docker build -t lattice-doe .

# Run — app available at http://localhost:8501
docker run -p 8501:8501 lattice-doe
```

## 6) Export a shareable HTML report

After running a design you can generate a self-contained HTML file — no internet connection required, safe to email — with `generate_report()`:

```bash
# Install the report extra first
pip install "lattice-doe[report]"
```

```python
from lattice_doe import generate_report

generate_report(
    result=result,       # dict returned by find_optimal_design()
    formula=formula,
    factors=factors,
    power_cfg=power_cfg,
    output_path="./quickstart_report.html",
)
```

The report includes the configuration summary, power metrics, design table, diagnostics, and an embedded power-curve figure. For PDF output, change the extension to `.pdf` (requires `pip install "lattice-doe[report-pdf]"`). See [Shareable Reports](../README.md#shareable-reports) in the main README for all options.

## 7) If something fails

- `ValueError: power_cfg.max_n must be greater than p`:
  increase `max_n` or simplify the formula.
- `RuntimeWarning: Target power not reached`:
  the design falls short of your target. The message says which limit stopped the
  search. Raise `max_n`, increase `starts`, and/or enable `auto_candidate=True`.
- Parallel on macOS/Windows:
  put `workers > 1` calls under `if __name__ == "__main__":`.

## Where to go next

- [Examples Gallery](../examples/README.md) — six worked Jupyter notebooks with saved outputs
- [Recipes](recipes.md) — copy-paste snippets for common workflows
- [User Guide](user-guide.md) — full reference covering every power mode and interface
