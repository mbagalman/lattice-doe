# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] — 2026-12-30

If you have sized a split-plot study with 0.2.1 or earlier, read the first entry
below: you may need more whole plots.

### Fixed

- Split-plot power with `df_method="auto"` (the default) was overstated for
  contrasts that mix whole-plot and sub-plot error, such as a hard-to-change
  factor compared at one level of an easy-to-change factor, or scenarios that
  change both kinds of factor at once. They were tested with the full sub-plot
  df and now use a Satterthwaite df. Affected studies can report lower power or
  need more whole plots, so rerun them. If a design has too few whole plots to
  test such a contrast, its power is no longer reported. Contrasts on
  hard-to-change factors alone, and effects of easy-to-change factors, are
  unchanged in ordinary designs.
- CLI: the starter files printed by `lattice --template contrast`, `glm-binomial`
  and `glm-poisson` were not valid YAML, so `lattice --config` rejected them. This
  also broke the command-line steps in the Quick Start.
- CLI: the `glm-binomial` starter file could not reach its power target within the
  500-run limit. It now compares a control and a treatment group (30% against
  about 51%), reaches 80% power and uses a smaller candidate set, so it runs faster.

### Changed

- CLI: `--out` now overrides `output.basename` in the config file. Previously
  the config value won and `--out` was ignored without a message. If you pass
  both, output files are now written to the `--out` location.

### Documentation

- User guide: document the background job endpoints (`/jobs/...`) and the
  explicit factor form for the REST API, and correct the power-curve and
  multi-response samples, several defaults, the meaning of D-efficiency and the
  Appendix A cross-references.
- README and Recipe 9: the split-plot examples now reach their power target. The
  README's YAML example had `split_plot:` inside `design:`, where the CLI ignores
  it; it is now at the top level.
- User guide, Chapter 15: the baking example tested the effect of baking time at
  an oven temperature of 0 °C. It now compares 18 and 30 minutes at 180 °C.
- Remove internal ticket numbers from docstrings, REST API descriptions and the
  web app.

## [0.2.1] — 2026-12-27

### Added

- `glm_contrast_from_scenarios` in `lattice_doe.contrasts` returns a contrast,
  effect and baseline reference row. Pass `reference` to `PowerGLMContrastConfig`
  to anchor the expected response at scenario A. Existing defaults are unchanged.
- Reports include `tolerance_note` when the search accepts a small shortfall.
  The CLI, HTML and PDF reports, Streamlit results and notebook widget display it.

### Fixed

- Split-plot R² sensitivity sweeps issue the approximation warning once per call.
- YAML forwards GLM weights. Excel and Sheets support both weights and reference.

### Maintenance

- Test Python 3.15 and run the weekly suite on 3.14. Update GitHub Actions,
  static checks, test fixtures and the setuptools minimum. Add dependency
  auditing and weekly Dependabot checks.

### Changed

- The warning for a search that ends below the target power now says which
  limit stopped it and what the returned design delivers, for example
  "Design uses all 12 runs allowed by max_n=12; estimated power is 0.4985
  (target 0.8000)". It used to say "Max iterations (200) or max_n (12)
  reached" without saying which. The text of this `RuntimeWarning` has
  changed; it now starts with "Target power not reached."

## [0.2.0] — 2026-12-06

### Fixed

- **GLM power (`PowerGLMContrastConfig`) now weights each run by the
  variance at its own expected response under the alternative.** It used to
  give every run the variance at `baseline`, which is accurate only for small
  effects and errs in a direction that depends on the effect: for an A/B test
  of 20% against 30% it asked for 674 visitors, and for 30% against 20% it
  asked for 514, where the two-proportion formula gives about 582 for both
  (now 594 for both). In simulation the new calculation is within a point or
  two of the true power where the old one was off by 5 to 14 points.
  **Run counts and power for GLM designs will change**: fewer runs when the
  effect moves responses toward 50%, more when it moves them away. Pass
  `weights="null"` to reproduce earlier numbers. The design search itself is
  unchanged.
- `baseline` is now defined precisely: it is the mean at the reference point
  (first level of each categorical factor; each continuous factor at 0, or at
  the bound nearest 0 when its range excludes 0).
- `min_detectable_effect` for GLM configs no longer assumes that a large
  enough effect is always detectable. It returns `mde = inf` when no effect
  size reaches the target with the given design, which can happen for small
  studies with a binary or count outcome.

### Added

- `PowerGLMContrastConfig(weights="alternative" | "null")`, also accepted by
  the YAML config (`weights:`) and the REST API.
- `lattice_doe.config.glm_row_weights(cfg, X)` returns the per-run weights.

### Changed

- **A/B tests and other all-categorical designs work with default options.**
  `DesignOptions.preallocate_categorical` now defaults to `None`, meaning
  automatic: replication is switched on when every factor is categorical and
  left off otherwise (and for split-plot designs). Before, such a design
  failed or stopped at the number of level combinations unless the option
  was set by hand. `True` and `False` still force the behaviour. The YAML,
  REST, Excel, Sheets and Streamlit front ends follow the same default
  (`auto` in the Excel and Sheets templates). **All-categorical searches
  that used to stop at the number of level combinations with a "target not
  met" warning now return a larger, replicated design that meets the
  target.**
- When replication is switched off and every factor is categorical, the
  "candidate set supports at most n runs" error now says to allow
  replication. It used to suggest raising `candidate_points`, which cannot
  help in that case.

### Documentation

- `tol_power` is now described accurately everywhere: a design whose power
  is within `tol_power` (default 0.001) below the target counts as meeting
  it, so `achieved_power` can read 0.799 against a 0.80 target with
  `target_met=True`. The user guide's troubleshooting section stated the
  default as 0.005; it is 0.001.
- New recipe 10: an A/B test.
- GLM sections of the README and user guide (5.2 to 5.5, 19.4, B.4)
  rewritten for the new calculation; worked examples re-run (61 and 30 runs,
  were 44 and 25). Gallery notebook 3 re-run: planned power 0.800 against
  0.816 simulated.

## [0.1.3] — 2026-12-06

### Fixed

- `power_sensitivity`, `min_detectable_effect` and `robustness_report`
  ignored split-plot structure and evaluated every design as completely
  randomized, overstating power for hard-to-change (whole-plot) factors (1.00
  reported against a true 0.80 in one 24-run test case; a minimum
  detectable effect of 0.47x against a true 1.0x). When the design has a
  `__wp_id__` column and `design_opts.split_plot` is set, they now use the
  same split-plot (GLS) power calculation as `find_optimal_design`, with
  `sigma` as the within-whole-plot standard deviation and `eta` held fixed.
  **Numbers will be lower than before for split-plot designs evaluated with
  their options.** Completely randomized designs are unchanged.
- The η sweep in `power_sensitivity` (`eta_range`), when called without
  `design_opts.split_plot`, used `df_method="sp_only"` and treated no factor
  as hard to change. It now reads the hard-to-change factors from the design
  and uses `"auto"`, matching the design search.

### Changed

- The three functions above issue a `UserWarning` when given a split-plot
  design without `design_opts.split_plot` (they fall back to the completely
  randomized calculation), or split-plot options with a design that has no
  `__wp_id__` column.
- `power_curve_by_n`, `power_curve_by_effect`, `power_surface_2d`,
  `power_curve_by_n_multiresponse` and `multiresponse_sensitivity` issue a
  `UserWarning` when `design_opts.split_plot` is set. They build completely
  randomized designs and have always ignored it; use `power_curve_by_wp`.

### Documentation

- README, recipes and user guide (new section 15.7) describe how to evaluate
  a split-plot design. The README η-sweep example now passes `design_opts`
  and reads the result from `sens["eta_sweep"]`.

## [0.1.2] — 2026-12-06

### Fixed

- `power_curve_by_wp` overstated power for hard-to-change (whole-plot)
  factors when called without `design_opts.split_plot`, which is how the
  README and recipes call it. It fell back to `df_method="sp_only"`, giving a
  whole-plot contrast the larger sub-plot denominator degrees of freedom, so
  its curve disagreed with `find_optimal_design` for the same layout (0.84
  against 0.80 at 13 whole plots in the gallery's bakery example). The
  fallback is now `"auto"`, the `SplitPlotOptions` default. **Numbers from
  this function will be lower than before for whole-plot contrasts** in that
  calling pattern; pass `SplitPlotOptions(df_method="sp_only")` in
  `design_opts` to get the old behaviour. Sub-plot contrasts and calls that
  already passed `split_plot` are unchanged.

## [0.1.1] — 2026-12-06

### Added

- Examples gallery: six worked Jupyter notebooks under `examples/`, committed
  with their output so they read on GitHub. They cover a pricing test,
  constrained screening, a binary-outcome dose-response study, a split-plot
  experiment, a two-response formulation, and adding runs to a pilot. Fast
  tests check the committed notebooks on every PR; the weekly slow suite
  re-executes each one from scratch.

### Fixed

- `min_detectable_effect` could silently return a badly inflated answer (an
  MDE roughly 15x too large in the case that exposed it). SciPy's noncentral
  F CDF sporadically returns NaN once the noncentrality passes about 1,300,
  and the MDE bisection's first probe sits at 20x the nominal effect, inside
  that region; every comparison against NaN is False, so the search walked the
  wrong way. All noncentral-F power calculations (contrast, R², split-plot,
  Hotelling T², and the notebook widget's power curve) now go through one
  guarded helper that falls back to the survival function and, failing that,
  to a monotone lower bound, so power is never NaN. Results are unchanged
  wherever SciPy already returned a finite value. Power curves and
  sensitivity sweeps that reach very large effects or very small `sigma` no
  longer contain NaN gaps.
- Importing `lattice_doe` no longer disables inline plotting in Jupyter. The
  package called `matplotlib.use("Agg")` at import time, which is
  process-global and takes effect even after `pyplot` is imported, so
  `plt.show()` silently displayed nothing for the rest of the session. `Agg`
  is still the default for the CLI, REST server and Streamlit app, but the
  backend is now left alone inside a Jupyter kernel, when `MPLBACKEND` is set,
  or when `pyplot` was imported first.

## [0.1.0] — 2026-12-06

Initial public release of `lattice-doe`.

### Added

- Power-assured optimal design search for linear models, R² tests, and GLMs (logistic, Poisson)
- I, D, and A optimality criteria via Fedorov exchange
- Multi-response designs with `min`, `product`, and `weighted_mean` power combination, plus joint Hotelling T² power
- Blocked designs and split-plot (hard-to-change factor) designs with η-controlled GLS information
- Declarative constraint expressions (`constraint_expr`), AST-validated against a restricted operator set
- Scenario-based contrast construction (`contrast_from_scenarios`)
- Top-level Python API: `find_optimal_design`, `find_multiresponse_design`, `compare_criteria`, `power_curve_*`, `min_detectable_effect`, `robustness_report`, `augment_design`, `generate_report`
- Command-line interface (`lattice`) with YAML/JSON config support and a `--template` scaffold generator
- Streamlit multi-page web UI, packaged with the `[app]` extra (`lattice-app`)
- FastAPI REST server (`lattice-api`)
- HTML/PDF report generation, diagnostic plots, and CSV/JSON diagnostic exports
- Google Sheets and Excel workbook integrations
- Jupyter `ipywidgets` UI for interactive design exploration

### Fixed

- The sample-size search no longer crashes when `max_n` exceeds the candidate
  set size (e.g. default `max_n=2000` with a 1000-point pool requested a
  1000+-run design on the first bisection step and raised `ValueError`). The
  search upper bound is now capped at what the candidate pool supports; if the
  capped search cannot reach the target power, a warning names both `max_n`
  and `candidate_points`, and a pool too small for the smallest estimable
  design raises an actionable error up front.
- Streamlit app: values entered on one page are no longer lost when
  navigating to another page and back.
- CLI output is forced to UTF-8 on Windows so `lattice --help` and design
  summaries render instead of raising `UnicodeEncodeError` on legacy consoles.

[0.2.2]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.2.2
[0.2.1]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.2.1
[0.2.0]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.2.0
[0.1.3]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.1.3
[0.1.2]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.1.2
[0.1.1]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.1.1
[0.1.0]: https://github.com/mbagalman/lattice-doe/releases/tag/v0.1.0
