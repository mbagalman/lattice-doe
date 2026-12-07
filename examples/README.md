# Examples gallery

Six worked examples, each a Jupyter notebook that takes one realistic planning problem from question to run sheet. They are saved with their output, so you can read them here on GitHub without installing anything.

| # | Notebook | The question it answers | Features shown |
|---|---|---|---|
| 1 | [Pricing test](01_pricing_experiment.ipynb) | How many store-weeks does a price and promotion test need? | Scenario contrasts, minimum sample size, power curve, noise sensitivity. **Start here.** |
| 2 | [Constrained screening](02_constrained_screening.ipynb) | Which of six process settings matter, when some combinations are forbidden? | `constraint_expr`, per-factor detectable effects, comparison with random designs, I vs D criteria |
| 3 | [Dose-response with a yes/no outcome](03_dose_response_glm.ipynb) | How many patients does a study with a binary outcome need? | `PowerGLMContrastConfig`, baseline-rate sensitivity, simulation check |
| 4 | [Split-plot experiment](04_split_plot_bakery.ipynb) | What changes when one factor is expensive to reset between runs? | `SplitPlotOptions`, power by number of whole plots, variance-ratio sensitivity |
| 5 | [Two responses at once](05_multi_response_formulation.ipynb) | How do you size one experiment for two different measurements? | `find_multiresponse_design`, `"min"` and `"product"` combination rules |
| 6 | [Adding runs to a pilot](06_augmenting_a_pilot.ipynb) | How many runs should be added to an experiment already run, and where? | `augment_design`, evaluating an existing design, augment vs start again |

Each notebook opens with the situation and what you will learn, and ends with a short list of takeaways. They are independent, so read them in any order. Notebook 1 explains the basic workflow in the most detail.

## Running them yourself

```bash
pip install "lattice-doe[viz]" jupyter
git clone https://github.com/mbagalman/lattice-doe.git
cd lattice-doe/examples
jupyter lab
```

The notebooks need `lattice-doe` 0.1.1 or later; notebook 3 shows output from 0.2.0, which changed how power for yes/no and count outcomes is calculated, so earlier versions give different numbers there. Version 0.1.0 has two bugs they would run into: `min_detectable_effect` can return an inflated value, and importing the package turns off inline plots in Jupyter.

Every notebook sets `random_state`, so you should get the same designs shown here. Results can differ slightly across versions of NumPy and SciPy.

| Notebook | Approximate runtime |
|---|---|
| 1, 2, 5, 6 | under 30 seconds each |
| 3 | 1 minute |
| 4 | 2 minutes |

## Where to go next

- [Quick Start Guide](https://github.com/mbagalman/lattice-doe/blob/master/docs/quickstart.md) for the shortest path to a first design
- [Recipes](https://github.com/mbagalman/lattice-doe/blob/master/docs/recipes.md) for short, task-oriented snippets
- [User Guide](https://github.com/mbagalman/lattice-doe/blob/master/docs/user-guide.md) for the full reference
