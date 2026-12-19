# Estimating heterogeneous treatment effects in synthetic obesity trials

**Donghua (Alex) Zheng**<br>
MSc Statistics dissertation (ST980), University of Warwick, August 2026

[Dissertation (PDF)](ST980_Dissertation.pdf) · [Analysis notebook](analysis/simulation.ipynb) · [Results (CSV)](results/summary.csv)

I compared how well logistic regression, a Bayesian hierarchical model and a causal forest estimated variation in treatment effects across patients. The outcome was at least 5% weight loss by week 72. I measured the treatment effect as the difference in response probabilities between semaglutide 7.2 mg and placebo.

I used summary statistics from the [STEP UP trial](references/step_up.pdf) and its [appendix](references/step_up_appendix.pdf) to simulate 500 trials per scenario with 1,206 synthetic participants each. The four scenarios covered a constant effect, a subgroup defined by BMI and prediabetes, a pattern based on published subgroup estimates and a continuous age effect.

## Findings

The **Bayesian model** had the lowest root mean squared error (RMSE) for conditional average treatment effects (CATEs) in the first three scenarios. When effects varied continuously with age, the **causal forest** had the lowest error for both CATEs and subgroup differences. Only the forest used age as a continuous variable.

In the scenario based on published estimates, I compared treatment effects for participants under 65 and those aged 65 or older. The Bayesian model's 95% intervals covered the true subgroup difference in **24.1%** of usable trials. Coverage was **92.8%** for logistic regression and **83.0%** for the causal forest.

![Estimation error and interval coverage across four scenarios, each with 500 simulated trials. The dashed line marks 95% coverage.](results/figures/model_comparison_no_title.png)

## Reproduce the analysis

Run these commands from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt jupyterlab
jupyter lab analysis/simulation.ipynb
```

Run all cells to regenerate the [figures](results/figures/) from the [saved results](results/). To refit the models and overwrite the main results, set `RUN_MAIN_ANALYSIS = True` before running the notebook. [config.py](analysis/config.py) defines the scenarios and random seed.
