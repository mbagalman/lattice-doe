# I-, D-, and A-Optimality in Experimental Design

Design of Experiments (DOE) provides a formal framework for shifting from passive observational data collection to active, strategic information generation. Traditional data analysis often relies on historical datasets where variables may be correlated or inadequately sampled, leading to biased or incomplete models. In contrast, DOE plans controlled tests that manipulate multiple input factors simultaneously to identify main effects and interactions with far fewer runs than One-Factor-at-a-Time (OFAT) testing.

As experimental complexity increases — across industrial processes, clinical studies, hyperparameter tuning, or multivariate digital testing — **alphabetic optimality** becomes central. Optimality criteria are mathematical objective functions used by search algorithms to select the most informative experimental runs from a candidate set. By understanding the differences between D-, A-, and I-optimality, you can match the design criterion to the goal of your experiment: factor screening, precise effect estimation, or building a predictive response surface.

## The Mathematical Engine of Optimal Design

Most experiments are designed to fit a linear model of the form:

$$Y = X\beta + \epsilon$$

where $Y$ is the vector of observed responses, $X$ is the $n \times p$ model matrix (design matrix), $\beta$ is the vector of unknown model parameters, and $\epsilon$ is random measurement error with variance $\sigma^2$.

The precision of the parameter estimates $\hat{\beta}$ is governed by the variance-covariance matrix:

$$\text{Var}(\hat{\beta}) = \sigma^2 (X^T X)^{-1}$$

The matrix $X^T X$ is the **information matrix**. A good design makes $X^T X$ large (or $(X^T X)^{-1}$ small) in a specific scalar sense defined by the chosen optimality criterion:

| Criterion | Mathematical Target | Primary Statistical Focus | Typical Use Case |
| :--- | :--- | :--- | :--- |
| **D-Optimality** | $\max \det(X^T X)$ | Joint precision of all coefficients | Factor screening, confirmatory coefficient estimation |
| **A-Optimality** | $\min \text{Tr}((X^T X)^{-1})$ | Average variance of coefficients | Clinical trials, balanced individual effect tests |
| **I-Optimality** | $\min \int_R x^T (X^T X)^{-1} x \, d\mu(x)$ | Average prediction variance over a region | Response surface optimization, prediction |
| **G-Optimality** | $\min (\max \text{diag}(H))$ | Worst-case prediction variance | Protection against prediction outliers |
| **E-Optimality** | $\max \lambda_{\min}(X^T X)$ | Minimizing maximum variance of estimates | Robust parameter estimation |

> In Lattice DOE, `"I"` (default), `"D"`, and `"A"` are directly supported via `DesignOptions(criterion=...)`, and you can compare them side by side with `compare_criteria(...)`.

## D-Optimality: Maximizing the Precision of Effect Estimates

D-optimality ("Determinant") is the most widely used criterion for computer-generated designs when the primary objective is estimating model coefficients accurately.

### Intuition

The joint uncertainty of estimated model parameters forms a multidimensional confidence ellipsoid in parameter space. Its volume is inversely proportional to $\sqrt{\det(X^T X)}$. Maximizing $\det(X^T X)$ shrinks this joint uncertainty ellipsoid as tightly as possible.

D-optimality excels at screening experiments where you want to separate signal from noise and identify active factors. Because it tends to place runs at the extreme corners of the design space, it is strongly model-dependent: if the true relationship has curvature that your specified linear model omits, a pure D-optimal design may not detect it.

### Example: Industrial Process Screening

An engineering team wants to determine how Temperature, Pressure, and Curing Agent Concentration affect adhesive bond strength, with a budget of 12 runs and an unsafe high-temperature/high-pressure region excluded. A full 3-level factorial would require 27 runs. A D-optimal algorithm selects 12 feasible runs from the constrained candidate set that maximize $\det(X^T X)$, delivering the tightest joint estimates of the main effects within budget.

### Technical Detail

A D-optimal design $d^*$ maximizes the determinant of the information matrix over all feasible designs $\mathcal{D}$:

$$d^* = \arg\max_{d \in \mathcal{D}} \det(X_d^T X_d)$$

Equivalently, it minimizes $\det((X_d^T X_d)^{-1})$. A key practical property is **scale invariance**: D-optimality is invariant to non-singular linear recoding of the factors (e.g., original units vs. coded $[-1, +1]$).

Design quality is often summarized by **D-efficiency**:

$$D_{\text{eff}} = 100 \times \left(\frac{\det(X^T X)^{1/p}}{n}\right)$$

where $p$ is the number of parameters and $n$ is the number of runs.

## A-Optimality: Minimizing Average Variance of Parameter Estimates

A-optimality ("Average") focuses on the individual variances of the estimated coefficients rather than their joint ellipsoid volume.

### Intuition

When performing individual hypothesis tests or constructing confidence intervals for each factor, test power depends directly on the standard error of each coefficient. Whereas D-optimality can allow one parameter to have higher variance if overall ellipsoid volume stays small, A-optimality balances precision across all parameters by minimizing the sum (and therefore average) of their variances.

### Example: Clinical Trial Design

In a clinical study comparing three pharmaceutical formulations against a placebo, if each treatment comparison is equally important, an A-optimal design allocates patients across the four arms to minimize the sum of the treatment-effect variances — producing equal allocation in unconstrained settings and cost-balanced allocation when arm costs differ.

### Technical Detail

An A-optimal design minimizes the trace of the inverse information matrix:

$$d^* = \arg\min_{d \in \mathcal{D}} \text{Tr}((X_d^T X_d)^{-1})$$

Unlike D-optimality, **A-optimality is not scale-invariant**: if one factor spans $[0, 1]$ and another spans $[0, 1000]$, raw units will heavily skew the trace. Factors should be consistently coded (e.g., $[-1, +1]$) before comparing or optimizing under A-optimality.

## I-Optimality: Optimization for Prediction and Response Surfaces

When your primary goal is predicting the response accurately across the design space — for example, in Response Surface Methodology (RSM) or finding optimal operating settings — **I-optimality** (Integrated or IV-optimality) is the preferred criterion.

### Intuition

Prediction variance varies across the design space, typically staying lower in the interior and growing near the edges. I-optimality minimizes the *average* prediction variance integrated over the entire region of interest. Compared with D-optimality, I-optimal designs place more runs in the interior of the space, yielding more uniform prediction accuracy everywhere rather than focusing only on boundary leverage.

### Example: Predictive Model for Software Latency

An analyst wants to model web application latency as a function of CPU allocation, memory limits, and disk I/O priority so engineers can predict latency at any configuration in the operating range. Choosing an I-optimal design distributes runs across the configuration space so the fitted response surface predicts accurately throughout, not just at extreme corners.

### Technical Detail

I-optimality minimizes the average scaled prediction variance over the design region $R$:

$$d^* = \arg\min_{d \in \mathcal{D}} \frac{1}{\text{Vol}(R)} \int_R x^T (X_d^T X_d)^{-1} x \, d\mu(x)$$

When $R$ is approximated by a discrete candidate set, this is equivalent to **V-optimality** (average prediction variance over the candidate points), which is how computer-generated optimal design algorithms evaluate it in practice.

## Comparative Summary

| Feature | D-Optimality | A-Optimality | I-Optimality |
| :--- | :--- | :--- | :--- |
| **Statistical Goal** | Precise joint parameter estimation | Precise individual effects | Precise response prediction |
| **Geometric Intuition** | Minimize confidence ellipsoid volume | Minimize average coefficient variance | Minimize average prediction variance |
| **Common Application** | Factor screening | Clinical trials, individual effect tests | Response surface modeling, optimization |
| **Model Dependency** | High | High | High |
| **Scale Invariance** | Yes | No (consistent coding required) | Yes |
| **Point Placement** | Mostly at extremes | Mixed | Distributed across interior and boundaries |

## Other Alphabetic Criteria

For completeness, several specialized criteria exist in the broader DOE literature:

- **G-Optimality:** Minimizes the *maximum* (worst-case) prediction variance over the design space.
- **E-Optimality:** Maximizes the minimum eigenvalue of $X^T X$ (minimizing the longest axis of the confidence ellipsoid).
- **V-Optimality:** Minimizes average prediction variance over a specific discrete set of points.
- **T-Optimality:** Maximizes lack-of-fit separation to discriminate between competing models.
- **C-Optimality:** Minimizes the variance of a specific linear combination of parameters.

## Practical Algorithmic Search

Finding exact optimal designs is a combinatorial problem, so modern software uses iterative exchange algorithms (such as the Fedorov exchange algorithm used in Lattice DOE):

1. **Candidate generation:** Build a pool of feasible experimental points covering the factor space (respecting any constraints).
2. **Initial design:** Pick a random starting subset of $n$ points.
3. **Stepwise exchange:** Iteratively swap points in the design with candidate points whenever the swap improves the optimality criterion.
4. **Multi-start convergence:** Repeat from multiple random starts to avoid poor local optima.

## Choosing the Right Criterion

- Choose **I-optimality** (Lattice DOE's default) when you want accurate predictions across the design space or plan to optimize a response surface.
- Choose **D-optimality** when your main goal is factor screening or tight joint estimation of model coefficients.
- Choose **A-optimality** when you want balanced variance across individual coefficient estimates (and ensure your factors are on comparable scales).
- When unsure, run `compare_criteria(...)` in Lattice DOE to inspect sample size `n`, achieved power, condition number, and D-efficiency side by side for your exact model.

## Further Reading

- [User Guide — Chapter 1.2 (Optimality Criteria)](user-guide.md#12-optimality-criteria--what-they-measure-and-why-it-matters) and [Appendix B (Statistical Background)](user-guide.md#appendix-b--statistical-background)
- NIST/SEMATECH e-Handbook of Statistical Methods: [D-Optimal Designs](https://www.itl.nist.gov/div898/handbook/pri/section5/pri521.htm)
- Goos, P., & Jones, B. (2011). *Optimal Design of Experiments: A Case Study Approach*. Wiley.
- Atkinson, A. C., Donev, A. N., & Tobias, R. D. (2007). *Optimum Experimental Designs, with SAS*. Oxford University Press.
