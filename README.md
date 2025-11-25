# Causal Analysis of 401(k) Participation on Household Wealth

Explores the causal effect of 401(k) participation on household wealth using the 1991 Survey of Income and Program Participation (SIPP). It replicates findings from Chernozhukov and Hansen (2004) and extends the analysis using machine learning techniques (Random Forest S-Learner) to robustly estimate treatment effects.

## Usage

### Prerequisites

```bash
pip install -r requirements.txt
```

### Running the Analysis

1.  **Preprocess Data:** Remove extreme outliers to create a clean dataset.
    ```bash
    python data-cleaning.py
    ```
2.  **Run Models:** Execute the main analysis script (ML training, S-Learner estimation, and 2SLS replication).
    ```bash
    python main.py
    ```
3.  **Visualize Distribution:** Generate a histogram of the wealth distribution.
    ```bash
    python data-analysis.py
    ```

## Reference

Chernozhukov, V., & Hansen, C. (2004). The Effects of 401(k) Participation on the Wealth Distribution: An Instrumental Quantile Regression Analysis. _The Review of Economics and Statistics_.
