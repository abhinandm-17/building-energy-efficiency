# Building Energy Efficiency Prediction

A regression-based machine learning coursework project exploring how building design parameters relate to heating and cooling loads, in the context of SDG 7 (Affordable and Clean Energy).

## Overview

- Dataset: 768 records, eight architectural input variables and two continuous targets.
- Models: Linear Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Regression, and MLP Regressor.
- Evaluation: MAE, MSE, RMSE and test R², using a shared 67:33 train/test split.
- Preprocessing: MinMax scaling fitted only on training data; separate estimators are fitted for each target.

## Reproduced results

| Model | Heating R² | Cooling R² |
| --- | ---: | ---: |
| Linear Regression | 0.915755 | 0.889511 |
| Decision Tree | 0.996550 | 0.963242 |
| **Random Forest** | **0.997636** | **0.971305** |
| KNN | 0.916254 | 0.899820 |
| SVR | 0.918868 | 0.883210 |
| MLP Regressor | 0.932828 | 0.905725 |

These are results from the updated reproducible script, run with random seed 42 on 514 training and 254 test records. The original coursework report recorded slightly different scores. The MLP reached its iteration limit and emitted a convergence warning. This is a single-split academic evaluation, not evidence of generalization to real-world buildings or measured energy savings.

## Run locally

Tested with Python 3.13.7.

1. Download the dataset from [Kaggle: Energy Efficiency Data Set](https://www.kaggle.com/datasets/ujjwalchowdhury/energy-efficiency-data-set). Follow the dataset provider's terms; the dataset is not redistributed here.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Run with the downloaded CSV or single-file ZIP archive:

   ```bash
   python train.py energy_efficiency_data.csv
   ```

The script writes `results/metrics.csv`, `results/correlation.png`, and `results/model_comparison.png`.

## Results visualization

![Test R² by model and target](results/model_comparison.png)

## Acknowledgements and scope

Adapted from a Group 13 academic team project at TKM College of Engineering. This portfolio version is shared with permission; it is not presented as sole-authored work. The code has been cleaned and updated with train-only scaling, fixed random seeds, independent estimators, input validation and reproducible outputs. The original report, student identifiers and dataset are intentionally excluded.

References: [Dataset](https://www.kaggle.com/datasets/ujjwalchowdhury/energy-efficiency-data-set) · [scikit-learn](https://scikit-learn.org/) · [UN SDG 7](https://sdgs.un.org/goals/goal7)
