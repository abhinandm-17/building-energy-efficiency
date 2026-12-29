"""Reproducible six-model regression comparison based on the group coursework."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

FEATURES = ['Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area',
            'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution']
TARGETS = ['Heating_Load', 'Cooling_Load']
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Kaggle energy_efficiency_data.csv or its single-file ZIP archive')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    df = pd.read_csv(args.dataset)
    missing_columns = set(FEATURES + TARGETS) - set(df.columns)
    if missing_columns:
        raise ValueError(f'Missing columns: {sorted(missing_columns)}')
    data = df[FEATURES + TARGETS].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError('Dataset contains missing or non-finite values.')
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGETS], test_size=0.33, random_state=SEED)
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=SEED),
        'Random Forest': RandomForestRegressor(random_state=SEED),
        'KNN': KNeighborsRegressor(),
        'SVR': SVR(),
        'MLP Regressor': MLPRegressor(max_iter=800, random_state=SEED),
    }
    rows = []
    for name, estimator in models.items():
        for target in TARGETS:
            # Fit scaling on training data only, independently for each target.
            model = make_pipeline(MinMaxScaler(), clone(estimator))
            model.fit(X_train, y_train[target])
            pred = model.predict(X_test)
            mse = mean_squared_error(y_test[target], pred)
            rows.append({'model': name, 'target': target,
                         'MAE': mean_absolute_error(y_test[target], pred),
                         'MSE': mse, 'RMSE': np.sqrt(mse),
                         'R2': r2_score(y_test[target], pred)})
    results = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / 'metrics.csv', index=False, float_format='%.6f')
    print(f'Rows: {len(data)} | Training: {len(X_train)} | Test: {len(X_test)}')
    print(results.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    sns.set_theme(style='whitegrid')
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title('Feature and target correlations')
    fig.tight_layout(); fig.savefig(args.output / 'correlation.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for target, ax in zip(TARGETS, axes):
        subset = results[results.target == target]
        sns.barplot(data=subset, x='R2', y='model', color='#32689a', ax=ax)
        ax.set_title(target.replace('_', ' ')); ax.set_xlabel('Test R²'); ax.set_ylabel('')
    fig.tight_layout(); fig.savefig(args.output / 'model_comparison.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
