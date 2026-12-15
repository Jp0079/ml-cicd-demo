"""ML pipeline from Module 18, File 4. Run it with:  python pipeline.py

Exit code 0 = every stage passed. Exit code 1 = a stage failed, which makes
GitHub Actions stop and block the deploy job.
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# LIVE DEMO: change MIN_F1 to 0.95, commit and push -> the pipeline goes red
MIN_F1 = 0.55
PRODUCTION_F1 = 0.50

DATA_PATH = 'pima-indians-diabetes.data.csv'
COLUMNS = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'label']


def load_data(path=DATA_PATH):
    return pd.read_csv(path, names=COLUMNS)


def validate_data(df):
    if list(df.columns) != COLUMNS:
        raise RuntimeError('Data Validation: unexpected columns')
    if df.isnull().sum().sum() > 0:
        raise RuntimeError('Data Validation: missing values found')
    if len(df) < 500:
        raise RuntimeError(f'Data Validation: only {len(df)} rows, need at least 500')
    if set(df['label']) != {0, 1}:
        raise RuntimeError('Data Validation: label is not binary')
    print(f'[PASS] Data Validation   {len(df)} rows')


def split_data(df):
    X = df.drop('label', axis=1)
    y = df['label']
    return train_test_split(X, y, test_size=0.2, random_state=5, stratify=y)


def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=5)
    model.fit(X_train, y_train)
    print(f'[PASS] Train Model       {len(X_train)} samples')
    return model


def evaluate_model(model, X_test, y_test, min_f1):
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    if f1 < min_f1:
        raise RuntimeError(f'Model Evaluation: F1={f1:.3f} is below the minimum {min_f1}')
    print(f'[PASS] Model Evaluation  F1={f1:.3f}, Accuracy={accuracy:.3f}')
    return f1


def compare_to_production(new_f1, production_f1):
    if new_f1 < production_f1:
        raise RuntimeError(f'Compare to Production: F1={new_f1:.3f} is worse than production ({production_f1})')
    print(f'[PASS] Compare to Prod   F1 is {new_f1 - production_f1:+.3f} vs production')


def run_pipeline(df, min_f1=MIN_F1, production_f1=PRODUCTION_F1):
    try:
        validate_data(df)
        X_train, X_test, y_train, y_test = split_data(df)
        model = train_model(X_train, y_train)
        new_f1 = evaluate_model(model, X_test, y_test, min_f1)
        compare_to_production(new_f1, production_f1)
    except RuntimeError as reason:
        print(f'[FAIL] {reason}')
        print('Pipeline FAILED -- deployment blocked')
        return False
    print('Pipeline PASSED -- ready to deploy!')
    return True


if __name__ == '__main__':
    sys.exit(0 if run_pipeline(load_data()) else 1)
