"""Tests for the pipeline's own code. Run them with:  python -m pytest"""
import pytest

from pipeline import compare_to_production, load_data, split_data, validate_data


@pytest.fixture
def df():
    return load_data()


def test_good_data_is_accepted(df):
    validate_data(df)


def test_too_few_rows_is_rejected(df):
    with pytest.raises(RuntimeError, match='rows'):
        validate_data(df.head(100))


def test_missing_values_are_rejected(df):
    df['bmi'] = df['bmi'].mask(df.index == 0)
    with pytest.raises(RuntimeError, match='missing'):
        validate_data(df)


def test_no_row_is_in_both_train_and_test(df):
    X_train, X_test, y_train, y_test = split_data(df)
    assert not set(X_train.index) & set(X_test.index)
    assert 'label' not in X_train.columns


def test_worse_model_is_blocked():
    with pytest.raises(RuntimeError, match='worse'):
        compare_to_production(new_f1=0.60, production_f1=0.70)
