import pandas as pd
from sklearn.model_selection import train_test_split

# --- Stratified Split ---
def stratified_split(
    df, target_col,
    train_size=0.7, val_size=0.15, test_size=0.15,
    random_state=42
):
    """
    Perform a stratified split into train, validation, and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset including the target column.
    target_col : str
        Column name of the target variable.
    train_size, val_size, test_size : float
        Proportions of data for each split. Must sum to 1.0.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_val, X_test : pd.DataFrame
    y_train, y_val, y_test : pd.Series
    """
    if not abs((train_size + val_size + test_size) - 1.0) < 1e-6:
        raise ValueError("train_size + val_size + test_size must sum to 1.0")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train / temp split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        train_size=train_size,
        stratify=y,
        random_state=random_state
    )

    # Validation / test split from temp
    val_ratio = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        train_size=val_ratio,
        stratify=y_temp,
        random_state=random_state
    )

    # Safety checks
    if X_train.empty or X_val.empty or X_test.empty:
        raise ValueError("One of the splits is empty. Check dataset size or split ratios.")

    return X_train, X_val, X_test, y_train, y_val, y_test


# --- Validate Splits ---
def validate_splits(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Print class balance and missing values for each split.
    """
    print("Train target distribution:\n", y_train.value_counts(normalize=True))
    print("Validation target distribution:\n", y_val.value_counts(normalize=True))
    print("Test target distribution:\n", y_test.value_counts(normalize=True))

    for name, X in zip(["Train", "Validation", "Test"], [X_train, X_val, X_test]):
        if X.isnull().sum().sum() > 0:
            print(f"⚠️ NaNs found in {name} set")
        else:
            print(f"{name} set: No missing values")


# --- Dataset Summary ---
def dataset_summary(df):
    """
    Generate a summary of the dataset including feature types,
    missing values, unique counts, and basic statistics.
    """
    summary = pd.DataFrame({
        "Feature": df.columns,
        "Type": df.dtypes,
        "Missing": df.isnull().sum(),
        "Unique": df.nunique(),
        "Mean": df.mean(numeric_only=True),
        "Std": df.std(numeric_only=True),
        "Min": df.min(numeric_only=True),
        "Max": df.max(numeric_only=True)
    })
    return summary
