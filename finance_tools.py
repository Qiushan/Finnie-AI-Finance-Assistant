
import pandas as pd


def calculate_monthly_savings(
    target: float,
    current_savings: float,
    years: int,
    annual_return: float
) -> float:
    """
    Calculate the monthly contribution needed to reach
    a goal, using monthly compounding.

    annual_return is expressed as a decimal:
    0.05 means 5%.
    """
    if years <= 0:
        raise ValueError("Years must be greater than zero.")

    if target < 0 or current_savings < 0:
        raise ValueError("Amounts cannot be negative.")

    if annual_return <= -1:
        raise ValueError("Annual return must exceed -100%.")

    months = years * 12
    monthly_rate = annual_return / 12

    if monthly_rate == 0:
        return max(
            0.0,
            (target - current_savings) / months
        )

    growth = (1 + monthly_rate) ** months

    future_current = current_savings * growth

    if future_current >= target:
        return 0.0

    annuity_factor = (growth - 1) / monthly_rate

    monthly_payment = (
        target - future_current
    ) / annuity_factor

    return max(0.0, monthly_payment)


def analyze_portfolio(df: pd.DataFrame) -> dict:
    """
    Analyze holdings by asset class and symbol.

    Required CSV columns:
    Symbol, AssetClass, Value
    """
    required = {"Symbol", "AssetClass", "Value"}

    if not required.issubset(df.columns):
        raise ValueError(
            "CSV must contain Symbol, AssetClass, Value."
        )

    if df.empty:
        raise ValueError("Portfolio cannot be empty.")

    df = df.copy()

    df["Value"] = pd.to_numeric(
        df["Value"], errors="raise"
    )

    if not df["Value"].map(
        lambda x: pd.notna(x) and float("-inf") < x < float("inf")
    ).all():
        raise ValueError("Values must be finite numbers.")

    if (df["Value"] < 0).any():
        raise ValueError("Holding values cannot be negative.")

    for column in ["Symbol", "AssetClass"]:
        if df[column].isna().any():
            raise ValueError(f"{column} cannot be empty.")

        df[column] = df[column].astype(str).str.strip()

        if df[column].eq("").any():
            raise ValueError(f"{column} cannot be empty.")

    total = float(df["Value"].sum())

    if total <= 0:
        raise ValueError(
            "Portfolio value must be greater than zero."
        )

    allocation = (
        df.groupby("AssetClass")["Value"]
        .sum()
        .div(total)
        .mul(100)
        .round(2)
        .to_dict()
    )

    holdings = (
        df.groupby("Symbol")["Value"]
        .sum()
        .div(total)
        .mul(100)
        .round(2)
        .to_dict()
    )

    return {
        "total_value": total,
        "allocation": allocation,
        "holdings": holdings,
        "largest_holding": max(
            holdings, key=holdings.get
        ),
        "largest_holding_percent": max(
            holdings.values()
        )
    }
