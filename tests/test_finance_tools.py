
import pytest
import pandas as pd

from finance_tools import (
    calculate_monthly_savings,
    analyze_portfolio
)


# Test 1: Monthly savings with 5% annual return
def test_monthly_savings():
    result = calculate_monthly_savings(
        target=100000,
        current_savings=0,
        years=10,
        annual_return=0.05
    )

    assert result == pytest.approx(643.99, abs=0.01)


# Test 2: Monthly savings with zero return
def test_zero_interest():
    result = calculate_monthly_savings(
        target=50000,
        current_savings=0,
        years=5,
        annual_return=0
    )

    assert result == pytest.approx(833.33, abs=0.01)


# Test 3: Target already achieved
def test_goal_already_reached():
    result = calculate_monthly_savings(
        target=50000,
        current_savings=60000,
        years=5,
        annual_return=0.05
    )

    assert result == 0


# Test 4: Invalid number of years
def test_invalid_years():
    with pytest.raises(ValueError):
        calculate_monthly_savings(
            target=100000,
            current_savings=0,
            years=0,
            annual_return=0.05
        )


# Test 5: Portfolio calculation
def test_portfolio_analysis():
    df = pd.DataFrame({
        "Symbol": ["VTI", "BND", "VXUS"],
        "AssetClass": ["Stocks", "Bonds", "Stocks"],
        "Value": [30000, 15000, 5000]
    })

    result = analyze_portfolio(df)

    assert result["total_value"] == 50000
    assert result["allocation"]["Stocks"] == 70
    assert result["allocation"]["Bonds"] == 30
    assert result["largest_holding"] == "VTI"
    assert result["largest_holding_percent"] == 60


# Test 6: Missing required portfolio column
def test_missing_portfolio_column():
    df = pd.DataFrame({
        "Symbol": ["VTI"],
        "Value": [10000]
    })

    with pytest.raises(ValueError):
        analyze_portfolio(df)


# Test 7: Negative portfolio value
def test_negative_holding():
    df = pd.DataFrame({
        "Symbol": ["VTI"],
        "AssetClass": ["Stocks"],
        "Value": [-1000]
    })

    with pytest.raises(ValueError):
        analyze_portfolio(df)


# Test 8: Zero-value portfolio
def test_zero_value_portfolio():
    df = pd.DataFrame({
        "Symbol": ["VTI"],
        "AssetClass": ["Stocks"],
        "Value": [0]
    })

    with pytest.raises(ValueError):
        analyze_portfolio(df)
