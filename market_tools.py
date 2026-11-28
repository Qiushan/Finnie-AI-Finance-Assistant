import os
import re

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://www.alphavantage.co/query"


@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_quote(symbol: str) -> dict:
    """
    Get the latest available Alpha Vantage quote.

    Successful results are cached for 30 minutes.
    """

    symbol = symbol.strip().upper()

    if not re.fullmatch(r"[A-Z0-9.^-]{1,20}", symbol):
        raise ValueError("Invalid stock symbol.")

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        raise ValueError(
            "ALPHA_VANTAGE_API_KEY is missing from .env"
        )

    try:
        response = requests.get(
            API_URL,
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": api_key
            },
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

    except (requests.RequestException, ValueError) as e:
        raise ValueError(
            f"Market API request failed: {e}"
        ) from e

    if "Note" in data or "Information" in data:
        raise ValueError(
            "Alpha Vantage returned a usage-limit "
            "or subscription message. "
            "Try again after your quota resets."
        )

    if "Error Message" in data:
        raise ValueError(
            "Alpha Vantage rejected the stock symbol."
        )

    quote = data.get("Global Quote", {})

    if not quote or not quote.get("05. price"):
        raise ValueError(
            "No quote available for this symbol."
        )

    try:
        result = {
            "symbol": quote["01. symbol"],
            "price": float(quote["05. price"]),
            "change": float(quote["09. change"]),
            "change_percent": float(
                quote["10. change percent"].replace("%", "")
            ),
            "volume": int(quote["06. volume"]),
            "latest_trading_day": quote["07. latest trading day"],
            "source": "Alpha Vantage",
            "price_type": "Latest available end-of-day quote"
        }
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            "Unexpected Alpha Vantage quote format."
        ) from e

    return result
