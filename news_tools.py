
import os

import streamlit as st
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


@st.cache_data(ttl=900, show_spinner=False)
def search_financial_news(query: str) -> list[dict]:
    """
    Search recent financial news using Tavily.

    Cache successful results for 15 minutes.
    """

    if not query or not query.strip():
        raise ValueError("A news search query is required.")

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is missing from .env"
        )

    client = TavilyClient(api_key=api_key)

    try:
        response = client.search(
            query=query.strip(),
            topic="news",
            time_range="week",
            search_depth="basic",
            max_results=5,
            include_answer=False,
            include_raw_content=False
        )

    except Exception as e:
        raise ValueError(
            f"Unable to retrieve financial news: {e}"
        ) from e

    articles = []

    for item in response.get("results", []):
        title = item.get("title")
        url = item.get("url")

        if not title or not url:
            continue

        if not url.startswith(("https://", "http://")):
            continue

        articles.append({
            "title": title,
            "url": url,
            "content": item.get("content", ""),
            "published_date": item.get("published_date")
        })

    return articles
