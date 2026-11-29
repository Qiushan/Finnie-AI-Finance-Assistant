# Finnie — AI Finance Assistant


## Project Overview

Finnie is a multi-agent AI financial education assistant developed as a Python capstone project. It helps users understand financial concepts, analyze portfolios, plan savings goals, retrieve market information, and explore financial news.

The application uses LangGraph to route user questions to six specialized AI agents.

## Live Demo

Try Finnie AI Finance Assistant online:

[Launch Finnie](https://finnie-ai-finance-assistant-9mlqjzyyppobpnsoy3wlyz.streamlit.app/)

## Features

1. **Finance Q&A Agent:** Explains investment concepts using a FAISS-based RAG knowledge base.
2. **Portfolio Analysis Agent:** Analyzes CSV portfolio holdings and asset allocation.
3. **Market Analysis Agent:** Retrieves stock quotes from Alpha Vantage with caching.
4. **Goal Planning Agent:** Calculates monthly savings requirements using deterministic Python formulas.
5. **News Synthesizer Agent:** Retrieves and summarizes recent financial news using Tavily with source links.
6. **Tax Education Agent:** Provides general educational information about IRAs, Roth IRAs, and retirement accounts.

## Technology Stack

- Python 3.12
- Streamlit
- LangGraph and LangChain
- OpenAI API
- FAISS
- sentence-transformers
- Pandas and Plotly
- Alpha Vantage API
- Tavily API
- pytest

## Architecture

User → Streamlit → LangGraph Router → Specialized Agent → Financial Tools / APIs / RAG → Response

The Streamlit application contains five tabs: Chat, Portfolio, Markets, Goals, and Knowledge.

## Installation

1. Clone or download the project.
2. Install Python 3.12.
3. Create a virtual environment:

   `py -3.12 -m venv .venv`

4. Activate the environment:

   `.\.venv\Scripts\Activate.ps1`

5. Install dependencies:

   `python -m pip install -r requirements.txt`

6. Copy `.env.example` to `.env` and configure your API keys.
7. Build the knowledge-base index:

   `python rag_tools.py`

8. Run the application:

   `python -m streamlit run app.py`

## Portfolio CSV Format

The Portfolio tab accepts CSV files with the following columns:

| Symbol | AssetClass | Value |
|---|---|---:|
| VTI | Stocks | 30000 |
| BND | Bonds | 15000 |
| VXUS | Stocks | 5000 |

## Example Questions

- Explain asset allocation.
- Analyze my uploaded portfolio.
- What is the latest available price of AAPL?
- How much should I save monthly to reach $100,000 in 10 years at 5%, starting with $0?
- Summarize recent Federal Reserve news.
- What is a Roth IRA?

## Knowledge Base

The knowledge base contains at least 50 distinct financial education article records, indexed using sentence-transformers and FAISS.

Retrieved material is used to support Finance Q&A responses with source references.

## Testing

Run automated tests:

`python -m pytest tests/ -v`

Most recent local test run: **12 passed, 0 failed**.

Tests cover financial calculations, portfolio input validation, knowledge-base metadata, and semantic retrieval.

## Limitations

- Financial information is educational, not personalized professional advice.
- Stock quotes depend on the data available through Alpha Vantage and may not be real-time.
- News search depends on Tavily availability.
- LLM-generated responses may contain errors and should be verified against original sources.
- Portfolio analysis is descriptive and does not constitute a complete risk assessment.
- The application is a capstone prototype, not a production financial advisory platform.

## Security

API credentials are loaded from `.env`, which must not be committed or shared.

## Disclaimer

Finnie provides financial education only. It does not provide personalized financial, investment, legal, or tax advice.
