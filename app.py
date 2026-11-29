import os
from openai import OpenAI

import streamlit as st
import pandas as pd

from workflow import finance_graph
from finance_tools import (
    calculate_monthly_savings,
    analyze_portfolio
)

from market_tools import get_stock_quote

from rag_tools import search_knowledge, load_articles

st.set_page_config(
    page_title="Finnie AI Finance Assistant",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Finnie AI Finance Assistant")
st.write("Your multi-agent financial education assistant")

# Temporary cloud API diagnostic
with st.expander("Cloud API Diagnostic"):
    if st.button("Test OpenAI Connection"):
        try:
            key = os.getenv("OPENAI_API_KEY")
            model_name = os.getenv(
                "OPENAI_MODEL", "gpt-4.1-mini"
            )

            if not key:
                st.error("OPENAI_API_KEY is missing.")
            else:
                client = OpenAI(api_key=key)

                result = client.responses.create(
                    model=model_name,
                    input="Reply with exactly: FINNIE_OK"
                )

                st.success(
                    f"OpenAI response: {result.output_text}"
                )

    
        except Exception as e:
            st.error(
                f"OpenAI diagnostic failed: "
                f"{type(e).__name__}"
            )

            status = getattr(e, "status_code", None)

            if status is not None:
                st.write(f"HTTP status: {status}")

            body = getattr(e, "body", None)

            if isinstance(body, dict):
                st.write("Error type:", body.get("type"))
                st.write("Error code:", body.get("code"))

    if st.button("List Available OpenAI Models"):
        try:
            client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY")
            )

            models = client.models.list()

            model_ids = sorted(
                m.id for m in models.data
                if m.id.startswith(("gpt-", "o"))
            )

            st.write("Models visible to this API key:")
            st.write(model_ids)

        except Exception as e:
            st.error(
                f"Model listing failed: {type(e).__name__}"
            )


# Temporary LangGraph diagnostic
from workflow import router, finance_graph, model

if st.button("Test LangGraph Router"):
    st.write(
        "LangGraph model:",
        getattr(model, "model_name", "Unknown")
    )

    test_state = {
        "question": "What is an ETF?",
        "agent": "",
        "answer": "",
        "portfolio_data": None
    }

    try:
        st.info("Calling LangGraph router...")

        route_result = router(test_state)

        st.success("Router completed!")
        st.write("Selected agent:", route_result["agent"])

    except Exception as e:
        st.error(f"Router failed: {type(e).__name__}")

        if getattr(e, "status_code", None):
            st.write("HTTP status:", e.status_code)

        body = getattr(e, "body", None)
        if isinstance(body, dict):
            st.write("Error code:", body.get("code"))


if st.button("Test Complete LangGraph Workflow"):
    try:
        st.info("Starting finance_graph.invoke()...")

        result = finance_graph.invoke({
            "question": "What is an ETF?",
            "agent": "",
            "answer": "",
            "portfolio_data": None
        })

        st.success("LangGraph completed!")
        st.write("Selected agent:", result["agent"])
        st.write("Answer:", result["answer"])

    except Exception as e:
        st.error(
            f"Workflow failed: {type(e).__name__}"
        )

        if getattr(e, "status_code", None):
            st.write("HTTP status:", e.status_code)

        body = getattr(e, "body", None)
        if isinstance(body, dict):
            st.write("Error code:", body.get("code"))

            # Do not print raw exceptions: they may
            # contain sensitive request information.

chat_tab, portfolio_tab, markets_tab, goals_tab, knowledge_tab = st.tabs([
    "💬 Chat",
    "📊 Portfolio",
    "📈 Markets",
    "🎯 Goals",
    "📚 Knowledge"
])

# -----------------------------------------
# TAB 1: Multi-agent chatbot
# -----------------------------------------
with chat_tab:

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("agent"):
                st.caption(f"Agent: {msg['agent']}")

    question = st.chat_input("Ask Finnie a financial question...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # with st.chat_message("user"):
        #     st.write(question)

        # with st.chat_message("assistant"):
        try:
            with st.spinner("Finnie is thinking..."):
                result = finance_graph.invoke({
                    "question": question,
                    "agent": "",
                    "answer": "",
                    "portfolio_data": st.session_state.get(
                        "portfolio_data"
                    )
                })

                answer = result["answer"]
                agent = result["agent"]

                    # st.write(answer)
                    # st.caption(f"Agent: {agent}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "agent": agent
                })

        except Exception as e:
            st.error(f"Error: {e}")

        st.rerun()
# -----------------------------------------
# TAB 2: Portfolio Analyzer
# -----------------------------------------
with portfolio_tab:

    st.header("Portfolio Analysis")

    st.write(
        "Upload a CSV file containing "
        "Symbol, AssetClass and Value."
    )

    uploaded_file = st.file_uploader(
        "Upload portfolio CSV",
        type=["csv"]
    )

    if uploaded_file is None:
        st.session_state["portfolio_data"] = None

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            result = analyze_portfolio(df)

            st.session_state["portfolio_data"] = (
                df.to_dict(orient="records")
            )

            st.subheader("Your holdings")
            st.dataframe(df, hide_index=True)

            st.metric(
                "Total Portfolio Value",
                f"${result['total_value']:,.2f}"
            )

            st.subheader("Asset Allocation")

            allocation_df = pd.DataFrame({
                "Asset Class": list(
                    result["allocation"].keys()
                ),
                "Percentage": list(
                    result["allocation"].values()
                )
            })

            st.dataframe(
                allocation_df,
                hide_index=True
            )

            st.bar_chart(
                allocation_df.set_index(
                    "Asset Class"
                ),
                horizontal=True
            )



            st.write(
                "Largest holding:",
                result["largest_holding"],
                f"({result['largest_holding_percent']:.2f}%)"
            )

            st.info(
                "This analysis measures allocation "
                "and concentration, not total portfolio risk."
            )

        except Exception as e:
            st.error(f"Portfolio error: {e}")

# -----------------------------------------
# TAB 3: Market Analysis
# -----------------------------------------
with markets_tab:

    st.header("Stock Market Analysis")

    symbol = st.text_input(
        "Enter a stock ticker",
        value="AAPL",
        max_chars=20
    )

    if st.button("Get Stock Quote"):

        try:
            quote = get_stock_quote(symbol)

            st.subheader(
                f"{quote['symbol']} Stock Quote"
            )

            st.metric(
                "Latest Available Price",
                f"${quote['price']:,.2f}",
                f"{quote['change_percent']:+.2f}%"
            )

            st.write(
                f"**Price change:** "
                f"${quote['change']:+,.2f}"
            )

            st.write(
                f"**Trading volume:** "
                f"{quote['volume']:,}"
            )

            st.write(
                f"**Trading date:** "
                f"{quote['latest_trading_day']}"
            )

            st.caption(
                "Source: Alpha Vantage. "
                "End-of-day quote; not a live "
                "intraday price."
            )

        except ValueError as e:
            st.warning(str(e))

# -----------------------------------------
# TAB 4: Financial Goal Planner
# -----------------------------------------
with goals_tab:

    st.header("Financial Goal Planner")

    target = st.number_input(
        "Savings target ($)",
        min_value=0.0,
        value=100000.0,
        step=1000.0
    )

    current = st.number_input(
        "Current savings ($)",
        min_value=0.0,
        value=0.0,
        step=1000.0
    )

    years = st.number_input(
        "Years to reach your goal",
        min_value=1,
        max_value=100,
        value=10
    )

    rate = st.number_input(
        "Assumed annual return (%)",
        min_value=-99.0,
        max_value=30.0,
        value=5.0,
        step=0.5
    )

    if st.button("Calculate Monthly Savings"):
        try:
            monthly = calculate_monthly_savings(
                target=target,
                current_savings=current,
                years=years,
                annual_return=rate / 100
            )

            st.metric(
                "Required Monthly Savings",
                f"${monthly:,.2f}"
            )

            st.write(
                "This is an illustrative projection, "
                "not a guaranteed investment outcome."
            )

        except ValueError as e:
            st.error(str(e))


# -----------------------------------------
# TAB 5: Financial Knowledge Base
# -----------------------------------------
with knowledge_tab:

    st.header("Financial Knowledge Base")

    try:
        articles = load_articles()

        st.metric(
            "Knowledge Articles",
            len(articles)
        )

        st.write(
            "Search Finnie's financial education "
            "knowledge base using semantic similarity."
        )

        search_query = st.text_input(
            "Search financial concepts",
            placeholder="Example: What is diversification?"
        )

        if st.button("Search Knowledge"):

            if not search_query.strip():
                st.warning("Please enter a question.")

            else:
                results = search_knowledge(
                    search_query,
                    top_k=3
                )

                for result in results:
                    st.subheader(result["title"])

                    st.caption(
                        f"Source: {result['source']}"
                    )

                    st.write(result["content"])

                    st.write(
                        f"Similarity score: "
                        f"{result['similarity']:.3f}"
                    )

                    st.markdown(
                        f"[Read original source]"
                        f"({result['url']})"
                    )

                    st.divider()

    except (FileNotFoundError, ValueError) as e:
        st.error(f"Knowledge base error: {e}")


st.caption(
    "Educational purposes only. "
    "Not personalized financial or tax advice."
)
st.divider()
