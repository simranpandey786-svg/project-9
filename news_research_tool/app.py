"""
app.py
------
Streamlit front-end for the Equity Research News Tool.

Run with:
    python -m streamlit run app.py
"""

from datetime import date, datetime, timedelta

import streamlit as st

from langchain_config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    build_llm_chain,
    get_news_articles,
    missing_keys,
    summarize_articles,
)

st.set_page_config(page_title="Equity Research News Tool", page_icon="📰", layout="wide")

# Saved query history for this browser session (Phase 7.3)
if "history" not in st.session_state:
    st.session_state.history = []


def explain_error(exc):
    """Map an API / network exception to a helpful message for the user."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if "apikey" in text or "401" in text or "authentication" in text or "invalid api key" in text:
        return "Invalid API key. Check GROQ_API_KEY and NEWS_API_KEY in your .env file."
    if "ratelimit" in text or "rate limit" in text or "429" in text or "ratelimited" in text:
        return "API rate limit reached. Wait a little and try again."
    if "model" in text and ("not found" in text or "decommissioned" in text or "404" in text):
        return "The selected Groq model is unavailable. Choose another model in the sidebar."
    if "parameterinvalid" in text or "too far in the past" in text:
        return "NewsAPI rejected the date range (free plan allows roughly the last 30 days)."
    if "connection" in text or "timeout" in text or "resolve" in text:
        return "Network error. Check your internet connection."
    return ("Unable to complete the request. Check API keys, model availability, "
            "API limits, and your internet connection.")


# ---------------------------------------------------------------------------
# Sidebar – settings and filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_ids = list(AVAILABLE_MODELS)
    if DEFAULT_MODEL not in model_ids:
        model_ids.insert(0, DEFAULT_MODEL)
    model = st.selectbox(
        "Groq model",
        model_ids,
        index=model_ids.index(DEFAULT_MODEL),
        format_func=lambda m: AVAILABLE_MODELS.get(m, m),
    )

    st.header("🔎 Filters")
    page_size = st.slider("Number of articles", 3, 20, 10)
    sort_label = st.selectbox("Sort by", ["Newest first", "Most relevant", "Most popular"])
    sort_by = {"Newest first": "publishedAt", "Most relevant": "relevancy",
               "Most popular": "popularity"}[sort_label]
    today = date.today()
    from_date = st.date_input("From date", today - timedelta(days=29), max_value=today)
    to_date = st.date_input("To date", today, max_value=today)
    domains = st.text_input("Sources (optional)", placeholder="reuters.com, cnbc.com")

    if st.session_state.history:
        st.header("🕘 Recent queries")
        for past in reversed(st.session_state.history[-5:]):
            st.caption(f"• {past}")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("📰 Equity Research News Tool")
st.write("Retrieve and summarize recent news using Groq.")

missing = missing_keys()
if missing:
    st.error(f"Missing API key(s): {', '.join(missing)}. Add them to the .env file and restart the app.")

query = st.text_input("Research Query", placeholder="Enter a company, industry, or market topic")

if st.button("Get News", type="primary"):
    if not query.strip():
        st.warning("Please enter a research query.")
    elif from_date > to_date:
        st.warning("'From date' must be on or before 'To date'.")
    elif missing:
        st.warning("Add the missing API keys before searching.")
    else:
        try:
            # Step 1 – retrieve article metadata from NewsAPI
            with st.spinner("Retrieving news articles..."):
                clean_domains = ",".join(d.strip() for d in domains.split(",") if d.strip())
                articles = get_news_articles(
                    query.strip(), page_size=page_size, from_date=from_date,
                    to_date=to_date, domains=clean_domains or None, sort_by=sort_by,
                )
                summaries = summarize_articles(articles)

            if summaries:
                # Step 2 – grounded summary from the Groq LLM via LangChain
                with st.spinner(f"Generating news summary with {model}..."):
                    response = build_llm_chain(model).invoke(
                        {"query": query.strip(), "summaries": summaries}
                    )
                st.session_state.history.append(query.strip())

                col_summary, col_articles = st.columns([3, 2], gap="large")
                with col_summary:
                    st.write("### News Summary")
                    st.markdown(response)
                    report = (f"# News Research: {query.strip()}\n\n"
                              f"_Generated {datetime.now():%Y-%m-%d %H:%M} with {model}_\n\n"
                              f"{response}\n\n---\n\n## Retrieved articles\n\n{summaries}")
                    st.download_button("⬇️ Download summary (.md)", report,
                                       file_name="news_summary.md", mime="text/markdown")

                with col_articles:
                    st.write(f"### Articles ({len(articles)})")
                    for i, a in enumerate(articles, start=1):
                        with st.container(border=True):
                            source = (a.get("source") or {}).get("name") or "Unknown source"
                            published = (a.get("publishedAt") or "")[:10]
                            st.markdown(f"**{i}. {a.get('title') or 'Untitled'}**")
                            st.caption(f"{source} · {published}")
                            if a.get("description"):
                                st.write(a["description"])
                            if a.get("url"):
                                st.markdown(f"[Read original article →]({a['url']})")

                with st.expander("View Retrieved Articles (raw text sent to the LLM)"):
                    st.text(summaries)
            else:
                st.warning("No relevant news articles found. Try a broader query or date range.")
        except Exception as exc:  # show a friendly message instead of a stack trace
            st.error(explain_error(exc))
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}")

st.caption("Summaries use only NewsAPI metadata (title, description, source, date). "
           "Verify important claims against the original articles. Not investment advice.")
