# 📰 Equity Research News Tool (LangChain + Groq + NewsAPI + Streamlit)

An end-to-end news research application for equity research analysts. Enter a company,
industry or market topic; the app retrieves recent news article metadata from **NewsAPI**
and uses a **Groq-hosted LLM** (through **LangChain**) to write a grounded summary with sources.

## Technologies

| Component | Purpose |
|-----------|---------|
| Python 3.10+ | Language |
| LangChain (`langchain-core`, `langchain-groq`) | Prompt template + LCEL chain (`prompt \| llm \| parser`) |
| Groq API (`ChatGroq`) | Fast LLM inference (default `llama-3.3-70b-versatile`) |
| NewsAPI (`newsapi-python`) | Recent news article metadata |
| Streamlit | Web user interface |
| python-dotenv | Loads API keys from `.env` |

## Project structure

```
news_research_tool/
├── app.py                 # Streamlit UI
├── langchain_config.py    # NewsAPI retrieval, article processing, LangChain + Groq chain
├── .env                   # Your API keys (never commit)
├── .env.example           # Template for .env
├── .gitignore
├── requirements.txt
├── README.md
└── tests/test_news_tool.py  # Offline tests (no keys needed)
```

## Setup

```bash
cd news_research_tool
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### API configuration

1. Groq key: https://console.groq.com/keys  
2. NewsAPI key: https://newsapi.org/register  
3. Open `.env` and replace the placeholders:

```
GROQ_API_KEY=gsk_...
NEWS_API_KEY=...
GROQ_MODEL=llama-3.3-70b-versatile
```

## Run

```bash
python -m streamlit run app.py
```

Open the local URL (usually http://localhost:8501), type a query such as
`Semiconductor industry` and click **Get News**.

## Workflow

User query → Streamlit input → NewsAPI retrieval → Article metadata processing →
LangChain prompt → Groq-hosted LLM → Streamlit summary and sources.

The summary contains: executive summary, key news developments, potential business/market
implications, risks & uncertainties, and sources with links. The prompt instructs the model
to use **only** the retrieved articles, not to invent facts, and to separate reported facts
from implications.

## Features

- Grounded summaries with source links (Phases 1–4)
- Sidebar **model selection** among Groq models (Phase 7.4)
- **Filters**: number of articles, sort order, date range, source domains (Phase 7.2)
- **Article cards** with source, date and link; loading spinners (Phase 7.2)
- **Download summary** as Markdown and recent-query history (Phase 7.3)
- Clear error messages for invalid keys, rate limits, unavailable models, network errors
- Input validation (empty query, invalid date range, missing keys)

## Testing

Offline tests (mocked APIs) – check article formatting, NewsAPI parameters, the LangChain
chain and the Streamlit UI (empty query warning, full flow, no-articles message):

```bash
python -m unittest discover tests -v
```

Manual test queries (Phase 5.2): *Artificial intelligence investments, Electric vehicle market,
Semiconductor industry, Reliance Industries, Global supply chain disruptions*, an empty query
(→ warning) and an unrelated query (→ "No relevant news articles found").

## Limitations

- NewsAPI returns only title/description metadata, not full text; descriptions can be incomplete.
- The free NewsAPI plan covers roughly the last 30 days, is delayed and is for development use only.
- Groq models and rate limits depend on your account; check https://console.groq.com/docs/models.
- LLM output can still contain errors – verify important claims against the original articles.
- Not investment advice.

## Deployment notes

Install in a clean environment, store keys in the platform's secret manager
(e.g. Streamlit Community Cloud → *Secrets*), never commit `.env`, and check that your
Groq and NewsAPI plans permit the intended usage.
