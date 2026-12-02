# AI Data Analyst

**An AI-powered data analysis web app: upload a dataset, clean it, explore it, ask questions in plain English and export a professional report.**

Built with Python, Streamlit, Pandas, Plotly and the OpenAI API.

![Dashboard](docs/dashboard.png)

---

## Features

| Page | What it does |
|---|---|
| **Dashboard** | KPI cards (rows, columns, missing values, duplicates, numeric/categorical columns, memory, data-quality score), automatic charts, data preview |
| **Upload Dataset** | Drag-and-drop CSV / XLSX / XLS (up to 200 MB). Validates the extension, size and file signature, detects the encoding, separator and date columns, and lets you pick an Excel sheet. Clear error messages for corrupted files |
| **Data Cleaning** | Detects missing values, duplicates and outliers (IQR and Z-score). Fill or drop missing values, cap or remove outliers, Min-Max or standard scaling. **Every change is previewed and applied only after you confirm; the original upload is kept and can be restored** |
| **Exploratory Data Analysis** | Descriptive statistics (mean, median, mode, std, min/max, quartiles, skewness, kurtosis), distributions, Pearson/Spearman/Kendall correlations, missing-value analysis, outliers, category frequencies |
| **AI Data Assistant** | Chat with your data in natural language. Answers are **computed with pandas on the real data**, explained in plain language and shown with a chart and the exact table used |
| **Visualizations** | Interactive builder for bar, line, area, pie, scatter (with trend line), histogram, box and heatmap charts, plus auto-suggested charts. One-click PNG download |
| **Sales Analytics** | Revenue, orders, average order value, revenue growth, profit and margin. Monthly trend, sales by category and region, top products, category × region matrix. Filters for date range, category and region |
| **Business Insights** | Grounded findings grouped into performance, patterns, positive and negative trends, opportunities, unusual patterns and recommendations, plus an optional AI executive summary |
| **Export Reports** | Cleaned data (CSV / Excel with statistics sheets), summary statistics, charts (PNG zip), insights (Markdown) and a multi-page **PDF report** |

The app works **without an API key**. Questions are then answered by a built-in rule-based engine, which is clearly labelled in the chat. Adding an OpenAI key enables full natural-language understanding and AI-written summaries.

---

## How the AI assistant stays safe and truthful

Letting a language model write and run Python is risky: it can run arbitrary code, and it can make up numbers. This app never does that.

```
 Question ──► 1. PLAN ──► 2. VALIDATE ──► 3. EXECUTE ──► 4. EXPLAIN
              LLM returns   whitelist      pandas runs     LLM explains ONLY
              a JSON plan   check          on real data    the computed result
```

1. **Plan.** The model receives only the *schema*: column names, types, value ranges and up to 8 labels for low-cardinality text columns, which can be switched off. It never receives raw rows. It replies with a small JSON *query plan*, for example `{"operation": "group", "group_by": "Region", "column": "Revenue", "agg": "sum"}`.
2. **Validate.** [`validate_plan`](modules/ai_assistant.py) accepts only 10 whitelisted operations, 8 aggregations and 10 filter operators. It also checks that every column exists and that numeric aggregations are used only on numeric columns. Anything else is rejected.
3. **Execute.** The plan is translated into fixed pandas calls. **No model-generated code is ever executed.**
4. **Explain.** The model is given the computed result and told to use only those numbers. The result table and the validated plan are always shown under the answer, so every claim can be checked.

If a question needs data that isn't in the dataset, the assistant says so instead of guessing. If the OpenAI API fails (bad key, rate limit, network problem), the app falls back to the rule-based engine and shows a notice.

---

## Tech stack

- **Frontend:** Streamlit with multipage navigation and custom CSS (Inter font, indigo/purple theme, responsive KPI cards)
- **Data:** Pandas, NumPy, scikit-learn (scaling), SciPy
- **Charts:** Plotly / Plotly Express (interactive), Matplotlib + Seaborn (PDF and PNG export)
- **AI:** OpenAI Chat Completions API in JSON mode
- **Reports:** fpdf2 (PDF), openpyxl (Excel)
- **Tests:** pytest + Streamlit `AppTest`

## Project structure

```
ai-data-analyst/
├── app.py                     # Entry point: page config, theme, navigation
├── requirements.txt
├── .env.example               # Template for your API key (copy to .env)
├── .streamlit/
│   ├── config.toml            # Theme colours, upload limit
│   └── secrets.toml.example   # Template for Streamlit Cloud secrets
├── views/                     # One file per page, each exposes render()
│   ├── dashboard.py  upload.py  cleaning.py  eda.py  assistant.py
│   └── visualizations.py  sales.py  insights.py  export.py
├── modules/                   # Business logic, no UI code, unit-tested
│   ├── data_loader.py         # Reading and validating files, schema info
│   ├── data_cleaner.py        # Missing values, duplicates, outliers, scaling
│   ├── eda.py                 # Statistics, correlations, frequencies
│   ├── visualization.py       # Plotly chart builders + auto chart picker
│   ├── ai_assistant.py        # Query planner, validator, executor, explainer
│   ├── llm_client.py          # OpenAI wrapper with friendly error handling
│   ├── business_insights.py   # Sales KPIs and grounded insight facts
│   └── report_generator.py    # CSV / Excel / PDF exports
├── components/                # Reusable UI pieces (cards, sidebar, charts)
├── utils/                     # config, validation, helpers, session state
├── assets/                    # styles.css, logo
├── sample_data/
│   ├── sales_data.csv         # 628 demo orders (2024–2025)
│   └── generate_sample.py     # Script that generates it
└── tests/                     # 52 tests: modules + every page
```

The `views/` folder is an addition to the suggested structure. It keeps `app.py` short and puts each page in its own file.

---

## Run it locally

**Requirements:** Python 3.10 or newer (tested with 3.12).

```bash
# 1. Get the code
git clone https://github.com/<your-username>/ai-data-analyst.git
cd ai-data-analyst

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) add your OpenAI key
copy .env.example .env        # Windows   (macOS/Linux: cp .env.example .env)
# then edit .env and paste your key after OPENAI_API_KEY=

# 5. Start the app
streamlit run app.py
```

The app opens at **http://localhost:8501**. It starts with the sample sales dataset loaded, so every page has something to show straight away.

### Run the tests

```bash
pip install pytest
pytest tests -q
```

The suite covers clean data, missing values, duplicates, outliers, numeric-only, categorical-only, a 200,000-row file and invalid or corrupted uploads. It also checks that unsafe or invented AI plans are rejected, that AI answers match pandas, that the app falls back when the API fails, and that every page renders.

---

## Deploy

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "AI Data Analyst"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-data-analyst.git
git push -u origin main
```

`.gitignore` already excludes `.env`, `.streamlit/secrets.toml` and `.venv/`, so your API key is never uploaded. Check with `git status` before your first push.

### 2. Deploy on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository, branch `main` and main file `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   OPENAI_API_KEY = "sk-..."
   OPENAI_MODEL = "gpt-4o-mini"
   ```
5. Click **Deploy**. After a minute or two you get a public `https://<name>.streamlit.app` link.

To change the key later, use **App settings → Secrets**. No code change is needed.

---

## Configuration

| Setting | Where | Default |
|---|---|---|
| `OPENAI_API_KEY` | `.env` or Streamlit secrets | none (offline mode) |
| `OPENAI_MODEL` | `.env` or Streamlit secrets | `gpt-4o-mini` |
| `OPENAI_BASE_URL` | `.env` or Streamlit secrets | none (OpenAI). Set it to use another OpenAI-compatible provider |
| Max upload size | `.streamlit/config.toml` (`maxUploadSize`) and `utils/config.py` | 200 MB |
| Theme colours | `.streamlit/config.toml`, `assets/styles.css`, `utils/config.py` | `#4527E8` / `#6C63FF` |

### Using Google Gemini instead of OpenAI

The app talks to any OpenAI-compatible API. For a free Google AI Studio key, set:

```
OPENAI_API_KEY=<your Google key>
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-3.5-flash-lite
```

The sidebar shows which provider and model are connected. Free tiers have low rate limits. If one is hit, the assistant falls back to the offline engine for that question and shows a notice.

## Security notes

- API keys are read only from environment variables or Streamlit secrets and are never hard-coded or logged.
- Uploaded files are checked by extension, size and magic bytes before parsing. A renamed or corrupted file is rejected with a clear message.
- Model output is treated as data (a JSON plan), never as code.
- Only the schema and computed aggregates are sent to OpenAI, never full rows. Category examples can be switched off in the chat page.
- Uploaded data lives only in the user's session memory and is not written to disk.

## Sample dataset

`sample_data/sales_data.csv` is synthetic and generated by `generate_sample.py`. It has 620 orders plus 8 deliberate duplicates (628 rows) from January 2024 to December 2025, across 4 categories, 18 products and 4 regions. The data includes seasonality, roughly 14% year-over-year growth and category-specific margins. A few problems are injected on purpose (30 missing values, 8 duplicates and some bulk-order outliers) to demonstrate the cleaning module.
