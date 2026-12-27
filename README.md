# 💧 Revenue Leak Agent

[![tests](https://github.com/sarvagyadwivedicrypto/revenue-leak-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/sarvagyadwivedicrypto/revenue-leak-agent/actions/workflows/tests.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Finds shops that are quietly buying less, looks for a likely reason, and drafts a message for the salesman to approve.** Built for small distributors, who rarely notice until the customer is gone. It never sends anything by itself.

![Demo of the app](docs/demo.gif)

**Contents:** [Video](#explainer-video) · [What it does](#what-it-does) · [Quick start](#quick-start) · [How well it works](#how-well-it-works) · [How the detector works](#how-the-detector-works) · [AI investigation](#optional-let-an-ai-model-investigate) · [Project layout](#project-layout) · [Limits](#limits) · [Data](#data) · [License](#license)

## Explainer video

90 seconds, with captions and a computer-generated voice.

https://github.com/user-attachments/assets/588f5e4d-d7ff-4932-9452-d8fb0ba8a4aa

## What it does

1. **Finds leaks.** It learns the season of each product group and each shop's normal level, then flags gaps too big to be luck.
2. **Investigates.** It checks overdue bills, product groups, bill size, bill frequency and nearby shops.
3. **Drafts a message** in English and Hinglish, with no blame and no numbers.
4. **Waits for a person.** The salesman edits, approves or rejects each one.

It finds three kinds of leak: shops that **stopped**, shops that are **shrinking**, and shops that **dropped one product group**. Shops that closed for a few weeks and came back are not flagged.

## Quick start

You need Python 3.13 and Git. On Windows PowerShell:

```powershell
git clone https://github.com/sarvagyadwivedicrypto/revenue-leak-agent.git
cd revenue-leak-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On Mac or Linux, activate with `source .venv/bin/activate` instead. Then click **Find leaks** in the app.

| Command | What it does |
|---|---|
| `streamlit run app.py` | Opens the salesman's screen |
| `python -m leak_agent run` | Finds leaks and prints the biggest ones |
| `python -m leak_agent run --dataset uk_gifts` | Runs on the real UK sales data |
| `python -m leak_agent benchmark` | Measures the detector on planted leaks |
| `python -m leak_agent evaluate` | Scores it against `data/truth.csv` (this opens the answers) |
| `uvicorn api:app` | Starts the HTTP API, with docs at `/docs` |
| `pytest` | Runs the tests |

## How well it works

The simulated data comes with an answer file. The detector was finished before that file was opened, and nothing was adjusted afterwards. On all 300 shops, 109 of them leaking:

| Measure | Result |
|---|---|
| Alarms that were real (precision) | 98% (91 of 93) |
| Leaks caught (recall) | 83% (91 of 109) |
| Stopped shops caught | 97% (30 of 31) |
| Shrinking shops caught | 93% (37 of 40) |
| Dropped product groups caught | 63% (24 of 38) |
| Shops that closed and came back, wrongly flagged | 0 of 31 |

**What it misses:** mostly dropped product groups, when too few orders were due to be sure. That happens when the drop is recent, the shop orders rarely, or the product is out of season, like fans in winter. Of the leaks older than 90 days, it caught 82 of 89.

**Read these with care:**

- This is simulated data, where most shrinking shops fall by about 90%. Real shops may fade more slowly. In a harder test with planted falls of 30% to 70% (`python -m leak_agent benchmark`), it caught only 53% of shrinking shops.
- The real UK data has no answer file, so its results cannot be scored. It also covers only one year, too short to separate season from real change, so expect more false alarms there.

I also tried a machine-learning model to spot the leaks these rules miss. It did no better than sorting shops by the detector's own score, so the watch list uses that simpler method.

## How the detector works

```mermaid
flowchart LR
    A[Sales and<br>overdue bills] --> B[Learn the season<br>and normal level]
    B --> C[Find gaps too<br>big to be luck]
    C --> D[Investigate<br>rules, Gemini or Claude]
    D --> E[Draft a message]
    E --> F{Salesman}
    F -->|Approve| G[Copy and send<br>by hand]
    F -->|Reject| H[No message]
```

- **Season:** every healthy shop's sales are scaled to the same size and averaged, group by group.
- **Stopped:** at least 4 expected bills are missing, and at least 30 days have passed.
- **Dropped group:** at least 5 expected bills with that group are missing, after allowing for season.
- **Shrinking:** it tries every possible start week and compares bill sizes and bill counts before and after. The fall must be at least 25%, clearly above the shop's usual ups and downs, and still there now.

All limits are in [`leak_agent/config.py`](leak_agent/config.py). The notebook [`stage1.ipynb`](stage1.ipynb) shows the idea step by step.

**The reasons are leads, not facts.** Sales data shows what changed, not why. The app never claims more than medium confidence and always gives the salesman a question to ask.

## Optional: let an AI model investigate

Without a key, fixed rules choose the reason and templates write the message. With a [Google Gemini](https://aistudio.google.com/apikey) or [Anthropic Claude](https://platform.claude.com) API key, the model investigates the biggest leaks by picking which checks to run.

```powershell
Copy-Item .env.example .env   # then add one key to .env
python -m leak_agent run --ai 1
```

- Gemini uses `gemini-3.5-flash-lite` and Claude uses `claude-opus-5-6`. You can change either in `.env`.
- The number is how many leaks the model handles. Start with 1 to see the cost or the limits.
- The shop's name is not sent. Its city, product groups, amounts and dates are.
- **On Gemini's free tier, Google may use what you send to improve its products.** Do not use the free tier with a real business's data.
- Messages with numbers or links are refused, and so are summaries with numbers that no check returned. If the model fails, the rules take over.

## Project layout

```
leak_agent/
  data.py          load and check the files
  detect.py        find the leaks
  investigate.py   look for a likely reason
  messages.py      message templates and safety checks
  llm.py           optional AI agent (Gemini or Claude)
  store.py         cases and decisions (SQLite, or PostgreSQL with DATABASE_URL)
  pipeline.py      runs all the steps
  simulate.py      plants fake leaks for testing
  evaluate.py      the only module that reads the answer file
app.py             Streamlit screen
api.py             FastAPI service
stage1.ipynb       walkthrough
tests/             automated tests
data/              the data files
```

## Limits

- The app and API have no login. Run them only on your own computer.
- Decisions are saved, but the project does not yet track whether a shop came back.

## Screenshot

![A shop with an overdue bill that is buying less](docs/screenshot.jpg)

## Data

- `sales.csv`, `outstanding.csv` and `truth.csv` are **simulated**. They do not describe a real client.
- `real_sales.csv` comes from Chen, D. (2015), [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: rows without a customer removed, product groups guessed from product names, lines summed per bill.

## License

The code is released under the [MIT License](LICENSE). The UK sales data keeps its own licence, CC BY 4.0, as described above.
