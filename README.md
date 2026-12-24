# Campus Knowledge AI

A question-answering assistant for university students, built with Retrieval-Augmented Generation (RAG). It answers from seven Stamford International University documents, cites the page it used, and says so when the documents do not contain the answer.

> Independent student portfolio project. Not an official service of Stamford International University.

![Answer with its source](docs/screenshots/answer.jpg)

## The problem

Information about admissions, academic rules, dates and services is spread across a 43-page handbook, a calendar, brochures and web pages. Students must know which document to open before they can look anything up. A general chatbot does not help, because it has never seen these documents and may invent an answer.

## How it works

```mermaid
flowchart LR
    subgraph Offline [Built once]
        A[7 PDFs] --> B[Extract text and tables]
        B --> C[Clean]
        C --> D[Chunks of up to 120 words]
        D --> E[MiniLM embeddings]
        E --> F[(FAISS index)]
        D --> G[(BM25 index)]
    end
    subgraph Online [Every question]
        Q[Question] --> R[Rewrite if follow-up]
        R --> S[Hybrid search]
        S --> T[Top 5 passages]
        T --> U[LLM with grounding rules]
        U --> V[Verify citations]
        V --> W[Answer and sources]
    end
    F --> S
    G --> S
```

| Stage | Choice | Reason |
|---|---|---|
| Extraction | PyMuPDF, with handbook table rows written as `Column: value` | Plain extraction separates a grade from its percentage |
| Cleaning | Remove web menus, footers and contents pages; rebuild the calendar grid as dated sentences | They match many questions but answer none |
| Chunking | 120 words, 30 overlap, split at section headings, never across pages | Fits the embedding model's 256-token limit and gives each passage one page to cite |
| Embeddings | all-MiniLM-L6-v2, 384 dimensions | Small and fast on a CPU |
| Search | FAISS exact search + BM25, merged by Reciprocal Rank Fusion | Meaning and exact words fail on different questions |
| Generation | Qwen 2.5 3B through Ollama; Claude API optional | Free, private and offline by default |
| Citations | Checked in code against the passage text | A small model often picks the wrong source number |

## Dataset

Seven PDFs, 63 pages, 211 passages after processing. Four handbook pages are excluded because they hold only photos or the table of contents.

The PDFs are **not included**, because they belong to the university. The handbook file is named 2024, but its cover says **2022**, so some rules may be out of date.

## Evaluation

64 questions: 48 answerable, each tied to a checked quote in the PDFs, and 16 the documents cannot answer.

- **Dev** (24): used to choose settings.
- **Test** (24): run once, then used to find problems.
- **Holdout** (16): written after those problems were fixed, before being run. **This is the fairest estimate of real performance.**

### Answers (Qwen 2.5 3B)

| | Test, first run | Test, after fixes | Holdout | Holdout, same model without documents |
|---|---:|---:|---:|---:|
| Answerable questions correct | 16/18 | 18/18 | **8/12** | 1/12 |
| Answerable questions wrongly refused | 0/18 | 0/18 | 3/12 | 9/12 |
| Unanswerable questions refused | 5/6 | 5/6 | 4/4 | 4/4 |
| Answers citing an expected page | 78% | 100% | 89% | n/a |

Median time per answer was about 0.9 seconds on an AMD Radeon RX 7600S laptop GPU. It will be slower on a CPU alone.

In every split, all numbers, emails and web addresses in the answers appeared in the retrieved passages.

### Retrieval (top 5 passages, page level)

| Mode | Dev hit rate | Test hit rate | Holdout hit rate | Holdout MRR |
|---|---:|---:|---:|---:|
| Dense | 0.94 | 0.94 | 0.83 | 0.68 |
| BM25 | 0.94 | 1.00 | 0.92 | 0.75 |
| Hybrid (used) | 1.00 | 1.00 | 0.83 | 0.71 |

Hybrid was chosen on the dev set. BM25 did slightly better on the holdout, a difference of one question, which is too small to justify switching.

### What the evaluation led to

The first test run gave a wrong grade range and a wrong advisor name. In both cases the right page had been found, but the table on it had been flattened into loose cells. Rebuilding table rows fixed both. Checking citations in code raised citation accuracy on the test set from 78% to 100%.

### Remaining failures

- "Which months can I start the IT program?" and "Am I still insured after I graduate?": the right page was not retrieved.
- "Can I transfer a course where I got a D?": the rule says "C or higher", and the model refused instead of reasoning from it.
- The dual-award table has no header row on its second page, and the model read the wrong row.

### Limits of this evaluation

- The questions were written with knowledge of the documents, so real student wording will be harder.
- The set is small: one holdout question is worth 8 percentage points.
- Correctness is checked by looking for required facts, not by human graders.

## Run it

Requires Python 3.11 and [Ollama](https://ollama.com). Commands are for Windows PowerShell.

```powershell
git clone https://github.com/SwanHtetHarry/Campus-Knowledge-AI.git
cd Campus-Knowledge-AI
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

Put the PDFs in `data/raw/` using the file names listed in `src/config.py`, then:

```powershell
python -m src.build_index
streamlit run app.py --server.address localhost
```

To use the Claude API, copy the settings from `.env.example` into `.env` and set `LLM_PROVIDER=claude`. Never commit `.env`.

### Tests and evaluation

```powershell
python -m pytest
python -m evaluation.make_questions
python -m evaluation.evaluate_retrieval
python -m evaluation.evaluate_answers --fresh
python -m evaluation.evaluate_answers --fresh --baseline
```

### Deployment

Not deployed yet. Before publishing:

1. Get permission to share the university documents. The search index and the saved evaluation answers also contain their text.
2. Use `LLM_PROVIDER=claude` on hosts such as Streamlit Community Cloud, which cannot run Ollama. Keep the key in the host's secret store and set a spending limit.
3. Make the index available to the host, because `data/` and `vector_store/` are not in Git.

## Project structure

```
app.py                  Streamlit interface
src/
  config.py             All settings
  extraction.py         PDF text and tables
  preprocessing.py      Cleaning and calendar parser
  chunking.py           Passages with page and section
  embeddings.py         Sentence Transformer
  vector_store.py       FAISS save and load
  retrieval.py          Dense, BM25 and hybrid search
  llm.py                Ollama and Claude
  pipeline.py           RAG flow and citation checks
  build_index.py        Runs the offline steps
evaluation/             Questions, scripts and results
notebooks/              Exploration and step-by-step walkthrough
tests/                  Unit and interface tests
docs/                   Interview notes and portfolio text
```

## Future improvements

- Collect real student questions and have people grade the answers.
- Add a reranker, and compare a stronger embedding model.
- Carry table headers over to the next page.
- Support Thai questions and documents.
- Show each document's date and warn when it is old.

## Author

**Swan Htet (Harry Li)**, final-year Information Technology student, Stamford International University, Bangkok
GitHub: https://github.com/SwanHtetHarry
