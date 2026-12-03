# 🧬 Multi-Agent Systems Biology Target Funnel

Turns a list of human genes into a prioritised, referenced target dossier.

```
genes -> STRING (mapping + network) -> hub selection -> Enrichr (KEGG, OMIM)
      -> PubMed abstracts -> Writer agent -> Reviewer agent + citation check
```

## Design

| Layer | File | Role |
|---|---|---|
| Deterministic pipeline | `pipeline.py` | API calls, graph metrics, filtering, references |
| LLM agents | `agents.py` | Writer, Reviewer, citation check |
| Interface | `app.py` | Streamlit UI, caching, exports |

Only the Writer and Reviewer are LLM agents. Data retrieval and statistics are plain code so
that they are reproducible and testable.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q          # offline tests
```

Enter a Groq key in the sidebar or set `GROQ_API_KEY`. Without a key the data tabs still work.
`NCBI_API_KEY` is optional and raises the PubMed rate limit.

## Safeguards

- Failed API calls are reported, never replaced with simulated data.
- Enrichment terms must pass adjusted p <= 0.05.
- Reference lists are built by code; PMIDs in the LLM draft are checked against the evidence.
- Generic literature searches are labelled as such.

## Limitations

- Hub selection is a heuristic with no null model.
- Small hand-picked gene lists carry study bias, and Enrichr's default background is not tailored
  to your experiment.
- The citation check confirms that a PMID was supplied, not that the paper supports the sentence.
- PubMed retrieval is a shallow sample of titles and abstracts.
