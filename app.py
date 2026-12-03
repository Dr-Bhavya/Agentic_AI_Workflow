"""
Multi-Agent Systems Biology Target Funnel (Streamlit UI).

Run with: streamlit run app.py
"""

import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import streamlit as st

import agents
import pipeline

st.set_page_config(page_title="Target Discovery Studio", page_icon="🧬", layout="wide")

DEFAULT_GENES = "SERPINE1\nMMP1\nMMP7\nTGFB1\nEGFR\nSTAT3\nVEGFA\nIL6\nAKT1"
KEGG_LIBRARIES = ["KEGG_2021_Human", "KEGG_2026"]
HUB_COLOR, OTHER_COLOR = "#00B8D4", "#D5DADF"


# Failed calls raise, and Streamlit does not cache exceptions, so only good results are reused.
@st.cache_data(ttl=3600, show_spinner=False)
def cached_network(genes: tuple, score: int):
    result = pipeline.run_network_step(list(genes), score)
    return result, dict(result["topology"].attrs)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_enrichment(genes: tuple, hubs: tuple, kegg_library: str):
    libraries = {"KEGG Pathway": kegg_library, "OMIM Disease": "OMIM_Disease"}
    return pipeline.run_enrichment_step(list(genes), list(hubs), libraries)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_evidence(gene: str, terms: tuple, _api_key: str):
    return pipeline.fetch_gene_evidence(gene, list(terms), api_key=_api_key)


def run_pipeline(settings: dict) -> dict:
    warnings = []
    with st.status("Running the discovery pipeline...", expanded=True) as status:
        try:
            st.write("1. 🕸️ Mapping identifiers and building the STRING network")
            genes = pipeline.parse_gene_list(settings["genes_text"])
            pipeline.validate_genes(genes)
            network, attrs = cached_network(tuple(genes), settings["score"])
        except pipeline.PipelineError as exc:
            status.update(label="Pipeline halted", state="error")
            st.error(str(exc))
            st.stop()

        genes, topology = network["genes"], network["topology"]
        hubs = topology.loc[topology["Hub"], "Gene"].tolist()
        if network["renamed"]:
            warnings.append("Aliases resolved: " + ", ".join(
                f"{a} → {b}" for a, b in network["renamed"].items()))
        if network["unmapped"]:
            warnings.append("Not recognised by STRING and excluded: " + ", ".join(network["unmapped"]))
        if not hubs:
            warnings.append("No gene cleared a hub threshold; the network has no standout node.")
        elif attrs.get("votes_required") == 1:
            warnings.append("No gene cleared 2 of 3 thresholds, so the rule was relaxed to 1 of 3.")

        st.write("2. 🧬 Running enrichment (Enrichr)")
        try:
            enrichment = cached_enrichment(tuple(genes), tuple(hubs), settings["kegg_library"])
        except pipeline.PipelineError as exc:
            enrichment = {"KEGG Pathway": None, "OMIM Disease": None}
            warnings.append(str(exc))

        st.write("3. 📚 Retrieving PubMed abstracts")
        term_map = pipeline.build_gene_term_map(
            {k: v for k, v in enrichment.items() if v is not None})
        evidence = []
        for gene in hubs[: settings["lit_genes"]]:
            try:
                evidence += cached_evidence(gene, tuple(term_map.get(gene, [])), settings["ncbi_key"])
            except pipeline.PipelineError as exc:
                warnings.append(f"{gene}: {exc}")

        dossier, review, bad_pmids = None, None, []
        if not settings["groq_key"]:
            warnings.append("No Groq API key, so the LLM agents were skipped. Data tabs are complete.")
        else:
            data_prompt = agents.build_data_prompt(genes, topology, enrichment, evidence)
            try:
                st.write("4. ✍️ Writer agent drafting the dossier")
                dossier = agents.write_dossier(data_prompt, settings["model"], settings["groq_key"])
                bad_pmids = agents.unknown_citations(dossier, evidence)
                if settings["use_reviewer"]:
                    st.write("5. 🔎 Reviewer agent auditing the draft")
                    review = agents.review_dossier(
                        data_prompt, dossier, settings["model"], settings["groq_key"])
            except agents.AgentError as exc:
                warnings.append(str(exc))

        status.update(label="Pipeline finished" + (" with warnings" if warnings else ""),
                      state="complete", expanded=False)

    return {
        "genes": genes, "graph": network["graph"], "topology": topology,
        "thresholds": attrs.get("thresholds", {}), "hubs": hubs, "enrichment": enrichment,
        "evidence": evidence, "dossier": dossier, "review": review, "bad_pmids": bad_pmids,
        "warnings": warnings, "settings": settings,
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def export_markdown(r: dict) -> str:
    s = r["settings"]
    parts = [
        "# Target Dossier",
        f"Run: {r['run_at']} | STRING cutoff: {s['score']} | KEGG library: {s['kegg_library']} "
        f"| Model: {s['model']}",
        f"Genes: {', '.join(r['genes'])}",
        f"Hub genes: {', '.join(r['hubs']) or 'none'}",
        r["dossier"] or "_No LLM summary was generated._",
    ]
    if r["bad_pmids"]:
        parts.append(f"**Unverified citations:** {', '.join(r['bad_pmids'])}")
    if r["review"]:
        parts += ["## Reviewer agent audit", r["review"]]
    if r["warnings"]:
        parts += ["## Run warnings", "\n".join(f"- {w}" for w in r["warnings"])]
    parts += ["## References", pipeline.format_references(r["evidence"])]
    return "\n\n".join(parts)


def network_figure(graph: nx.Graph, hubs: list):
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="white")
    pos = nx.spring_layout(graph, k=1.2 / max(len(graph), 1) ** 0.5, seed=42, weight="score")
    large = len(graph) > 40
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#B0BEC5",
                           width=[0.5 + 2 * d["score"] for _, _, d in graph.edges(data=True)])
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, edgecolors="#112233",
        node_color=[HUB_COLOR if n in hubs else OTHER_COLOR for n in graph],
        node_size=[(250 if large else 900) if n in hubs else (100 if large else 450) for n in graph])
    labels = {n: n for n in graph if not large or n in hubs}
    nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=8, font_weight="bold")
    ax.axis("off")
    return fig


def enrichment_figure(df, title: str):
    top = df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(top) + 1.2), facecolor="white")
    ax.barh([t[:45] for t in top["Term"]], -np.log10(top["Adjusted P-Value"].clip(lower=1e-300)),
            color=HUB_COLOR)
    ax.set_xlabel("-log10 adjusted p-value")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def show_results(r: dict) -> None:
    for warning in r["warnings"]:
        st.warning(warning)

    cols = st.columns(4)
    cols[0].metric("Genes analysed", len(r["genes"]))
    cols[1].metric("Interactions", r["graph"].number_of_edges())
    cols[2].metric("Hub genes", len(r["hubs"]))
    cols[3].metric("PubMed records", len(r["evidence"]))

    dossier_tab, network_tab, enrich_tab, method_tab = st.tabs(
        ["📋 Dossier", "📊 Network", "🧬 Enrichment", "⚖️ Methods and limits"])

    with dossier_tab:
        if r["bad_pmids"]:
            st.error("The draft cites PMIDs that were not in the evidence: " + ", ".join(r["bad_pmids"]))
        if r["dossier"]:
            st.markdown(r["dossier"])
            st.caption("LLM-generated. Check claims against the references before using them.")
        else:
            st.info("No LLM summary for this run.")
        if r["review"]:
            with st.expander("🔎 Reviewer agent audit", expanded=True):
                st.markdown(r["review"])
        st.markdown("### 📚 References")
        st.markdown(pipeline.format_references(r["evidence"]))
        st.download_button("⬇️ Download dossier (Markdown)", export_markdown(r),
                           "target_dossier.md", "text/markdown")

    with network_tab:
        left, right = st.columns([4, 5])
        with left:
            fig = network_figure(r["graph"], r["hubs"])
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Cyan: hub genes. Grey: other genes. Thicker edge: higher STRING score.")
        with right:
            st.dataframe(r["topology"], hide_index=True)
            st.caption("Hub thresholds (mean + 1 SD): " + ", ".join(
                f"{k} > {v}" for k, v in r["thresholds"].items()))
            st.download_button("⬇️ Centrality table (CSV)", r["topology"].to_csv(index=False),
                               "centrality.csv", "text/csv")

    with enrich_tab:
        for label, df in r["enrichment"].items():
            st.markdown(f"#### {label}")
            if df is None:
                st.error("This query failed. See the warnings above.")
            elif df.empty:
                st.info("No terms with adjusted p ≤ 0.05.")
            else:
                fig = enrichment_figure(df, f"Top {label} terms")
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(df, hide_index=True)
                st.download_button(f"⬇️ {label} (CSV)", df.to_csv(index=False),
                                   f"{label.replace(' ', '_').lower()}.csv", "text/csv")

    with method_tab:
        st.markdown(
            f"""
**Run:** {r['run_at']}

- **Network:** STRING functional associations, human, within the input genes only.
- **Hubs:** degree, betweenness and closeness, each compared with its mean + 1 SD. A heuristic.
- **Enrichment:** Enrichr, filtered at adjusted p ≤ 0.05, using Enrichr's default background.
- **Literature:** a few relevance-ranked PubMed records per gene. Not a systematic review.

**Limits:** centrality in a small hand-picked list reflects study bias (well-studied genes have more
known links). Enrichment of a list chosen for a disease will tend to rediscover that disease.
Nothing here establishes causality, druggability or safety. Experimental validation is required.
""")


def main() -> None:
    st.title("🧬 Multi-Agent Systems Biology Target Funnel")
    st.caption("STRING network → hub selection → Enrichr → PubMed → Writer and Reviewer agents")

    with st.sidebar:
        st.header("🔑 Configuration")
        groq_key = st.text_input("Groq API key", type="password",
                                 help="Falls back to the GROQ_API_KEY environment variable.")
        model = st.selectbox("Groq model", agents.MODELS)
        use_reviewer = st.checkbox("Run reviewer agent", value=True,
                                   help="A second LLM call that audits the draft.")
        st.markdown("[Get a Groq API key](https://console.groq.com/keys)")
        st.header("📊 Parameters")
        score = st.slider("STRING confidence cutoff", 150, 900, 400, step=50)
        kegg_library = st.selectbox("KEGG library", KEGG_LIBRARIES)
        lit_genes = st.slider("Hub genes to search in PubMed", 1, 8, 4)
        ncbi_key = st.text_input("NCBI API key (optional)", type="password")

    with st.form("inputs"):
        genes_text = st.text_area("Human gene symbols (one per line, or comma separated)",
                                  value=DEFAULT_GENES, height=200)
        submitted = st.form_submit_button("🚀 Run target prioritisation", type="primary")

    if submitted:
        st.session_state.pop("results", None)
        st.session_state["results"] = run_pipeline({
            "genes_text": genes_text, "score": score, "kegg_library": kegg_library,
            "lit_genes": lit_genes, "model": model, "use_reviewer": use_reviewer,
            # Keys are passed explicitly: writing to os.environ would share them between users.
            "groq_key": groq_key or os.getenv("GROQ_API_KEY", ""),
            "ncbi_key": ncbi_key or os.getenv("NCBI_API_KEY", ""),
        })

    # Rendering from session_state keeps results on screen after downloads and other reruns.
    if "results" in st.session_state:
        results = st.session_state["results"]
        safe = {**results, "settings": {k: v for k, v in results["settings"].items()
                                        if not k.endswith("_key")}}
        show_results(safe)


if __name__ == "__main__":
    main()
