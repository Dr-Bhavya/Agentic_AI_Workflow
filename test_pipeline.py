"""Offline tests: no network access and no API keys needed. Run with: pytest -q"""

import networkx as nx
import pytest

import agents
import pipeline


class Fake:
    def __init__(self, payload=None, content=b""):
        self.payload, self.content = payload, content

    def json(self):
        return self.payload


XML = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
<ISOAbbreviation>J Test</ISOAbbreviation></Journal>
<ArticleTitle>Role of <i>EGFR</i> here.</ArticleTitle>
<Abstract><AbstractText>Part one.</AbstractText><AbstractText>Part two.</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def paper(pmid, gene="EGFR"):
    return {"pmid": pmid, "gene": gene, "title": "t", "journal": "j", "year": "2024",
            "abstract": "a", "context": "c", "match": "co-mention"}


def test_parse_gene_list():
    assert pipeline.parse_gene_list(" egfr, IL6;egfr\n\nakt1 ") == ["EGFR", "IL6", "AKT1"]


@pytest.mark.parametrize("genes", [["A1", "B2"], ["EGFR", "IL6", "<SCRIPT>"]])
def test_validate_rejects_bad_input(genes):
    with pytest.raises(pipeline.PipelineError):
        pipeline.validate_genes(genes)


def test_star_graph_has_one_hub():
    graph = nx.relabel_nodes(nx.star_graph(5), {0: "HUB", **{i: f"G{i}" for i in range(1, 6)}})
    df = pipeline.rank_hubs(graph)
    assert df.loc[df["Hub"], "Gene"].tolist() == ["HUB"]


def test_symmetric_graph_declares_no_hub():
    assert not pipeline.rank_hubs(nx.cycle_graph(6))["Hub"].any()


def test_no_edges_is_an_error_not_a_fake_hub():
    with pytest.raises(pipeline.PipelineError):
        pipeline.rank_hubs(pipeline.build_graph(["A", "B", "C"], []))


def test_aliases_are_resolved(monkeypatch):
    def fake(method, url, service, **kwargs):
        if url.endswith("get_string_ids"):
            return Fake([{"queryItem": q, "preferredName": p, "stringId": f"id_{p}"}
                         for q, p in [("PAI1", "SERPINE1"), ("IL6", "IL6"), ("EGFR", "EGFR")]])
        return Fake([{"preferredName_A": "SERPINE1", "preferredName_B": "IL6", "score": 0.9}])

    monkeypatch.setattr(pipeline, "_request", fake)
    result = pipeline.run_network_step(["PAI1", "IL6", "EGFR", "NOTAGENE"], 400)
    assert result["renamed"] == {"PAI1": "SERPINE1"}
    assert result["unmapped"] == ["NOTAGENE"]
    assert result["graph"].has_edge("SERPINE1", "IL6")


def test_enrichment_filters_on_adjusted_p():
    rows = [[1, "keep", 1e-5, 0, 0, ["EGFR", "IL6"], 0.001],
            [2, "drop", 0.01, 0, 0, ["IL6"], 0.20]]
    df = pipeline.parse_enrichment_rows(rows, ["EGFR"])
    assert df["Term"].tolist() == ["keep"] and df.loc[0, "Hub Genes"] == "EGFR"
    assert pipeline.build_gene_term_map({"KEGG": df}) == {"EGFR": [("keep", "KEGG")]}
    assert pipeline.parse_enrichment_rows([], ["EGFR"]).empty


def test_term_to_query():
    assert pipeline.term_to_query("HIF-1 signaling pathway") == "HIF-1"
    assert pipeline.term_to_query("Pathways in cancer") == "Pathways in cancer"


def test_parse_pubmed_xml():
    [record] = pipeline.parse_pubmed_xml(XML)
    assert record["title"] == "Role of EGFR here."
    assert record["abstract"] == "Part one. Part two." and record["year"] == "2024"


def test_fallback_search_is_labelled_generic(monkeypatch):
    monkeypatch.setattr(pipeline, "_pubmed_search",
                        lambda query, *a: ["111"] if "therapeutic target" in query else [])
    monkeypatch.setattr(pipeline, "_pubmed_fetch", lambda *a: pipeline.parse_pubmed_xml(XML))
    [record] = pipeline.fetch_gene_evidence("EGFR", [("Some pathway", "KEGG")])
    assert record["match"] == "generic"


def test_invented_citations_are_caught():
    text = "Supported [PMID:111]. Invented [PMID: 999, 888]."
    assert agents.unknown_citations(text, [paper("111")]) == ["888", "999"]


def test_prompt_cap_covers_every_gene():
    evidence = [paper(str(i), "A") for i in range(20)] + [paper("99", "B")]
    picked = agents.select_for_prompt(evidence)
    assert len(picked) == agents.MAX_PAPERS and {"A", "B"} == {p["gene"] for p in picked}


def test_clean_output_strips_reasoning_and_html():
    assert agents.clean_output("<think>x</think><div>ok</div>") == "ok"
