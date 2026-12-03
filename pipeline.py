"""
Deterministic data pipeline: STRING -> hub selection -> Enrichr -> PubMed.

No Streamlit and no LLM code lives here, so every function can be unit tested offline.
Network functions raise PipelineError on failure. They never substitute placeholder data.
"""

import re
import time
import xml.etree.ElementTree as ET

import networkx as nx
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

STRING_BASE = "https://string-db.org/api/json"
ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

APP_ID = "multi_agent_bio_workflow"
HUMAN = 9606
MIN_GENES, MAX_GENES = 3, 200
METRICS = ["Degree Centrality", "Betweenness Centrality", "Closeness Centrality"]
ENRICH_COLUMNS = ["Term", "P-Value", "Adjusted P-Value", "Overlap Genes", "Hub Genes"]


class PipelineError(RuntimeError):
    """A pipeline step could not produce trustworthy output."""


def _session() -> requests.Session:
    # Every POST used here is a read-only query or a harmless list upload, so retrying is safe.
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET", "POST"])
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _request(method: str, url: str, service: str, **kwargs) -> requests.Response:
    try:
        with _session() as session:
            response = session.request(method, url, timeout=20, **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        # The exception text can contain the full URL, including an NCBI API key.
        status = getattr(exc.response, "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        raise PipelineError(f"{service} request failed ({detail}). Please retry.") from None


def _json(response: requests.Response, service: str):
    try:
        return response.json()
    except ValueError:
        raise PipelineError(f"{service} returned a response that is not valid JSON.") from None


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
def parse_gene_list(text: str) -> list:
    """Splits on whitespace, commas or semicolons; upper-cases and de-duplicates, keeping order."""
    tokens = (t.strip().upper() for t in re.split(r"[\s,;]+", text or ""))
    return list(dict.fromkeys(t for t in tokens if t))


def validate_genes(genes: list) -> None:
    if len(genes) < MIN_GENES:
        raise PipelineError(f"Please provide at least {MIN_GENES} distinct genes.")
    if len(genes) > MAX_GENES:
        raise PipelineError(f"Please provide at most {MAX_GENES} genes (got {len(genes)}).")
    bad = [g for g in genes if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,29}", g)]
    if bad:
        raise PipelineError(f"These do not look like gene symbols: {', '.join(bad[:5])}")


# ---------------------------------------------------------------------------
# Step 1: STRING identifier mapping and network
# ---------------------------------------------------------------------------
def map_identifiers(genes: list) -> tuple:
    """
    Resolves user input (including aliases such as PAI1) to STRING preferred symbols.
    Returns ({input: (preferred_symbol, string_id)}, [unmapped inputs]).
    """
    response = _request("POST", f"{STRING_BASE}/get_string_ids", "STRING", data={
        "identifiers": "\r".join(genes), "species": HUMAN,
        "echo_query": 1, "caller_identity": APP_ID,
    })
    rows = _json(response, "STRING")
    if not isinstance(rows, list):
        raise PipelineError("STRING identifier mapping returned an unexpected response.")

    mapping = {}
    for row in rows:
        query = str(row.get("queryItem", "")).upper()
        if query in genes and query not in mapping:  # first row is STRING's best match
            mapping[query] = (row["preferredName"].upper(), row["stringId"])
    return mapping, [g for g in genes if g not in mapping]


def fetch_interactions(string_ids: list, required_score: int) -> list:
    response = _request("POST", f"{STRING_BASE}/network", "STRING", data={
        "identifiers": "\r".join(string_ids), "species": HUMAN,
        "required_score": required_score, "add_nodes": 0, "caller_identity": APP_ID,
    })
    rows = _json(response, "STRING")
    if not isinstance(rows, list):
        raise PipelineError("STRING network query returned an unexpected response.")
    return rows


def build_graph(genes: list, interactions: list) -> nx.Graph:
    """Builds a graph restricted to the supplied genes; isolated genes are kept as nodes."""
    graph = nx.Graph()
    graph.add_nodes_from(genes)
    allowed = set(genes)
    for edge in interactions:
        a = str(edge.get("preferredName_A", "")).upper()
        b = str(edge.get("preferredName_B", "")).upper()
        if a != b and a in allowed and b in allowed:
            graph.add_edge(a, b, score=float(edge.get("score", 0)))
    return graph


def rank_hubs(graph: nx.Graph) -> pd.DataFrame:
    """
    Flags hub genes. A metric gives a gene one vote when the value exceeds that metric's
    mean + 1 SD within this network. Two of three votes makes a hub; if nobody reaches two,
    one vote is accepted and the relaxation is recorded. If nobody gets any vote, no hub is
    declared. This is a heuristic, not a significance test.
    """
    if graph.number_of_edges() == 0:
        raise PipelineError("No interactions at this confidence level, so hub genes cannot be "
                            "defined. Lower the STRING cutoff or add more genes.")

    nodes = list(graph.nodes())
    values = {
        "Degree Centrality": nx.degree_centrality(graph),
        "Betweenness Centrality": nx.betweenness_centrality(graph),
        "Closeness Centrality": nx.closeness_centrality(graph),
    }
    df = pd.DataFrame({"Gene": nodes, "Interactions": [graph.degree(n) for n in nodes]})
    for metric in METRICS:
        df[metric] = [values[metric][n] for n in nodes]

    thresholds = {m: df[m].mean() + df[m].std(ddof=0) for m in METRICS}
    # The small tolerance stops floating point noise from creating hubs among tied values.
    df["Hub Votes"] = sum((df[m] > thresholds[m] + 1e-9).astype(int) for m in METRICS)
    df["Composite Score"] = df[METRICS].mean(axis=1)

    required = 2 if (df["Hub Votes"] >= 2).any() else 1
    df["Hub"] = df["Hub Votes"] >= required

    df = df.sort_values(["Hub", "Composite Score", "Gene"], ascending=[False, False, True])
    df = df.reset_index(drop=True).round(4)
    df.attrs["thresholds"] = {m: round(float(t), 4) for m, t in thresholds.items()}
    df.attrs["votes_required"] = required
    return df


def run_network_step(genes: list, required_score: int) -> dict:
    validate_genes(genes)
    mapping, unmapped = map_identifiers(genes)
    symbols = list(dict.fromkeys(symbol for symbol, _ in mapping.values()))
    if len(symbols) < MIN_GENES:
        raise PipelineError(f"Only {len(symbols)} gene(s) were recognised by STRING.")
    string_ids = list(dict.fromkeys(string_id for _, string_id in mapping.values()))
    graph = build_graph(symbols, fetch_interactions(string_ids, required_score))
    return {
        "genes": symbols,
        "graph": graph,
        "topology": rank_hubs(graph),
        "unmapped": unmapped,
        "renamed": {query: s for query, (s, _) in mapping.items() if query != s},
    }


# ---------------------------------------------------------------------------
# Step 2: Enrichr over-representation analysis
# ---------------------------------------------------------------------------
def parse_enrichment_rows(rows: list, hubs: list, max_adj_p: float = 0.05) -> pd.DataFrame:
    """
    Keeps only terms that survive multiple-testing correction.
    Enrichr row layout: [rank, term, p, odds ratio, combined score, genes, adjusted p, ...]
    """
    hub_set = set(hubs)
    records = []
    for row in rows:
        if row[6] > max_adj_p:
            continue
        overlap = [g.upper() for g in row[5]]
        records.append({
            "Term": row[1], "P-Value": row[2], "Adjusted P-Value": row[6],
            "Overlap Genes": ", ".join(overlap),
            "Hub Genes": ", ".join(g for g in overlap if g in hub_set),
        })
    df = pd.DataFrame(records, columns=ENRICH_COLUMNS)
    return df.sort_values(["Adjusted P-Value", "P-Value"]).reset_index(drop=True)


def run_enrichment_step(genes: list, hubs: list, libraries: dict, max_adj_p: float = 0.05) -> dict:
    """libraries maps a display label to an Enrichr library name. Returns {label: DataFrame}."""
    response = _request("POST", f"{ENRICHR_BASE}/addList", "Enrichr", files={
        "list": (None, "\n".join(genes)), "description": (None, APP_ID),
    })
    list_id = _json(response, "Enrichr").get("userListId")
    if list_id is None:
        raise PipelineError("Enrichr did not return a list ID.")

    results = {}
    for label, library in libraries.items():
        response = _request("GET", f"{ENRICHR_BASE}/enrich", "Enrichr",
                            params={"userListId": list_id, "backgroundType": library})
        payload = _json(response, "Enrichr")
        if library not in payload:
            # A missing key is a failure, which is different from "no significant terms".
            raise PipelineError(f"Enrichr returned no result for library '{library}'.")
        results[label] = parse_enrichment_rows(payload[library], hubs, max_adj_p)
    return results


def build_gene_term_map(enrichment: dict) -> dict:
    """{hub gene: [(term, source label), ...]} ordered by adjusted p-value across libraries."""
    scored = {}
    for label, df in enrichment.items():
        for _, row in df.iterrows():
            for gene in filter(None, row["Hub Genes"].split(", ")):
                scored.setdefault(gene, []).append((row["Adjusted P-Value"], row["Term"], label))
    return {gene: [(term, label) for _, term, label in sorted(items)]
            for gene, items in scored.items()}


# ---------------------------------------------------------------------------
# Step 3: PubMed evidence
# ---------------------------------------------------------------------------
def term_to_query(term: str) -> str:
    """Turns an enrichment term into a PubMed phrase, e.g. 'HIF-1 signaling pathway' -> 'HIF-1'."""
    term = re.sub(r"\s+(signaling\s+)?pathway\b.*$", "", term, flags=re.IGNORECASE)
    term = re.sub(r"[^A-Za-z0-9 -]", " ", term)
    return " ".join(term.split())


def parse_pubmed_xml(xml_text: str) -> list:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        raise PipelineError("PubMed returned XML that could not be parsed.") from None

    def text_of(node) -> str:
        return " ".join("".join(node.itertext()).split()) if node is not None else ""

    papers = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID")
        if not pmid:
            continue
        date = article.find(".//JournalIssue/PubDate")
        year = ""
        if date is not None:
            year = date.findtext("Year") or (date.findtext("MedlineDate") or "")[:4]
        papers.append({
            "pmid": pmid,
            "title": text_of(article.find(".//ArticleTitle")) or "Untitled record",
            "journal": article.findtext(".//Journal/ISOAbbreviation") or "PubMed",
            "year": year or "n.d.",
            "abstract": " ".join(text_of(n) for n in article.findall(".//Abstract/AbstractText")),
        })
    return papers


def _pubmed_search(query: str, retmax: int, api_key: str) -> list:
    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax,
              "sort": "relevance", "tool": APP_ID}
    if api_key:
        params["api_key"] = api_key
    time.sleep(0.11 if api_key else 0.35)  # NCBI limits: about 10 req/s with a key, 3 without
    result = _json(_request("GET", f"{EUTILS_BASE}/esearch.fcgi", "PubMed", params=params),
                   "PubMed").get("esearchresult")
    if result is None or "idlist" not in result:
        raise PipelineError("PubMed search returned an unexpected response.")
    return result["idlist"]


def _pubmed_fetch(pmids: list, api_key: str) -> list:
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": APP_ID}
    if api_key:
        params["api_key"] = api_key
    time.sleep(0.11 if api_key else 0.35)
    return parse_pubmed_xml(_request("GET", f"{EUTILS_BASE}/efetch.fcgi", "PubMed",
                                     params=params).content)


def fetch_gene_evidence(gene: str, terms: list, max_terms: int = 2, per_query: int = 2,
                        api_key: str = "") -> list:
    """
    Finds papers that mention the gene AND an enriched term in the title or abstract.
    If there are none, a generic "therapeutic target" search is run and labelled as generic,
    so it is never presented as support for a specific pathway or disease.
    """
    evidence, seen = [], set()

    def collect(query: str, context: str, match: str) -> int:
        pmids = [p for p in _pubmed_search(query, per_query, api_key) if p not in seen]
        if not pmids:
            return 0
        papers = _pubmed_fetch(pmids, api_key)
        for paper in papers:
            seen.add(paper["pmid"])
            evidence.append({**paper, "gene": gene, "context": context, "match": match})
        return len(papers)

    found = 0
    for term, source in terms[:max_terms]:
        phrase = term_to_query(term)
        if phrase:
            found += collect(f'{gene}[Title/Abstract] AND "{phrase}"[Title/Abstract]',
                             f"{term} ({source})", "co-mention")
    if not found:
        collect(f'{gene}[Title/Abstract] AND "therapeutic target"[Title/Abstract]',
                "general therapeutic-target search", "generic")
    return evidence


def format_references(evidence: list) -> str:
    """Reference list built by code, so titles and links never pass through the LLM."""
    if not evidence:
        return "_No PubMed records were retrieved._"
    lines = []
    for gene in dict.fromkeys(e["gene"] for e in evidence):
        lines.append(f"\n**{gene}**\n")
        for e in (x for x in evidence if x["gene"] == gene):
            tag = e["context"] if e["match"] == "co-mention" else "generic search, not term-specific"
            lines.append(f"- [PMID:{e['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{e['pmid']}/) "
                         f"{e['title']} *{e['journal']}* ({e['year']}). Retrieved for: {tag}")
    return "\n".join(lines)
