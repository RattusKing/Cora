import pytest

from cora import db, pmc

# Synthetic corpus: 3 species x 2 abstracts. Long enough for canaries (>120 chars), some with hedges.
DOCS = [
    {
        "pmid": "1000001", "species": "naked_mole_rat", "pub_year": 2013,
        "title": "High-molecular-mass hyaluronan and cancer resistance in the naked mole-rat",
        "abstract": "Naked mole-rats (Heterocephalus glaber) show remarkable longevity relative to body size. We found that high-molecular-mass hyaluronan may contribute to their resistance to cancer, suggesting a possible role for the extracellular matrix in protection. Further work is needed to establish causation.",
    },
    {
        "pmid": "1000002", "species": "naked_mole_rat", "pub_year": 2017,
        "title": "Fructose-driven glycolysis supports anoxia resistance in the naked mole-rat",
        "abstract": "Hypoxia tolerance in the naked mole-rat is associated with altered fructose metabolism in the brain. These findings suggest that metabolic rewiring could underlie survival under low oxygen. The mechanism remains to be tested in other tissues.",
    },
    {
        "pmid": "2000001", "species": "ocean_quahog", "pub_year": 2011,
        "title": "Extreme longevity in Arctica islandica: oxidative stress resistance",
        "abstract": "Arctica islandica is among the longest-lived non-colonial animals known. Proteins from long-lived individuals appear to resist oxidative damage, and mitochondrial membranes show a low peroxidation index. These observations point to proteostasis as a candidate mechanism.",
    },
    {
        "pmid": "2000002", "species": "ocean_quahog", "pub_year": 2014,
        "title": "Sclerochronology and metabolic depression in Arctica islandica",
        "abstract": "Growth rings of Arctica islandica allow cross-dated chronologies spanning centuries. Metabolic depression during anoxia is possibly linked to extended lifespan in this bivalve. Sample sizes were small and further validation is required.",
    },
    {
        "pmid": "3000001", "species": "rockfish", "pub_year": 2021,
        "title": "Origins and evolution of extreme life span in Pacific Ocean rockfishes",
        "abstract": "Rockfishes of the genus Sebastes vary in maximum lifespan from about a decade to over two hundred years. Comparative analyses point to DNA repair pathways and immune gene copy number as candidates associated with extreme longevity. Depth and size also explain part of the variation.",
    },
    {
        "pmid": "3000002", "species": "rockfish", "pub_year": 2019,
        "title": "Otolith-based age validation in deep-dwelling Sebastes",
        "abstract": "Otolith-based ageing of Sebastes species confirms exceptional longevity in deep-dwelling taxa. Depth and body size explain a substantial share of lifespan variation among species. Bomb radiocarbon validation supports the age estimates for several taxa.",
    },
]


def seed_corpus(conn, topic_key="aging"):
    for d in DOCS:
        doc = {k: v for k, v in d.items() if k != "species"}
        doc["retrieved_at"] = "2026-09-08T00:00:00+00:00"
        db.upsert_doc(conn, doc, d["species"], topic_key=topic_key)
    conn.commit()


# Full text for two of the six papers, so tests can tell "this paper has no body" from
# "this quote is not in the paper". The methods text carries the kind of detail that only
# exists in a body: a sample size, a strain, a control.
SECTIONS = {
    "1000001": [
        ("introduction", "Introduction",
         "Cancer is rare in the naked mole-rat. Several mechanisms have been proposed."),
        ("methods", "Materials and methods",
         "Fibroblasts were isolated from 12 naked mole-rats (6 male, 6 female, aged 2-4 years) "
         "and from 12 age-matched mice. Cells were group housed (n = 5 per cage) and cultured "
         "at 32 degrees C. Hyaluronan was quantified by ELISA in triplicate."),
        ("results", "Results",
         "Hyaluronan concentration was 5-fold higher in naked mole-rat medium than in mouse "
         "medium (p = 0.003). No difference was seen in fibroblast doubling time."),
        ("discussion", "Discussion",
         "These data suggest that the extracellular matrix contributes to cancer resistance."),
    ],
    "2000001": [
        ("methods", "Methods",
         "Specimens of Arctica islandica were collected at 80 m depth off Iceland. Protein "
         "carbonyl content was measured in 8 individuals per age class."),
        ("results", "Results",
         "Protein carbonyl content did not differ between age classes in this sample."),
    ],
}


def seed_fulltext(conn, pmids=("1000001", "2000001"), licensed=("1000001",)):
    """Store bodies for some papers, and record the others as genuinely having none."""
    for d in DOCS:
        pmid = d["pmid"]
        if pmid in pmids:
            sections = [{"kind": k, "path": path, "text": text}
                        for k, path, text in SECTIONS[pmid]]
            pmc.store(conn, pmid, f"PMC{pmid}", {
                "sections": sections,
                "licence_href": "https://creativecommons.org/licenses/by/4.0/" if pmid in licensed else "",
                "licence_text": "" if pmid in licensed else "All rights reserved.",
                "open_licence": pmid in licensed,
            }, "ok")
        else:
            pmc.store(conn, pmid, "", {"sections": []}, "not_in_pmc")
    conn.commit()


@pytest.fixture
def conn_ft(conn):
    """A corpus where two papers have full text and four provably do not."""
    seed_fulltext(conn)
    return conn


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    seed_corpus(c)
    yield c
    c.close()


@pytest.fixture
def docs_map(conn):
    return {d["pmid"]: d for d in db.get_docs(conn)}


@pytest.fixture
def db_file(tmp_path):
    path = tmp_path / "cora.db"
    c = db.connect(path)
    seed_corpus(c)
    c.close()
    return path
