"""Configuration: species registry, paths, steering rules.

Species are queried by binomial (or genus) name only, with a common name added only where
it is unambiguous. Common names are otherwise deliberately avoided: "quahog" pulls
*Mercenaria mercenaria* (a different, short-lived clam), "killifish" pulls *Fundulus*, and
"rockfish" pulls Chesapeake striped bass.

Which species are in play is a property of the *topic*, not of this file - see
cora/topics.py. This module is the registry of species Cora knows how to query.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# The reasoning model used to draft cards. Only the *draft* comes from a model; the
# citation gate that decides what survives is mechanical (see cora/gate.py).
DEFAULT_MODEL = os.environ.get("CORA_MODEL", "claude-opus-5")

# The judge that checks the pattern line against the verified quotes (cora/verify.py).
# It must be a different model than the drafter so their blind spots are not shared.
JUDGE_MODEL = os.environ.get("CORA_JUDGE_MODEL", "claude-sonnet-5")
JUDGE_MODEL_EXPLICIT = "CORA_JUDGE_MODEL" in os.environ
# How many times the drafter may rewrite a pattern the judge called "stronger" (0 = never).
PATTERN_RETRIES = int(os.environ.get("CORA_PATTERN_RETRIES", "1"))

# Strong/causal words: flagged mechanically when they appear in a pattern but in none of
# its verified quotes. The judge decides; the flag is recorded and compared with its verdict.
STRONG_WORDS = [
    "causes", "cause", "caused", "causal", "causally",
    "drives", "drive", "driven",
    "proves", "prove", "proven", "proof",
    "demonstrates", "demonstrate", "demonstrated",
    "establishes", "establish", "established",
    "confirms", "confirm", "confirmed",
    "determines", "determine", "determined",
    "required for", "necessary for", "sufficient for", "responsible for",
    "leads to", "results in", "directly",
    "definitively", "conclusively", "unequivocally",
]


@dataclass(frozen=True)
class Species:
    key: str
    name: str  # display only - never used in a query
    binomial: str
    query: str  # PubMed query fragment - binomial / genus / unambiguous names only
    taxid: int | None = None
    class_: str = ""  # taxonomic class - the default lineage proxy
    phylum: str = ""  # taxonomic phylum - the coarse proxy for panels spanning phyla
    # A comparator, not a panel member: an animal WITHOUT the trait a topic is about.
    # Its papers are background for the enrichment test and are never evidence for a card,
    # never counted as a species supporting a mechanism, and never a lineage.
    control: bool = False
    control_reason: str = ""  # why this animal is a fair comparator - the reader judges it


TA = "[Title/Abstract]"


def _or(*names: str) -> str:
    """A Title/Abstract OR-group. Multi-word and hyphenated names become quoted phrases.

    Single bare words are risky: PubMed maps `bats` to BAT (brown adipose tissue) among
    other things, so groups of ambiguous common names are built from genera instead.
    """
    return "(" + " OR ".join(f'"{n}"{TA}' if (" " in n or "-" in n) else f"{n}{TA}" for n in names) + ")"


def _but_not(query: str, *names: str) -> str:
    """`query` without papers naming a look-alike.

    The common plurals comparators need also match other animals, several of which have the
    very trait being compared: `rats` finds mole-rats, `dogs` finds prairie dogs.
    """
    return f"({query} NOT {_or(*names)})"


_BAT_GENERA = ("Myotis", "Rhinolophus", "Pteropus", "Desmodus", "Eptesicus", "Nyctalus",
               "Miniopterus", "Carollia", "Artibeus", "Tadarida", "Hipposideros", "Rousettus")

SPECIES: dict[str, Species] = {
    # --- aging panel (the original, verified against real abstracts) ---------------
    "naked_mole_rat": Species(
        key="naked_mole_rat",
        name="naked mole-rat",
        binomial="Heterocephalus glaber",
        taxid=10181,
        query=_or("Heterocephalus glaber", "naked mole-rat", "naked mole rat", "naked mole-rats"),
        class_="Mammalia", phylum="Chordata",
    ),
    "ocean_quahog": Species(
        key="ocean_quahog",
        name="ocean quahog",
        binomial="Arctica islandica",
        query=_or("Arctica islandica"),
        class_="Bivalvia", phylum="Mollusca",
    ),
    "rockfish": Species(
        key="rockfish",
        name="rockfish (Sebastes)",
        binomial="Sebastes",
        query=_or("Sebastes"),
        class_="Actinopterygii", phylum="Chordata",
    ),
    "bowhead_whale": Species(
        key="bowhead_whale",
        name="bowhead whale",
        binomial="Balaena mysticetus",
        query=_or("Balaena mysticetus", "bowhead whale"),
        class_="Mammalia", phylum="Chordata",
    ),
    "greenland_shark": Species(
        key="greenland_shark",
        name="Greenland shark",
        binomial="Somniosus microcephalus",
        query=_or("Somniosus microcephalus", "Greenland shark"),
        class_="Chondrichthyes", phylum="Chordata",
    ),
    "hydra": Species(
        key="hydra",
        name="hydra",
        binomial="Hydra",
        query=_or("Hydra vulgaris", "Hydra oligactis", "Hydra magnipapillata"),
        class_="Hydrozoa", phylum="Cnidaria",
    ),
    "turritopsis": Species(
        key="turritopsis",
        name="immortal jellyfish",
        binomial="Turritopsis dohrnii",
        query=_or("Turritopsis dohrnii", "Turritopsis nutricula"),
        class_="Hydrozoa", phylum="Cnidaria",
    ),
    "killifish": Species(
        key="killifish",
        name="African turquoise killifish",
        binomial="Nothobranchius furzeri",
        query=_or("Nothobranchius furzeri"),
        class_="Actinopterygii", phylum="Chordata",
    ),
    # --- regeneration panel -------------------------------------------------------
    "axolotl": Species(
        key="axolotl",
        name="axolotl",
        binomial="Ambystoma mexicanum",
        query=_or("Ambystoma mexicanum", "axolotl", "axolotls"),
        class_="Amphibia", phylum="Chordata",
    ),
    "newt": Species(
        key="newt",
        name="newt (Notophthalmus / Pleurodeles / Cynops)",
        binomial="Notophthalmus viridescens",
        query=_or("Notophthalmus viridescens", "Pleurodeles waltl", "Cynops pyrrhogaster"),
        class_="Amphibia", phylum="Chordata",
    ),
    "zebrafish": Species(
        key="zebrafish",
        name="zebrafish",
        binomial="Danio rerio",
        query=_or("Danio rerio", "zebrafish"),
        class_="Actinopterygii", phylum="Chordata",
    ),
    "planarian": Species(
        key="planarian",
        name="planarian flatworm",
        binomial="Schmidtea mediterranea",
        query=_or("Schmidtea mediterranea", "Dugesia japonica"),
        class_="Rhabditophora", phylum="Platyhelminthes",
    ),
    "spiny_mouse": Species(
        key="spiny_mouse",
        name="African spiny mouse",
        binomial="Acomys cahirinus",
        query=_or("Acomys", "spiny mouse", "spiny mice"),
        class_="Mammalia", phylum="Chordata",
    ),
    "acoel": Species(
        key="acoel",
        name="three-banded panther worm",
        binomial="Hofstenia miamia",
        query=_or("Hofstenia miamia"),
        class_="Acoela", phylum="Xenacoelomorpha",
    ),
    "deer": Species(
        key="deer",
        name="deer (antler regeneration)",
        binomial="Cervus elaphus",
        query=f"{_or('Cervus elaphus', 'Cervus nippon')} AND antler*{TA}",
        class_="Mammalia", phylum="Chordata",
    ),
    # --- cancer-resistance panel --------------------------------------------------
    "blind_mole_rat": Species(
        key="blind_mole_rat",
        name="blind mole-rat (Spalax)",
        binomial="Nannospalax galili",
        query=_or("Spalax", "Nannospalax", "blind mole rat", "blind mole-rat", "blind mole rats", "blind mole-rats"),
        class_="Mammalia", phylum="Chordata",
    ),
    "elephant": Species(
        key="elephant",
        name="elephant",
        binomial="Loxodonta africana",
        query=_or("Loxodonta africana", "Elephas maximus", "Loxodonta", "African elephant", "Asian elephant", "elephants"),
        class_="Mammalia", phylum="Chordata",
    ),
    "bats": Species(
        key="bats",
        name="bats (Chiroptera)",
        binomial="Myotis lucifugus",
        # MeSH plus genera: a bare "bats" maps to BAT (brown adipose tissue) and pulls noise.
        query="(Chiroptera[MeSH Terms] OR Chiroptera" + TA + " OR " + " OR ".join(g + TA for g in _BAT_GENERA) + ")",
        class_="Mammalia", phylum="Chordata",
    ),
    # --- low-oxygen panel ---------------------------------------------------------
    "painted_turtle": Species(
        key="painted_turtle",
        name="painted turtle",
        binomial="Chrysemys picta",
        query=_or("Chrysemys picta", "painted turtle", "painted turtles"),
        class_="Reptilia", phylum="Chordata",
    ),
    "red_eared_slider": Species(
        key="red_eared_slider",
        name="red-eared slider",
        binomial="Trachemys scripta",
        query=_or("Trachemys scripta", "red-eared slider", "red-eared sliders"),
        class_="Reptilia", phylum="Chordata",
    ),
    "crucian_carp": Species(
        key="crucian_carp",
        name="crucian carp",
        binomial="Carassius carassius",
        query=_or("Carassius carassius"),
        class_="Actinopterygii", phylum="Chordata",
    ),
    "weddell_seal": Species(
        key="weddell_seal",
        name="Weddell seal",
        binomial="Leptonychotes weddellii",
        query=_or("Leptonychotes weddellii", "Weddell seal", "Weddell seals"),
        class_="Mammalia", phylum="Chordata",
    ),
    "bar_headed_goose": Species(
        key="bar_headed_goose",
        name="bar-headed goose",
        binomial="Anser indicus",
        query=_or("Anser indicus", "bar-headed goose", "bar-headed geese"),
        class_="Aves", phylum="Chordata",
    ),
    "epaulette_shark": Species(
        key="epaulette_shark",
        name="epaulette shark",
        binomial="Hemiscyllium ocellatum",
        query=_or("Hemiscyllium ocellatum", "epaulette shark"),
        class_="Chondrichthyes", phylum="Chordata",
    ),
    # --- hibernation panel --------------------------------------------------------
    "ground_squirrel": Species(
        key="ground_squirrel",
        name="thirteen-lined ground squirrel",
        binomial="Ictidomys tridecemlineatus",
        query=_or("Ictidomys tridecemlineatus", "Spermophilus tridecemlineatus",
                  "thirteen-lined ground squirrel", "thirteen-lined ground squirrels",
                  "13-lined ground squirrel", "13-lined ground squirrels"),
        class_="Mammalia", phylum="Chordata",
    ),
    "arctic_ground_squirrel": Species(
        key="arctic_ground_squirrel",
        name="arctic ground squirrel",
        binomial="Urocitellus parryii",
        query=_or("Urocitellus parryii", "Spermophilus parryii", "arctic ground squirrel", "arctic ground squirrels"),
        class_="Mammalia", phylum="Chordata",
    ),
    "bear": Species(
        key="bear",
        name="bear (brown / American black)",
        binomial="Ursus arctos",
        query=_or("Ursus arctos", "Ursus americanus", "brown bear", "brown bears", "black bear", "black bears"),
        class_="Mammalia", phylum="Chordata",
    ),
    "dwarf_lemur": Species(
        key="dwarf_lemur",
        name="fat-tailed dwarf lemur",
        binomial="Cheirogaleus medius",
        query=_or("Cheirogaleus medius", "Cheirogaleus", "dwarf lemur", "dwarf lemurs"),
        class_="Mammalia", phylum="Chordata",
    ),
    "wood_frog": Species(
        key="wood_frog",
        name="wood frog",
        binomial="Lithobates sylvaticus",
        query=_or("Lithobates sylvaticus", "Rana sylvatica", "wood frog", "wood frogs"),
        class_="Amphibia", phylum="Chordata",
    ),
}

# --- control species: comparators without the trait ----------------------------------
#
# Cora's claim is that a mechanism recurs across unrelated animals that HAVE some trait.
# That is only informative next to animals that do not. Measured on the aging corpus,
# fourteen of eighteen mechanisms turn up in every ordinary-lifespan species too, so
# breadth alone says more about what biologists study than about what makes an animal
# unusual - which is why the lineage permutation test returns p around 0.5 for everything.
#
# A control species is never a panel species in any topic (a test enforces this), so the
# two sets cannot be confused. Each carries the reason it is a fair comparator, because
# the honesty of an enrichment number rests entirely on that choice and the reader has to
# be able to disagree with it.
CONTROLS: dict[str, Species] = {
    "mouse": Species(
        key="mouse", name="house mouse", binomial="Mus musculus", taxid=10090,
        query=_but_not(_or("Mus musculus", "house mouse", "mice", "murine"),
                       "spiny mouse", "spiny mice"),
        class_="Mammalia", phylum="Chordata", control=True,
        control_reason="The default mammalian model: ~3-year lifespan, cancer-prone, scars "
                       "rather than regenerating. The animal most aging claims are measured against.",
    ),
    "rat": Species(
        key="rat", name="brown rat", binomial="Rattus norvegicus", taxid=10116,
        query=_but_not(_or("Rattus norvegicus", "brown rat", "rats", "Wistar", "Sprague-Dawley"),
                       "mole rat", "mole rats", "kangaroo rat", "kangaroo rats"),
        class_="Mammalia", phylum="Chordata", control=True,
        control_reason="~3-year lifespan, cancer-prone, no torpor, and the standard model for "
                       "disuse muscle and bone loss - the contrast hibernators are interesting against.",
    ),
    "fruit_fly": Species(
        key="fruit_fly", name="fruit fly", binomial="Drosophila melanogaster", taxid=7227,
        query=_or("Drosophila melanogaster", "fruit fly", "Drosophila"),
        class_="Insecta", phylum="Arthropoda", control=True,
        control_reason="Weeks-long lifespan, and an invertebrate - so the aging comparison is "
                       "not made only against mammals.",
    ),
    "chicken": Species(
        key="chicken", name="chicken", binomial="Gallus gallus", taxid=9031,
        query=_or("Gallus gallus", "chicken", "chickens", "chick embryo"),
        class_="Aves", phylum="Chordata", control=True,
        control_reason="A classic developmental model whose limbs do NOT regenerate after the "
                       "embryonic stage - the contrast an axolotl limb is interesting against.",
    ),
    "dog": Species(
        key="dog", name="domestic dog", binomial="Canis lupus familiaris", taxid=9615,
        query=_but_not(_or("Canis familiaris", "Canis lupus familiaris", "domestic dog", "dogs", "canine"),
                       "prairie dog", "prairie dogs", "raccoon dog", "raccoon dogs"),
        class_="Mammalia", phylum="Chordata", control=True,
        control_reason="Among the highest cancer incidence of any mammal (roughly a quarter of "
                       "deaths), and does not hibernate.",
    ),
    "rainbow_trout": Species(
        key="rainbow_trout", name="rainbow trout", binomial="Oncorhynchus mykiss", taxid=8022,
        query=_or("Oncorhynchus mykiss", "rainbow trout"),
        class_="Actinopteri", phylum="Chordata", control=True,
        control_reason="A cold-water fish intolerant of low oxygen - the contrast a crucian carp "
                       "surviving months of anoxia is interesting against.",
    ),
    "pig": Species(
        key="pig", name="domestic pig", binomial="Sus scrofa", taxid=9823,
        query=_but_not(_or("Sus scrofa", "domestic pig", "pigs", "porcine", "swine"),
                       "guinea pig", "guinea pigs"),
        class_="Mammalia", phylum="Chordata", control=True,
        control_reason="A large non-hibernating mammal, and the usual large-animal model for "
                       "organ preservation - the application hibernation claims are aimed at.",
    ),
}
SPECIES.update(CONTROLS)

# The aging panel, kept as a named list: it is the corpus every published Cora number so
# far was measured on. Which species are actually in play comes from the enabled topics
# (cora/topics.py), not from this file.
AGING_SPECIES: list[str] = [
    "naked_mole_rat", "ocean_quahog", "rockfish", "bowhead_whale",
    "greenland_shark", "hydra", "turritopsis", "killifish",
]
DEFAULT_SPECIES: list[str] = AGING_SPECIES  # back-compat alias for callers without a topic
P05_SPECIES: list[str] = ["naked_mole_rat", "ocean_quahog", "rockfish"]

# AnAge (HAGR), CC BY 3.0.
ANAGE_URL = "https://genomics.senescence.info/species/dataset.zip"

# Coarse lineage proxy for convergence until a species tree is loaded: a taxonomic rank.
# Two mammals are ONE lineage at class rank; that is the point. A topic picks its rank
# (cora/topics.py); these maps are the lookup.
CONTROL_SPECIES: frozenset[str] = frozenset(k for k, sp in SPECIES.items() if sp.control)
PANEL_SPECIES: frozenset[str] = frozenset(k for k, sp in SPECIES.items() if not sp.control)

SPECIES_CLASS: dict[str, str] = {k: sp.class_ for k, sp in SPECIES.items()}
SPECIES_PHYLUM: dict[str, str] = {k: sp.phylum for k, sp in SPECIES.items()}
GRAPH_PERMUTATIONS = int(os.environ.get("CORA_GRAPH_PERMUTATIONS", "200"))

# How many papers to store per comparator species. Mouse crossed with the aging terms is
# tens of thousands against a panel of a few hundred, so comparators are sampled rather
# than fetched whole.
#
# What 400 per species buys, stated honestly: at a 1% rate the binomial standard error on
# that rate is about 0.5 PERCENTAGE POINTS, not the "few hundredths of a percent" an
# earlier version of this comment claimed. That is the same size as the comparator rates
# the enrichment table reports (0.1% to 0.5%, i.e. one to six papers out of ~1,200), so
# the Fisher test still controls whether a difference is real, but the point estimates for
# the rarest mechanisms are coarse. `enrichment` therefore marks any ratio resting on
# fewer than five comparator papers as imprecise rather than printing it bare. Raise this
# with CORA_CONTROL_SAMPLE to tighten them; the fetch time scales with it.
CONTROL_SAMPLE = int(os.environ.get("CORA_CONTROL_SAMPLE", "400"))

# --- paths ---------------------------------------------------------------
def default_data_dir(package_dir: Path | None = None) -> Path:
    """Where Cora keeps its data when CORA_DATA_DIR is not set. Always absolute.

    Never the working directory. `cora connect` is started by another program (Claude
    Desktop, Claude Code, a scheduler) from a directory of that program's choosing; when
    this was the relative path "data", a connector started that way opened a new, empty
    database beside the app instead of the one `cora setup` had filled. It connected,
    answered, and reported no papers.

    From a source checkout (`pip install -e`, the documented install) it is the checkout's
    own `data/`, which is where a `cora setup` run in that folder has always put it, so no
    existing install moves. A copy installed into site-packages has no folder of its own to
    sit beside, so it gets one per user.
    """
    package_dir = package_dir or Path(__file__).resolve().parent
    root = package_dir.parent
    if (root / "pyproject.toml").is_file():
        return root / "data"
    try:
        return Path.home() / ".cora"
    except RuntimeError:  # no home directory at all (a bare container): as it was before
        return Path.cwd() / "data"


def _data_dir() -> Path:
    given = os.environ.get("CORA_DATA_DIR")
    if not given:
        return default_data_dir()
    # `~` is expanded here because an app's config file has no shell to do it, and the
    # path is made absolute so that every message printing it says where the data really is.
    return Path(os.path.abspath(os.path.expanduser(given)))


DATA_DIR = _data_dir()
DB_PATH = DATA_DIR / "cora.db"
SNAPSHOT_DIR = DATA_DIR / "snapshots"  # raw PubMed XML, never re-fetched for an eval
MANIFEST_PATH = DATA_DIR / "manifest.json"  # PMID list + download date (committed)
ANAGE_PATH = DATA_DIR / "anage" / "anage_data.txt"  # raw AnAge table (local; CC BY 3.0)

# --- NCBI E-utilities ------------------------------------------------------
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_API_KEY = os.environ.get("NCBI_API_KEY")
NCBI_TOOL = "cora"
NCBI_EMAIL = os.environ.get("NCBI_EMAIL")  # optional; never defaulted to a real address
# 3 requests/s without a key, 10/s with one.
EUTILS_SLEEP = 0.11 if NCBI_API_KEY else 0.34

# --- citation gate ----------------------------------------------------------
MIN_QUOTE_CHARS = 25  # shorter "quotes" match trivially and prove nothing

# --- steering rules (explicit, editable; they order and annotate, never verify) ---
STEERING_RULES: list[dict] = [
    {"id": "min_verified_quotes", "min": 2, "text": "has at least 2 gate-verified quotes"},
    {"id": "min_species", "min": 1, "text": "has verified support in at least 1 panel species"},
    {"id": "sparse_species_flag", "min_docs": 10, "text": "flags species with fewer than 10 abstracts (does not hide them)"},
]

# Retrieval
RETRIEVE_K = 8
