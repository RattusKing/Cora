"""Full text from PubMed Central: fetch, parse into sections, store locally.

An abstract states a conclusion. The methods and results are where you find out whether to
believe it - the sample size, the controls, the effect in the group that was not reported in
the summary. Cora's cards have always had to say "abstract-only" and push that check onto
the reader. This module closes that gap for the papers PMC serves.

Three things it is careful about.

**Licence.** PMC serves two kinds of article. Some carry an explicit open licence
(`permissions/license` with a Creative Commons href); most do not - they are deposited
under publisher or funder agreements, readable but all-rights-reserved. Cora records which
it is per paper, stores the text only on your machine (`data/` is not committed), and
quotes short verified passages with their citation. It never redistributes an article.

**What counts as prose.** `itertext()` over a JATS body jams section titles into the
following sentence and pulls whole tables in as a wall of digits - text no one wrote and
no one would quote. The parser walks block by block: paragraph text, figure and table
*captions*, and nothing else. Tables, formulas, reference lists and supplementary blocks
are dropped.

**Where a sentence came from.** Each section is stored separately with its heading path and
a canonical kind (introduction / methods / results / discussion), so a quote can be shown as
coming from the Methods rather than floating free. "n = 6" in a methods section means
something; the same words in a discussion of someone else's work do not.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from . import config, db

IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

# Batch sizes. The id converter takes up to 200 ids; efetch on `pmc` returns whole articles,
# so a smaller batch keeps each response to a few megabytes.
IDCONV_BATCH = 200
FETCH_BATCH = 12

# Blocks that are not prose. Their text is either not a sentence (a table body, a formula)
# or not this paper's words (a reference list).
DROP = {
    "table", "table-wrap-foot", "ref-list", "ref", "disp-formula", "inline-formula",
    "supplementary-material", "fn-group", "author-notes", "funding-group", "graphic",
    "media", "object-id", "label", "array", "alternatives", "tex-math", "mml:math",
}
# Blocks whose text is a sentence worth keeping, but which are not <p>.
CAPTION_OF = {"fig", "table-wrap", "boxed-text", "supplementary-material"}

# Children that are their own paragraph or heading, not words inside a sentence.
BLOCK = {"p", "title", "sec", "list", "list-item", "disp-quote", "statement", "def-list",
         "def-item", "term", "def", "caption", "abstract"}

# Prose that is not a <p>: numbered protocol steps, block quotations, definition lists.
# Dropping these loses real sentences a card may legitimately quote.
PROSE = {"p", "list", "disp-quote", "statement", "def-list", "verse-group", "speech"}

_WS = re.compile(r"[ \t\r\f\v]+")

# Canonical section kinds. JATS `sec-type` is free text in practice ("materials|methods",
# "methods", "MM", missing entirely), so the title is checked too.
_KIND_PATTERNS = (
    # Checked first: "supplementary-material" and "materials availability" both contain
    # "material" and are not the methods.
    ("other", r"supplement|availability|acknowledg|abbreviat|competing|author contribution|"
              r"ethics|consent|funding|conflict"),
    ("methods", r"method|material|procedure|experimental|protocol|statistical analys"),
    # "2 Results", "3. Results", "IV. Results" are ordinary in publisher deposits that
    # carry no sec-type. Still anchored, so "interpretation of results" stays discussion.
    ("results", r"^[\s\d.)ivxlcm]*results?\b|^finding"),
    ("discussion", r"discussion|conclusion|interpretation|perspective|future direction"),
    ("introduction", r"introduction|background"),
)
KINDS = ("introduction", "methods", "results", "discussion", "other")
_NOT_INHERITED = re.compile(_KIND_PATTERNS[0][1])


def _pmcid(raw: str) -> str:
    """Canonical `PMC1234567`. The id converter prefixes it, article-id does not, and
    `"PMC" + s.lstrip("PMC")` mangles any id whose digits start with one of those letters."""
    digits = re.sub(r"^PMC", "", (raw or "").strip(), flags=re.I)
    return f"PMC{digits}" if digits else ""


class PMCError(RuntimeError):
    """A PMC request failed in a way worth reporting rather than retrying."""


def _get(url: str, retries: int = 4, timeout: int = 120) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - fixed NCBI host
                return r.read()
        except Exception as e:  # network hiccups, 429s, 5xx
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise PMCError(f"PMC request failed after {retries} attempts: {last}")


def _params(extra: dict) -> str:
    p = {"tool": config.NCBI_TOOL}
    if config.NCBI_API_KEY:
        p["api_key"] = config.NCBI_API_KEY
    if config.NCBI_EMAIL:
        p["email"] = config.NCBI_EMAIL
    p.update(extra)
    return urllib.parse.urlencode(p)


# --- PMID -> PMCID ------------------------------------------------------------------

def pmcids_for(pmids: list[str]) -> dict[str, str]:
    """Map PMIDs to PMCIDs. A PMID missing from the result is simply not in PMC."""
    out: dict[str, str] = {}
    for i in range(0, len(pmids), IDCONV_BATCH):
        chunk = [str(p) for p in pmids[i : i + IDCONV_BATCH]]
        raw = _get(IDCONV + "?" + _params({"ids": ",".join(chunk), "format": "json"}))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise PMCError(f"id converter returned non-JSON: {e}") from None
        for rec in data.get("records", []):
            pmcid = rec.get("pmcid")
            if pmcid and not rec.get("errmsg"):
                out[str(rec.get("pmid"))] = pmcid
        time.sleep(config.EUTILS_SLEEP)
    return out


# --- fetching and parsing -----------------------------------------------------------

def efetch_pmc(pmcids: list[str]) -> str:
    url = f"{config.EUTILS_BASE}/efetch.fcgi?" + _params(
        {"db": "pmc", "id": ",".join(pmcids), "retmode": "xml"}
    )
    raw = _get(url)
    time.sleep(config.EUTILS_SLEEP)
    return raw.decode("utf-8", errors="replace")


def _clean(text: str) -> str:
    """One block's text as a single paragraph.

    Every whitespace run collapses to one space, newlines included: a line break inside a
    paragraph is how the XML was typed, not something the author meant. Paragraph
    structure comes from joining blocks with a blank line, not from whitespace found
    inside one - which keeps a sentence on one line for a reader, and keeps the stored
    text predictable for the window the review page cuts around a quote.
    """
    out = _WS.sub(" ", (text or "").replace("\n", " ").replace("\r", " "))
    # Dropping citation markers leaves the brackets that held them: "Migrate v. 3.5.1 []"
    # and, where five references were cited at once, "(; ; ; ; )". A bracket pair holding
    # nothing but separators held only markers, so it goes with them. One holding words or
    # digits - "(Table 2)", "(see Methods)" - is untouched.
    # Repeat until stable: references are sometimes bracketed twice, "([48, 59-61])", and
    # one pass removes the inner pair and leaves the outer one adjacent but unexamined.
    for _ in range(4):
        stripped = _SPACE_BEFORE_PUNCT.sub("", _STRANDED.sub("", _EMPTY_BRACKETS.sub("", out)))
        if stripped == out:
            break
        out = stripped
    return _WS.sub(" ", out).strip()


# Square brackets held numbered references, so a leftover range dash belongs to them:
# "[1-5]" becomes "[-]". Round brackets must NOT allow a dash - "(-)-epigallocatechin
# gallate" is an enantiomer prefix, and eating it leaves "-epigallocatechin gallate",
# text no one wrote, in a literature where that compound is everywhere.
# A removed marker can leave its own separators: "refs <xref/>, <xref/>." became
# "refs , .". Only commas and semicolons stranded before closing punctuation go.
_STRANDED = re.compile(r"\s+[,;](?=\s*[,;.)\]])")
# ... and the space it stood in: "refs <xref/>." left "refs .".
_SPACE_BEFORE_PUNCT = re.compile(r"[^\S\n]+(?=[.,;:)\]])")
_EMPTY_BRACKETS = re.compile(r"\s*\[\s*[-,;:\u2012-\u2015\s]*\]|\s*\(\s*[,;:\s]*\)")


def _is_ref_marker(el: ET.Element, tag: str, context: str = "") -> bool:
    """A citation marker rather than words: `<xref ref-type="bibr">58</xref>`.

    Rendered, these are superscripts a reader's eye skips. Inlined into the text they weld
    onto the preceding word - "The Petersen method ... was used58." - which is verbatim and
    still looks like a typo to anyone reading the quote. Only numeric markers are dropped:
    an xref whose text is words ("see previously reported values") is part of the sentence.
    """
    inner = "".join(el.itertext()).strip()
    numeric = bool(inner) and re.fullmatch(r"[\d\s,;\u2012-\u2015\[\]()-]+", inner) is not None
    if tag == "xref":
        # Only a bibliographic marker is noise. "Table 2" and "Fig. 3" are cross-references
        # whose number is the content: dropping it leaves "(Table )". And in an
        # author-year journal the marker's own text is the citation - dropping
        # "Austad (2010)" from "As Austad (2010) noted" leaves "As noted".
        # A footnote marker is noise in the same way, and arrives as
        # <xref ref-type="fn"><sup>2</sup></xref> - the superscript's own parent, so the
        # superscript rule below cannot see it.
        return el.get("ref-type") in ("bibr", "fn") and numeric
    if tag != "sup":
        return False
    # A superscript is a citation marker when it WRAPS one. A bare numeric superscript
    # is an exponent, a unit power or an isotope - and deleting those rewrites the
    # measurements this whole feature exists to surface: "2 x 10^6 cells per ml in 25
    # cm^2 flasks" became "2 x 10 cells per ml in 25 cm flasks", stored as verbatim and
    # then gate-verified as a quotable methods sentence.
    if any(child.tag.split("}")[-1] == "xref" for child in el):
        return True
    if not numeric:
        return False
    # A run of references ("12,13", "12-15"); an exponent is one number, and the leading
    # minus of "10^-6" is part of it.
    if re.search(r"\d\s*[-,;\u2012-\u2015]\s*\d", inner):
        return True
    # A single number after an ordinary word is a reference too. After a digit or a unit
    # it is an exponent, and before a letter it is an isotope - both of which stay.
    return not (el.tail or "")[:1].isalpha() and _preceding_token(context)[1] == "word"


# Units that legitimately take a power: "25 cm^2", "10 um^3". Anything else alphabetic
# before a superscript is an ordinary word, and a superscript after a word is a reference.
_UNITS = {"m", "cm", "mm", "nm", "um", "\u00b5m", "km", "s", "ms", "h", "min", "g", "kg",
          "mg", "ug", "ng", "l", "ml", "ul", "dl", "mol", "mmol", "umol", "in", "ft",
          "hz", "khz", "v", "mv", "a", "ma", "w", "j", "n", "pa", "k", "bp", "kb", "mb",
          "gy", "bq", "ci", "cfu", "pfu", "rpm", "e", "x", "pixel", "px"}


def _preceding_token(text: str) -> tuple[str, str]:
    """The token a superscript attaches to, and what kind it is.

    "digit" (10^6), "unit" (cm^2), "word" (a reference marker) or "none".
    """
    if not text or text[-1].isspace():
        return "", "none"
    token = re.split(r"[\s(\[{/,;:]", text)[-1]
    if not token:
        return "", "none"
    if token[-1].isdigit():
        return token, "digit"
    if not token[-1].isalpha():
        return token, "none"
    tail = re.search(r"[A-Za-z\u00b5]+$", token)
    word = tail.group(0) if tail else token
    return word, ("unit" if word.lower() in _UNITS else "word")


def _is_exponent(el: ET.Element, tag: str, context: str) -> bool:
    """A kept numeric superscript that raises the thing before it to a power.

    Flattened into running text, "10<sup>6</sup>" reads as "106" - a number a thousand
    times too small, in exactly the methods sentences a person is being asked to judge.
    A caret says what the markup said. An isotope prefix is the other way round
    (`<sup>14</sup>C`), and takes no caret.
    """
    if tag != "sup" or (el.tail or "")[:1].isalpha():
        return False
    if not re.fullmatch(r"[-\u2012-\u2015+]?\d+", "".join(el.itertext()).strip()):
        return False
    return _preceding_token(context)[1] != "word"


def _needs_gap(parts: list[str]) -> bool:
    """True when the text so far does not already end in whitespace."""
    for chunk in reversed(parts):
        if chunk:
            return not chunk[-1].isspace()
    return False


def _block_text(el: ET.Element, drop_panel_labels: bool = False, prefix: str = "") -> str:
    """The prose of one block, with dropped children left out entirely.

    `"".join(el.itertext())` would include every table cell and formula under this element.
    This walks instead, so what comes back is what a person would read aloud.

    `drop_panel_labels` additionally removes a caption's panel markers. It is a flag
    rather than a second walker because a second walker is how caption text came to miss
    the exponent and citation-marker rules entirely.

    `prefix` is the text already emitted by the enclosing block. A nested call would
    otherwise start blind, and a superscript that opens an <italic> or <bold> could not
    see the word before it: "natural selection<bold><sup>2</sup></bold>" read the empty
    context as "no word here" and marked the reference as an exponent.
    """
    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    for child in el:
        tag = child.tag.split("}")[-1]
        context = prefix + "".join(parts)
        if _is_ref_marker(child, tag, context):
            if child.tail:
                parts.append(child.tail)   # the sentence continues; only the marker goes
            continue
        if drop_panel_labels and _is_panel_label(child, tag):
            if child.tail:
                parts.append(child.tail)
            continue
        if tag in DROP or tag in CAPTION_OF:
            # Dropped, but it still SEPARATED the prose around it. Without a gap,
            # "given by<disp-formula/>where k is" stores as "given bywhere k is" - text
            # nobody wrote, which the gate then verifies as a verbatim sentence.
            if _needs_gap(parts):
                parts.append(" ")
        else:
            # Inline children (italic, bold, sup) must join with nothing, or words break
            # apart. Block children must not: a caption's <title> run straight onto its
            # <p> reads as "...MHC-I gene families.Schematic diagram of..." - one sentence
            # in the stored text, two in the paper.
            if tag in BLOCK and _needs_gap(parts):
                parts.append(" ")
            if _is_exponent(child, tag, context):
                parts.append("^")
            parts.append(_block_text(child, drop_panel_labels, context))
            if tag in BLOCK:
                parts.append(" ")    # and after it, for the text that follows the block
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _caption(el: ET.Element) -> str:
    """A figure's or table's caption - a real sentence about the data, unlike the table."""
    cap = el.find("caption")
    if cap is None:
        return ""
    return _clean(_block_text(cap, drop_panel_labels=True))


def _is_panel_label(el: ET.Element, tag: str) -> bool:
    """A caption's panel marker: `<bold>a</bold>` before "Genomic organization...".

    Read from the markup, not guessed from the letters, so a caption sentence that
    legitimately begins with "a" keeps it.
    """
    if tag not in ("bold", "italic", "label"):
        return False
    return re.fullmatch(r"[a-z][).]?", "".join(el.itertext()).strip()) is not None


def _captions_under(el: ET.Element) -> list[str]:
    """Every figure/table caption at any depth below this element, in document order."""
    out = []
    for node in el.iter():                     # document order, not set order
        if node is el or node.tag.split("}")[-1] not in CAPTION_OF:
            continue
        cap = _caption(node)
        if cap:
            out.append(cap)
    return out


def section_kind(sec_type: str, title: str) -> str:
    """Canonical kind for a section, from its `sec-type` and its heading."""
    probe = f"{(sec_type or '').replace('|', ' ')} {title or ''}".strip().lower()
    for kind, pattern in _KIND_PATTERNS:
        if re.search(pattern, probe):
            return kind
    return "other"


def _walk(sec: ET.Element, trail: list[str], out: list[dict], inherited: str) -> None:
    """Depth-first over a section and its subsections, one record per section."""
    title_el = sec.find("title")
    title = _clean(_block_text(title_el)) if title_el is not None else ""
    path = trail + ([title] if title else [])
    kind = section_kind(sec.get("sec-type", ""), title)
    # A subsection called "Animals" under Methods is still methods. Only a subsection that
    # names its own kind overrides what it sits inside. A subsection the patterns pushed to
    # `other` on purpose (an acknowledgement, a data-availability note) keeps that.
    if kind == "other" and inherited != "other" and not _NOT_INHERITED.search(
        f"{sec.get('sec-type', '')} {title}".lower()
    ):
        kind = inherited

    blocks: list[str] = []
    for child in sec:
        tag = child.tag.split("}")[-1]
        if tag == "sec":
            continue  # handled below, as its own record
        if tag in PROSE:
            t = _clean(_block_text(child))
            if t:
                blocks.append(t)
            blocks.extend(_captions_under(child))
        elif tag in CAPTION_OF:
            cap = _caption(child)
            if cap:
                blocks.append(cap)

    if blocks:
        out.append({
            "kind": kind,
            "path": " > ".join(path) if path else (title or kind.title()),
            "title": title,
            "text": "\n\n".join(blocks),
        })
    for child in sec.findall("sec"):
        _walk(child, path, out, kind)


def parse_article(art: ET.Element) -> dict:
    """One `<article>` element -> {pmid, pmcid, licence, sections}. Sections may be empty."""
    ids = {}
    for aid in art.findall(".//front//article-id"):
        ids[aid.get("pub-id-type", "")] = (aid.text or "").strip()
    body = art.find("body")
    sections: list[dict] = []
    if body is not None:
        loose: list[str] = []          # prose before the first <sec>
        trailing: list[str] = []       # prose after it
        for child in body:
            tag = child.tag.split("}")[-1]
            if tag == "sec":
                _walk(child, [], sections, "other")
            elif tag in PROSE:
                t = _clean(_block_text(child))
                bucket = trailing if sections else loose
                if t:
                    bucket.append(t)
                bucket.extend(_captions_under(child))
            elif tag in CAPTION_OF:
                cap = _caption(child)
                if cap:
                    loose.append(cap)
        # Some articles (letters, short reports) have no <sec> at all, only paragraphs.
        # An opening without a heading (a letter, a short report) belongs first; an
        # afterword (acknowledgements, a floated caption) belongs last. Merging the two
        # into one record put the afterword ahead of the Introduction.
        if loose:
            sections.insert(0, {"kind": "other", "path": "Full text", "title": "",
                                "text": "\n\n".join(loose)})
        if trailing:
            sections.append({"kind": "other", "path": "Full text (end)", "title": "",
                             "text": "\n\n".join(trailing)})

    floats = art.find("floats-group")
    if floats is not None:
        caps = _captions_under(floats) + [c for c in (_caption(floats),) if c]
        if caps:
            sections.append({"kind": "other", "path": "Figures and tables", "title": "",
                             "text": "\n\n".join(caps)})

    lic = art.find(".//permissions/license")
    href = lic.get(XLINK_HREF) if lic is not None else None
    if href is None and lic is not None:
        link = lic.find(".//ext-link")
        href = link.get(XLINK_HREF) if link is not None else None
    statement = ""
    if lic is not None:
        statement = _clean(_block_text(lic))
    if not statement:
        cs = art.find(".//permissions/copyright-statement")
        statement = _clean(_block_text(cs)) if cs is not None else ""
    return {
        "pmid": ids.get("pmid", ""),
        "pmcid": ids.get("pmc", "") or ids.get("pmcid", ""),
        "licence_href": href or "",
        "licence_text": statement[:400],
        "open_licence": bool(href and "creativecommons.org" in href),
        "sections": sections,
    }


def parse_pmc_xml(xml_text: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise PMCError(f"PMC returned XML that will not parse: {e}") from None
    return [parse_article(a) for a in root.iter("article")]


def _licence_name(href: str) -> str:
    """A short name for a licence URL, or the URL itself if it is not one Cora knows.

    Creative Commons serves dedications under /publicdomain/ and licences under
    /licenses/. Matching only the latter left CC0 rendering as the whole URL, uppercased
    with its slashes spaced out.
    """
    url = (href or "").rstrip("/")
    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)(?:/([\d.]+))?", url, re.I)
    if m:
        return f"CC {m.group(1).upper()}" + (f" {m.group(2)}" if m.group(2) else "")
    m = re.search(r"creativecommons\.org/publicdomain/(zero|mark)(?:/([\d.]+))?", url, re.I)
    if m:
        return ("CC0" if m.group(1).lower() == "zero" else "Public Domain Mark") + (
            f" {m.group(2)}" if m.group(2) else "")
    return url or "terms not stated"


def licence_label(open_licence: bool, href: str, text: str) -> str:
    """One line a person can read, shown wherever full text is quoted."""
    if open_licence:
        return f"open licence ({_licence_name(href)})"
    if text:
        return "no open licence declared - readable in PMC, quote with citation, do not redistribute"
    return "no licence stated - quote with citation, do not redistribute"


# --- storing ------------------------------------------------------------------------

def store(conn, pmid: str, pmcid: str, parsed: dict | None, status: str) -> int:
    """Record one paper's outcome. Returns the number of characters stored.

    Every attempt is recorded, including the misses, so a re-run costs nothing for papers
    already tried and `--refresh` is an explicit choice rather than the default.
    """
    sections = (parsed or {}).get("sections", [])
    n_chars = sum(len(s["text"]) for s in sections)
    conn.execute("DELETE FROM fulltext_section WHERE pmid = ?", (pmid,))
    for i, s in enumerate(sections):
        conn.execute(
            "INSERT INTO fulltext_section (pmid, ord, kind, path, text) VALUES (?,?,?,?,?)",
            (pmid, i, s["kind"], s["path"], s["text"]),
        )
    conn.execute(
        """INSERT INTO fulltext (pmid, pmcid, status, retrieved_at, licence_href, licence_text,
                                 open_licence, n_chars, n_sections)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(pmid) DO UPDATE SET
             pmcid=excluded.pmcid, status=excluded.status, retrieved_at=excluded.retrieved_at,
             licence_href=excluded.licence_href, licence_text=excluded.licence_text,
             open_licence=excluded.open_licence, n_chars=excluded.n_chars,
             n_sections=excluded.n_sections""",
        (pmid, pmcid, status, db.now_iso(), (parsed or {}).get("licence_href", ""),
         (parsed or {}).get("licence_text", ""), int(bool((parsed or {}).get("open_licence"))),
         n_chars, len(sections)),
    )
    return n_chars


def fetch(conn, pmids: list[str], refresh: bool = False, progress=None) -> dict:
    """Fetch full text for `pmids`, skipping those already tried unless `refresh`.

    Resumable by construction: each batch is committed before the next request, so an
    interrupted run loses at most one batch and picks up where it stopped.
    """
    pmids = [str(p) for p in pmids]
    if not refresh:
        done = {r["pmid"] for r in conn.execute("SELECT pmid FROM fulltext").fetchall()}
        pmids = [p for p in pmids if p not in done]
    out = {"asked": len(pmids), "in_pmc": 0, "stored": 0, "no_body": 0, "not_in_pmc": 0,
           "chars": 0, "failed": 0, "kept_on_failure": 0}
    if not pmids:
        return out

    mapping = pmcids_for(pmids)
    out["in_pmc"] = len(mapping)
    # On a refresh, a paper whose body is already stored must not be demoted to
    # "not in PubMed Central" because the id converter happened not to return it this
    # time. `store` deletes the old sections, so that would destroy a body Cora has and
    # break every card quoting it - the converter hiccuping is not evidence about PMC.
    held = {r["pmid"] for r in conn.execute(
        "SELECT pmid FROM fulltext WHERE status = 'ok' AND n_sections > 0").fetchall()}
    for pmid in pmids:
        if pmid in mapping:
            continue
        if pmid in held:
            out["kept_on_failure"] += 1
            continue
        store(conn, pmid, "", None, "not_in_pmc")
        out["not_in_pmc"] += 1
    conn.commit()

    pairs = list(mapping.items())
    by_pmcid = {v: k for k, v in mapping.items()}
    for i in range(0, len(pairs), FETCH_BATCH):
        chunk = [p for _, p in pairs[i : i + FETCH_BATCH]]
        failed: set[str] = set()
        try:
            articles = parse_pmc_xml(efetch_pmc(chunk))
        except PMCError:
            if len(chunk) == 1:
                raise
            articles = []
            for one in chunk:  # one bad article must not lose the whole batch
                try:
                    articles += parse_pmc_xml(efetch_pmc([one]))
                except PMCError:
                    failed.add(one)
        if not articles and not failed:
            # The request worked but the reply carried no <article> at all - an <ERROR>
            # body, or an empty set. PMC said nothing about these papers, so recording
            # "metadata only" would be a false statement that is never revisited: a
            # non-refresh run skips any paper already in `fulltext`.
            failed.update(chunk)
        seen = set()
        for art in articles:
            pmid = art["pmid"] if art["pmid"] in mapping else by_pmcid.get(
                _pmcid(art["pmcid"]), "")
            if not pmid or pmid not in mapping:
                continue
            seen.add(pmid)
            if art["sections"]:
                out["chars"] += store(conn, pmid, mapping[pmid], art, "ok")
                out["stored"] += 1
            elif pmid in held:
                # The request succeeded but carried no body this time. That is not
                # evidence the body is gone, and `store` would delete the one Cora has.
                out["kept_on_failure"] += 1
            else:
                store(conn, pmid, mapping[pmid], art, "no_body")
                out["no_body"] += 1
        for pmcid in chunk:
            pmid = by_pmcid[pmcid]
            if pmid in seen:
                continue
            if pmcid in failed:
                # The request failed; PMC said nothing about this paper. Recording
                # "metadata only" would be a false statement that is never retried,
                # because an already-tried paper is skipped. Leave it untried instead.
                out["failed"] += 1
                continue
            if pmid in held:
                out["kept_on_failure"] += 1
                continue
            store(conn, pmid, pmcid, None, "no_body")   # asked for, PMC served no body
            out["no_body"] += 1
        conn.commit()
        if progress:
            progress(min(i + FETCH_BATCH, len(pairs)), len(pairs), out)
    return out
