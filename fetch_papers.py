import csv
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import requests

ROOT_DIR = Path(r"E:\Rocket_PINN")
BUCKETS = {
    "01_Rocket_Nozzle_Optimization": {
        "label": "Rocket Nozzle Optimization",
        "queries": [
            "rocket nozzle optimization",
            "supersonic nozzle contour design",
            "Rao parabolic nozzle optimization",
            "aerospike nozzle CFD optimization",
            "bell nozzle thrust optimization",
            "adjoint nozzle shape optimization",
        ],
        "must_any": [
            "nozzle", "aerospike", "thrust", "supersonic", "rocket", "contour", "diffuser", "plume"
        ],
        "prefer": [
            "optimization", "adjoint", "cfd", "contour", "rao", "bell", "aerospike", "thrust", "shape", "design", "shock", "isentropic"
        ],
        "exclude": ["galaxy", "astrophys", "accretion", "black hole", "pulsar", "stellar", "inkjet", "3d print", "spray drying"],
        "target_min": 12,
        "target_max": 15,
    },
    "02_Physics_Informed_Neural_Networks": {
        "label": "Physics-Informed Neural Networks",
        "queries": [
            "Physics-Informed Neural Networks",
            "PINN partial differential equations",
            "PINN Navier-Stokes",
            "PINN compressible Euler equations",
            "PINN shock capturing",
            "adaptive activation functions PINN",
        ],
        "must_any": [
            "physics-informed", "physics informed", "pinn"
        ],
        "prefer": [
            "euler", "navier-stokes", "shock", "compressible", "adaptive activation", "partial differential", "pde", "conservation", "discontinuity", "hyperbolic"
        ],
        "exclude": ["covid", "epidemic", "finance", "option pricing", "battery", "power grid", "seismic", "mri", "cardiac"],
        "target_min": 12,
        "target_max": 15,
    },
    "03_Rocket_Nozzle_PINN_Hybrid": {
        "label": "Rocket Nozzle PINN Hybrid",
        "queries": [
            "Physics-Informed Neural Network nozzle",
            "PINN supersonic flow",
            "Physics-Informed Neural Network aerodynamics shape optimization",
            "PINN compressible flow shock",
            "surrogate modeling rocket nozzle neural network",
        ],
        "must_any": [
            "nozzle", "supersonic", "hypersonic", "compressible", "aerodynamic", "shock", "transonic", "rocket", "euler"
        ],
        "must_also_any": [
            "neural network", "physics-informed", "physics informed", "pinn", "deep learning", "surrogate", "machine learning"
        ],
        "prefer": [
            "nozzle", "supersonic", "shock", "shape optimization", "rocket", "compressible", "pinn", "physics-informed", "aerodynamic", "mach"
        ],
        "exclude": ["inkjet", "fuel injector droplet", "cardiac", "blood flow"],
        "target_min": 12,
        "target_max": 15,
    },
}

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "RocketPINN-LiteratureCollector/1.0 (mailto:research@local.invalid)"
})

API_SLEEP_SEC = 3.0


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def extract_first_author_lastname(authors: list[str]) -> str:
    if not authors:
        return "Unknown"
    first = authors[0].strip()
    if "," in first:
        last = first.split(",")[0].strip()
    else:
        parts = [p for p in re.split(r"\s+", first) if p]
        # Skip trailing suffixes like Jr., III
        while len(parts) > 1 and parts[-1].rstrip(".").lower() in {"jr", "sr", "ii", "iii", "iv"}:
            parts.pop()
        last = parts[-1] if parts else "Unknown"
    last = re.sub(r"[^A-Za-z0-9]", "", last)
    return last or "Unknown"


def sanitize_short_title(title: str, max_words: int = 6, max_chars: int = 55) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\s-]", " ", title or "Untitled")
    words = [w for w in re.split(r"[\s-]+", cleaned) if w]
    stop = {"a", "an", "the", "of", "for", "on", "in", "to", "with", "and", "by", "via", "using", "from"}
    selected = []
    for i, w in enumerate(words):
        if i > 0 and w.lower() in stop and len(selected) >= 2:
            continue
        selected.append(w)
        if len(selected) >= max_words:
            break
    if not selected:
        selected = words[:max_words] or ["Paper"]
    slug = "_".join(selected)
    if len(slug) > max_chars:
        slug = slug[:max_chars].rstrip("_")
    return slug or "Paper"


def build_filename(year: str, authors: list[str], title: str) -> str:
    yr = re.sub(r"[^0-9]", "", str(year or ""))[:4] or "0000"
    last = extract_first_author_lastname(authors)
    short = sanitize_short_title(title)
    return f"{yr}_{last}_{short}.pdf"


def score_candidate(cand: dict, cfg: dict) -> int:
    text = f"{cand.get('title', '')} {cand.get('abstract', '')}".lower()
    title_l = (cand.get("title") or "").lower()
    if any(ex in text for ex in cfg.get("exclude", [])):
        return -100
    must_any = cfg.get("must_any", [])
    if must_any and not any(k in text for k in must_any):
        return -50
    must_also = cfg.get("must_also_any", [])
    if must_also and not any(k in text for k in must_also):
        return -50
    score = 0
    for k in cfg.get("prefer", []):
        if k in title_l:
            score += 6
        elif k in text:
            score += 2
    # Bonus for citations or recent high-relevance
    cites = cand.get("citations") or 0
    if cites >= 500:
        score += 12
    elif cites >= 100:
        score += 8
    elif cites >= 20:
        score += 4
    # Bonus for direct query phrase hits in title
    if cand.get("source") == "arXiv":
        score += 2
    return score


def query_arxiv(query: str, max_results: int = 12) -> list[dict]:
    url = "http://export.arxiv.org/api/query"
    terms = [t.strip() for t in query.split() if t.strip()]
    search_expr = " AND ".join(f'all:"{t}"' if "-" in t else f"all:{t}" for t in terms)
    params = {
        "search_query": search_expr,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    out = []
    try:
        r = SESSION.get(url, params=params, timeout=25)
        if r.status_code != 200:
            print(f"  [arXiv] HTTP {r.status_code} for '{query}'")
            return out
        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(r.text)
        entries = root.findall("atom:entry", ns)
        if not entries and len(terms) > 3:
            # Relax overly long AND query to top 3 keywords
            time.sleep(API_SLEEP_SEC)
            relaxed = " AND ".join(f'all:"{t}"' if "-" in t else f"all:{t}" for t in terms[:3])
            params["search_query"] = relaxed
            r = SESSION.get(url, params=params, timeout=25)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                entries = root.findall("atom:entry", ns)
        for entry in entries:
            eid = (entry.findtext("atom:id", "", ns) or "").strip()
            arxiv_id = eid.split("/abs/")[-1]
            arxiv_base = re.sub(r"v\d+$", "", arxiv_id)
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "").strip())
            abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "").strip())
            published = entry.findtext("atom:published", "", ns) or ""
            year = published[:4] if len(published) >= 4 else ""
            authors = [
                (a.findtext("atom:name", "", ns) or "").strip()
                for a in entry.findall("atom:author", ns)
            ]
            pdf_url = ""
            for link in entry.findall("atom:link", ns):
                if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                    pdf_url = link.attrib.get("href", "")
                    break
            if not pdf_url and arxiv_id:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            doi = (entry.findtext("arxiv:doi", "", ns) or "").strip()
            out.append({
                "title": title,
                "authors": authors,
                "year": year,
                "abstract": abstract,
                "arxiv_id": arxiv_base,
                "doi": doi.lower(),
                "ntrs_id": "",
                "pdf_url": pdf_url,
                "source_url": eid,
                "source": "arXiv",
                "citations": 0,
                "paywalled": False,
            })
    except Exception as e:
        print(f"  [arXiv] error for '{query}': {e}")
    return out


def query_ntrs(query: str, max_results: int = 12) -> list[dict]:
    url = "https://ntrs.nasa.gov/api/citations/search"
    params = {"q": query, "page[size]": max_results}
    out = []
    try:
        r = SESSION.get(url, params=params, timeout=25)
        if r.status_code != 200:
            print(f"  [NTRS] HTTP {r.status_code} for '{query}'")
            return out
        for item in r.json().get("results", []):
            ntrs_id = str(item.get("id") or "")
            title = re.sub(r"\s+", " ", (item.get("title") or "").strip())
            abstract = re.sub(r"\s+", " ", (item.get("abstract") or "").strip())
            authors = [
                a.get("meta", {}).get("author", {}).get("name", "")
                for a in item.get("authorAffiliations", [])
                if a.get("meta", {}).get("author", {}).get("name")
            ]
            year = ""
            pubs = item.get("publications") or []
            if pubs and pubs[0].get("publicationDate"):
                year = str(pubs[0]["publicationDate"])[:4]
            elif item.get("distributionDate"):
                year = str(item["distributionDate"])[:4]
            elif len(ntrs_id) >= 4 and ntrs_id[:4].isdigit():
                year = ntrs_id[:4]
            pdf_path = ""
            for d in item.get("downloads", []):
                p = (d.get("links") or {}).get("pdf")
                if p:
                    pdf_path = p
                    break
            pdf_url = f"https://ntrs.nasa.gov{pdf_path}" if pdf_path.startswith("/") else pdf_path
            doi = ""
            for ident in item.get("otherReportNumbers", []):
                if isinstance(ident, str) and ident.lower().startswith("10."):
                    doi = ident.lower()
                    break
            out.append({
                "title": title,
                "authors": authors,
                "year": year,
                "abstract": abstract,
                "arxiv_id": "",
                "doi": doi,
                "ntrs_id": ntrs_id,
                "pdf_url": pdf_url,
                "source_url": f"https://ntrs.nasa.gov/citations/{ntrs_id}",
                "source": "NASA NTRS",
                "citations": 0,
                "paywalled": not bool(pdf_url),
            })
    except Exception as e:
        print(f"  [NTRS] error for '{query}': {e}")
    return out


def query_openalex(query: str, max_results: int = 15) -> list[dict]:
    url = "https://api.openalex.org/works"
    out = []
    # Fetch both OA-filtered (guaranteed PDF candidates) and top-relevance overall (to catch classic cited/paywalled)
    for extra_params in [{"filter": "is_oa:true"}, {}]:
        params = {
            "search": query,
            "per-page": max_results,
            "sort": "relevance_score:desc",
            **extra_params,
        }
        try:
            r = SESSION.get(url, params=params, timeout=25)
            if r.status_code != 200:
                print(f"  [OpenAlex] HTTP {r.status_code} for '{query}'")
                continue
            for w in r.json().get("results", []):
                title = re.sub(r"\s+", " ", (w.get("title") or "").strip())
                if not title:
                    continue
                year = str(w.get("publication_year") or "")
                authors = [
                    (au.get("author") or {}).get("display_name", "")
                    for au in w.get("authorships", [])
                    if (au.get("author") or {}).get("display_name")
                ]
                doi = (w.get("doi") or "").replace("https://doi.org/", "").strip().lower()
                loc = w.get("best_oa_location") or {}
                pdf_url = loc.get("pdf_url") or ""
                if not pdf_url:
                    for ol in w.get("locations", []):
                        if ol.get("is_oa") and ol.get("pdf_url"):
                            pdf_url = ol["pdf_url"]
                            break
                arxiv_id = ""
                for id_key, id_val in (w.get("ids") or {}).items():
                    if "arxiv" in str(id_val).lower():
                        m = re.search(r"(\d{4}\.\d{4,5})", str(id_val))
                        if m:
                            arxiv_id = m.group(1)
                if not pdf_url and arxiv_id:
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                abs_idx = w.get("abstract_inverted_index") or {}
                abstract = ""
                if abs_idx:
                    pos_words = []
                    for word, positions in abs_idx.items():
                        for p in positions:
                            pos_words.append((p, word))
                    pos_words.sort()
                    abstract = " ".join(pw[1] for pw in pos_words)
                is_oa = bool((w.get("open_access") or {}).get("is_oa"))
                source_url = w.get("doi") or w.get("id") or pdf_url
                out.append({
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "abstract": abstract,
                    "arxiv_id": arxiv_id,
                    "doi": doi,
                    "ntrs_id": "",
                    "pdf_url": pdf_url,
                    "source_url": source_url,
                    "source": "OpenAlex",
                    "citations": int(w.get("cited_by_count") or 0),
                    "paywalled": (not is_oa) or (not bool(pdf_url)),
                })
        except Exception as e:
            print(f"  [OpenAlex] error for '{query}': {e}")
        time.sleep(API_SLEEP_SEC)
    return out


def query_semantic_scholar(query: str, max_results: int = 10) -> list[dict]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,authors,year,abstract,openAccessPdf,externalIds,citationCount,url",
    }
    out = []
    try:
        r = SESSION.get(url, params=params, timeout=20)
        if r.status_code == 429:
            print(f"  [S2] HTTP 429 rate-limited for '{query}' (skipping gracefully)")
            return out
        if r.status_code != 200:
            print(f"  [S2] HTTP {r.status_code} for '{query}'")
            return out
        for p in r.json().get("data", []):
            title = re.sub(r"\s+", " ", (p.get("title") or "").strip())
            authors = [a.get("name", "") for a in (p.get("authors") or []) if a.get("name")]
            ext = p.get("externalIds") or {}
            arxiv_id = re.sub(r"v\d+$", "", str(ext.get("ArXiv") or ""))
            doi = str(ext.get("DOI") or "").lower()
            oa = p.get("openAccessPdf") or {}
            pdf_url = oa.get("url") or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else "")
            out.append({
                "title": title,
                "authors": authors,
                "year": str(p.get("year") or ""),
                "abstract": re.sub(r"\s+", " ", (p.get("abstract") or "").strip()),
                "arxiv_id": arxiv_id,
                "doi": doi,
                "ntrs_id": "",
                "pdf_url": pdf_url,
                "source_url": p.get("url") or pdf_url,
                "source": "Semantic Scholar",
                "citations": int(p.get("citationCount") or 0),
                "paywalled": not bool(pdf_url),
            })
    except Exception as e:
        print(f"  [S2] error for '{query}': {e}")
    return out


def query_core_checked(query: str, max_results: int = 8) -> tuple[list[dict], bool]:
    url = "https://api.core.ac.uk/v3/search/works"
    params = {"q": query, "limit": max_results}
    out = []
    try:
        r = SESSION.get(url, params=params, timeout=20)
        if r.status_code in (401, 403, 429):
            print(f"  [CORE] HTTP {r.status_code} for '{query}' (skipping gracefully)")
            return out, True
        if r.status_code != 200:
            return out, False
        for item in r.json().get("results", []):
            title = re.sub(r"\s+", " ", (item.get("title") or "").strip())
            authors = [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")]
            pdf_url = item.get("downloadUrl") or ""
            doi = str(item.get("doi") or "").lower()
            out.append({
                "title": title,
                "authors": authors,
                "year": str(item.get("yearPublished") or ""),
                "abstract": re.sub(r"\s+", " ", (item.get("abstract") or "").strip()),
                "arxiv_id": "",
                "doi": doi,
                "ntrs_id": "",
                "pdf_url": pdf_url,
                "source_url": pdf_url or (f"https://doi.org/{doi}" if doi else ""),
                "source": "CORE",
                "citations": 0,
                "paywalled": not bool(pdf_url),
            })
    except Exception as e:
        print(f"  [CORE] error for '{query}': {e}")
    return out, False


def query_core(query: str, max_results: int = 8) -> list[dict]:
    return query_core_checked(query, max_results=max_results)[0]


def download_and_verify_pdf(pdf_url: str, dest_path: Path) -> tuple[bool, str]:
    if not pdf_url:
        return False, "No PDF URL"
    try:
        r = SESSION.get(pdf_url, timeout=45, allow_redirects=True, stream=True)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "application/pdf" not in ctype:
            return False, f"Invalid Content-Type: {ctype}"
        chunks = []
        for chunk in r.iter_content(chunk_size=65536):
            if chunk:
                chunks.append(chunk)
        data = b"".join(chunks)
        if not data.startswith(b"%PDF-"):
            return False, "Missing %PDF- magic header"
        if len(data) < 10000:
            return False, f"Suspiciously small file ({len(data)} bytes)"
        dest_path.write_bytes(data)
        # Verify readability via PyMuPDF
        try:
            doc = fitz.open(dest_path)
            n_pages = len(doc)
            doc.close()
            if n_pages < 1:
                dest_path.unlink(missing_ok=True)
                return False, "Zero-page PDF"
        except Exception as pe:
            dest_path.unlink(missing_ok=True)
            return False, f"Corrupt PDF: {pe}"
        return True, f"OK ({len(data)//1024} KB)"
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        return False, f"Download error: {e}"


def main():
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    for folder in BUCKETS:
        (ROOT_DIR / folder).mkdir(parents=True, exist_ok=True)

    seen_titles = set()
    seen_arxiv = set()
    seen_doi = set()
    seen_ntrs = set()

    # Track already downloaded files in case of re-run
    downloaded_records = []
    paywalled_records = []

    # Probe S2 and CORE once to avoid spamming 429s if globally rate-limited
    s2_429_streak = 0
    s2_available = True
    core_available = True

    for folder, cfg in BUCKETS.items():
        print(f"\n=== Collecting candidates for {folder} ({cfg['label']}) ===")
        candidates = []

        for q in cfg["queries"]:
            print(f"Querying: '{q}'")
            # 1. arXiv
            res = query_arxiv(q, max_results=12)
            candidates.extend(res)
            time.sleep(API_SLEEP_SEC)

            # 2. NASA NTRS (especially rich for nozzle & supersonic aerospace)
            res = query_ntrs(q, max_results=10)
            candidates.extend(res)
            time.sleep(API_SLEEP_SEC)

            # 3. OpenAlex (citation counts + OA PDFs + paywall discovery)
            res = query_openalex(q, max_results=12)
            candidates.extend(res)

            # 4. Semantic Scholar (disable after 2 consecutive empty/429 responses)
            if s2_available:
                res = query_semantic_scholar(q, max_results=6)
                if not res:
                    s2_429_streak += 1
                    if s2_429_streak >= 2:
                        s2_available = False
                        print("  [S2] Disabled for remaining queries due to rate limiting")
                else:
                    s2_429_streak = 0
                candidates.extend(res)
                time.sleep(API_SLEEP_SEC)

            # 5. CORE (disable only on HTTP 401/403/429 block, not empty search hits)
            if core_available:
                res, core_blocked = query_core_checked(q, max_results=5)
                if core_blocked:
                    core_available = False
                    print("  [CORE] Disabled for remaining queries due to rate limiting/auth")
                candidates.extend(res)
                time.sleep(API_SLEEP_SEC)

        # Deduplicate within bucket candidates and score
        deduped = {}
        for c in candidates:
            nt = normalize_title(c["title"])
            if not nt or len(nt) < 10:
                continue
            sc = score_candidate(c, cfg)
            c["score"] = sc
            if sc < 0:
                continue
            # Prefer candidate with pdf_url and higher citation/score
            prev = deduped.get(nt)
            if prev is None:
                deduped[nt] = c
            else:
                prev_rank = (1 if prev["pdf_url"] else 0, prev["score"], prev["citations"])
                cur_rank = (1 if c["pdf_url"] else 0, c["score"], c["citations"])
                if cur_rank > prev_rank:
                    # Preserve abstract/citations if missing
                    if not c["abstract"] and prev["abstract"]:
                        c["abstract"] = prev["abstract"]
                    if prev["citations"] > c["citations"]:
                        c["citations"] = prev["citations"]
                    deduped[nt] = c

        ranked = sorted(
            deduped.values(),
            key=lambda x: (1 if x["pdf_url"] else 0, x["score"], x["citations"], int(x["year"]) if str(x["year"]).isdigit() else 0),
            reverse=True,
        )

        saved_count = 0
        target_max = cfg["target_max"]
        folder_path = ROOT_DIR / folder

        for c in ranked:
            nt = normalize_title(c["title"])
            ax = c.get("arxiv_id", "")
            doi = c.get("doi", "")
            ntrs = c.get("ntrs_id", "")

            if nt in seen_titles or (ax and ax in seen_arxiv) or (doi and doi in seen_doi) or (ntrs and ntrs in seen_ntrs):
                continue

            if not c["pdf_url"]:
                if c["score"] >= 6 and len([p for p in paywalled_records if p["Category"] == cfg["label"]]) < 8:
                    paywalled_records.append({
                        "Category": cfg["label"],
                        "Title": c["title"],
                        "Authors": "; ".join(c["authors"][:5]),
                        "Year": c["year"],
                        "Source_URL": c["source_url"],
                        "Reason": "No open-access PDF / paywalled or metadata-only",
                    })
                continue

            if saved_count >= target_max:
                continue

            fname = build_filename(c["year"], c["authors"], c["title"])
            dest = folder_path / fname
            # Handle rare filename collision
            if dest.exists():
                stem = dest.stem
                dest = folder_path / f"{stem}_2.pdf"

            print(f"  Downloading [{c['source']}] (score={c['score']}, cites={c['citations']}): {dest.name}")
            ok, msg = download_and_verify_pdf(c["pdf_url"], dest)
            time.sleep(API_SLEEP_SEC)

            if ok:
                saved_count += 1
                seen_titles.add(nt)
                if ax:
                    seen_arxiv.add(ax)
                if doi:
                    seen_doi.add(doi)
                if ntrs:
                    seen_ntrs.add(ntrs)

                downloaded_records.append({
                    "Category": cfg["label"],
                    "Folder": folder,
                    "Filename": dest.name,
                    "Title": c["title"],
                    "Authors": "; ".join(c["authors"]),
                    "Year": c["year"],
                    "Source_URL": c["pdf_url"],
                    "Canonical_URL": c["source_url"],
                    "Source": c["source"],
                    "Abstract": c["abstract"],
                    "Citations": c["citations"],
                })
                print(f"    -> SAVED ({saved_count}/{target_max}): {msg}")
            else:
                print(f"    -> REJECTED: {msg}")
                if "403" in msg or "401" in msg or "Content-Type" in msg:
                    paywalled_records.append({
                        "Category": cfg["label"],
                        "Title": c["title"],
                        "Authors": "; ".join(c["authors"][:5]),
                        "Year": c["year"],
                        "Source_URL": c["source_url"],
                        "Reason": msg,
                    })

        print(f"=== {folder}: saved {saved_count} valid PDFs ===")

    # Persist metadata JSON for manifest & overview generation
    (ROOT_DIR / "metadata_cache.json").write_text(
        json.dumps({"downloaded": downloaded_records, "paywalled": paywalled_records}, indent=2),
        encoding="utf-8",
    )
    print("\nDone. Total valid PDFs downloaded:", len(downloaded_records))


if __name__ == "__main__":
    main()
