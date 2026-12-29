import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf as fitz
import requests

from fetch_papers import (
    ROOT_DIR,
    SESSION,
    API_SLEEP_SEC,
    build_filename,
    download_and_verify_pdf,
    normalize_title,
)

TO_REMOVE = {
    "2020_Talnikar_Adjoint_based_trailing_edge_shape_optimization.pdf",
    "2021_Diab_PINNs_for_Solution_Hyperbolic_Buckley_Leverett.pdf",
    "2026_Liu_Error_Analysis_Tr_PINNs_Algorithm_2D.pdf",
    "2025_Geshani_Physics_Informed_Machine_Learning_Approach_Augmenting.pdf",
    "2026_Lin_A_Unified_Benchmark_Study_Shock_Like.pdf",
}

ARXIV_REPLACEMENTS = [
    ("02_Physics_Informed_Neural_Networks", "Physics-Informed Neural Networks", "1711.10561"),
    ("02_Physics_Informed_Neural_Networks", "Physics-Informed Neural Networks", "1906.01170"),
    ("03_Rocket_Nozzle_PINN_Hybrid", "Rocket Nozzle PINN Hybrid", "2501.01934"),
    ("03_Rocket_Nozzle_PINN_Hybrid", "Rocket Nozzle PINN Hybrid", "2202.07141"),
]

# Also fetch one high-value NASA NTRS rocket nozzle report for Bucket 1
NTRS_REPLACEMENT_QUERY = "plug nozzle contour optimization"


def fetch_arxiv_by_id(arxiv_id: str) -> dict | None:
    r = SESSION.get("http://export.arxiv.org/api/query", params={"id_list": arxiv_id}, timeout=20)
    if r.status_code != 200:
        return None
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(r.text)
    entries = root.findall("atom:entry", ns)
    if not entries:
        return None
    e = entries[0]
    eid = (e.findtext("atom:id", "", ns) or "").strip()
    title = re.sub(r"\s+", " ", (e.findtext("atom:title", "", ns) or "").strip())
    abstract = re.sub(r"\s+", " ", (e.findtext("atom:summary", "", ns) or "").strip())
    year = (e.findtext("atom:published", "", ns) or "")[:4]
    authors = [(a.findtext("atom:name", "", ns) or "").strip() for a in e.findall("atom:author", ns)]
    pdf_url = f"https://arxiv.org/pdf/{eid.split('/abs/')[-1]}.pdf"
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "abstract": abstract,
        "pdf_url": pdf_url,
        "source_url": eid,
        "source": "arXiv",
    }


def fetch_ntrs_one(query: str, exclude_titles: set[str]) -> dict | None:
    r = SESSION.get("https://ntrs.nasa.gov/api/citations/search", params={"q": query, "page[size]": 10}, timeout=20)
    if r.status_code != 200:
        return None
    for item in r.json().get("results", []):
        title = re.sub(r"\s+", " ", (item.get("title") or "").strip())
        if normalize_title(title) in exclude_titles:
            continue
        pdfs = [d.get("links", {}).get("pdf") for d in item.get("downloads", []) if d.get("links", {}).get("pdf")]
        if not pdfs:
            continue
        ntrs_id = str(item.get("id") or "")
        authors = [
            a.get("meta", {}).get("author", {}).get("name", "")
            for a in item.get("authorAffiliations", [])
            if a.get("meta", {}).get("author", {}).get("name")
        ]
        pubs = item.get("publications") or []
        year = str(pubs[0]["publicationDate"])[:4] if pubs and pubs[0].get("publicationDate") else ntrs_id[:4]
        p = pdfs[0]
        pdf_url = f"https://ntrs.nasa.gov{p}" if p.startswith("/") else p
        return {
            "title": title,
            "authors": authors,
            "year": year,
            "abstract": re.sub(r"\s+", " ", (item.get("abstract") or "").strip()),
            "pdf_url": pdf_url,
            "source_url": f"https://ntrs.nasa.gov/citations/{ntrs_id}",
            "source": "NASA NTRS",
        }
    return None


def main():
    cache_path = ROOT_DIR / "metadata_cache.json"
    data = json.loads(cache_path.read_text(encoding="utf-8"))

    kept = []
    for rec in data["downloaded"]:
        if rec["Filename"] in TO_REMOVE:
            p = ROOT_DIR / rec["Folder"] / rec["Filename"]
            if p.exists():
                p.unlink()
                print("Removed:", p)
        else:
            kept.append(rec)

    existing_titles = {normalize_title(r["Title"]) for r in kept}

    # Replacement 1 for Bucket 1
    ntrs_cand = fetch_ntrs_one(NTRS_REPLACEMENT_QUERY, existing_titles)
    time.sleep(API_SLEEP_SEC)
    if not ntrs_cand:
        ntrs_cand = fetch_ntrs_one("rocket nozzle contour thrust", existing_titles)
        time.sleep(API_SLEEP_SEC)
    if ntrs_cand:
        fname = build_filename(ntrs_cand["year"], ntrs_cand["authors"], ntrs_cand["title"])
        dest = ROOT_DIR / "01_Rocket_Nozzle_Optimization" / fname
        ok, msg = download_and_verify_pdf(ntrs_cand["pdf_url"], dest)
        time.sleep(API_SLEEP_SEC)
        if ok:
            kept.append({
                "Category": "Rocket Nozzle Optimization",
                "Folder": "01_Rocket_Nozzle_Optimization",
                "Filename": dest.name,
                "Title": ntrs_cand["title"],
                "Authors": "; ".join(ntrs_cand["authors"]),
                "Year": ntrs_cand["year"],
                "Source_URL": ntrs_cand["pdf_url"],
                "Canonical_URL": ntrs_cand["source_url"],
                "Source": ntrs_cand["source"],
                "Abstract": ntrs_cand["abstract"],
                "Citations": 0,
            })
            existing_titles.add(normalize_title(ntrs_cand["title"]))
            print("Added Bucket 1:", dest.name, msg)

    # Replacements for Bucket 2 and Bucket 3
    for folder, cat_label, ax_id in ARXIV_REPLACEMENTS:
        cand = fetch_arxiv_by_id(ax_id)
        time.sleep(API_SLEEP_SEC)
        if not cand or normalize_title(cand["title"]) in existing_titles:
            continue
        fname = build_filename(cand["year"], cand["authors"], cand["title"])
        dest = ROOT_DIR / folder / fname
        ok, msg = download_and_verify_pdf(cand["pdf_url"], dest)
        time.sleep(API_SLEEP_SEC)
        if ok:
            kept.append({
                "Category": cat_label,
                "Folder": folder,
                "Filename": dest.name,
                "Title": cand["title"],
                "Authors": "; ".join(cand["authors"]),
                "Year": cand["year"],
                "Source_URL": cand["pdf_url"],
                "Canonical_URL": cand["source_url"],
                "Source": cand["source"],
                "Abstract": cand["abstract"],
                "Citations": 0,
            })
            existing_titles.add(normalize_title(cand["title"]))
            print(f"Added {folder}:", dest.name, msg)

    # Extract text snippets from all kept PDFs (especially those with empty abstracts)
    for rec in kept:
        p = ROOT_DIR / rec["Folder"] / rec["Filename"]
        try:
            doc = fitz.open(p)
            rec["Pages"] = len(doc)
            txt = "\n".join(doc[i].get_text("text") for i in range(min(2, len(doc))))
            doc.close()
            rec["PDF_Snippet"] = re.sub(r"\s+", " ", txt)[:1800]
        except Exception as e:
            rec["Pages"] = 0
            rec["PDF_Snippet"] = f"ERR: {e}"

    data["downloaded"] = kept
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Total kept after curation:", len(kept))
    for folder in ["01_Rocket_Nozzle_Optimization", "02_Physics_Informed_Neural_Networks", "03_Rocket_Nozzle_PINN_Hybrid"]:
        c = sum(1 for r in kept if r["Folder"] == folder)
        print(f"  {folder}: {c}")


if __name__ == "__main__":
    main()
