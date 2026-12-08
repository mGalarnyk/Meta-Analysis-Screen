"""Fetch abstracts for target meta-analyses via NCBI Entrez.

Reads unique target_meta_pmid from a candidate CSV, hits eutils efetch, extracts
the AbstractText, and writes a JSON mapping keyed by meta_id.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import requests

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch_batch(pmids: list[str], timeout: int = 30) -> dict[str, str]:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
    }
    r = requests.get(EFETCH, params=params, timeout=timeout)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out: dict[str, str] = {}
    for art in root.findall(".//PubmedArticle"):
        pmid_node = art.find(".//MedlineCitation/PMID")
        if pmid_node is None or pmid_node.text is None:
            continue
        pmid = pmid_node.text.strip()
        parts: list[str] = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            text = "".join(ab.itertext()).strip()
            if not text:
                continue
            parts.append(f"{label}: {text}" if label else text)
        out[pmid] = "\n\n".join(parts)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-csv", required=True, type=Path,
                    help="A candidate CSV that contains meta_id, target_meta_pmid, target_meta_title columns")
    ap.add_argument("--out", required=True, type=Path,
                    help="Path to write the JSON mapping (keyed by meta_id -> {pmid, title, abstract})")
    args = ap.parse_args()

    df = pd.read_csv(args.source_csv, usecols=["meta_id", "target_meta_pmid", "target_meta_title"])
    df["meta_id"] = df["meta_id"].astype(str)
    df["target_meta_pmid"] = df["target_meta_pmid"].astype(str)
    unique = df.drop_duplicates(subset=["meta_id"]).reset_index(drop=True)
    pmids = unique["target_meta_pmid"].tolist()
    print(f"[fetch] {len(pmids)} unique target meta-analyses")

    abstracts: dict[str, str] = {}
    batch = 20
    for i in range(0, len(pmids), batch):
        chunk = pmids[i:i + batch]
        print(f"  batch {i//batch + 1}: {len(chunk)} PMIDs")
        try:
            got = fetch_batch(chunk)
        except Exception as e:
            print(f"    error: {e}; skipping this batch")
            got = {}
        abstracts.update(got)
        time.sleep(0.4)

    out: dict[str, dict[str, str]] = {}
    missing = []
    for _, row in unique.iterrows():
        mid = row["meta_id"]
        pmid = row["target_meta_pmid"]
        abs_text = abstracts.get(pmid, "").strip()
        if not abs_text:
            missing.append((mid, pmid, row["target_meta_title"]))
        out[mid] = {
            "target_meta_pmid": pmid,
            "target_meta_title": str(row["target_meta_title"]),
            "target_meta_abstract": abs_text,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\n[wrote] {args.out}  ({len(out)} entries, {len(missing)} missing abstract)")
    for mid, pmid, title in missing:
        print(f"  MISSING abstract: meta_id={mid} pmid={pmid}  {title[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
