"""Ingest SEC 10-K filings from EDGAR and segment them into Item sections.

EDGAR is free but requires a descriptive User-Agent (SEC fair-access policy). We resolve
ticker -> CIK, pull the latest 10-K's primary document, strip HTML, and split on the
canonical Item headings (Item 1A Risk Factors, Item 7 MD&A, ...). A `--sample` mode writes
a tiny synthetic filing so the rest of the pipeline runs offline with no network.

Output: data/processed/<ticker>.jsonl — one JSON object per section:
    {"ticker", "cik", "form", "section", "title", "text"}
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests

# SEC requires a real contact in the UA string. Override via --user-agent.
DEFAULT_UA = "sec-rag-analyst/0.1 (research; contact: you@example.com)"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"

# 10-K Item headings we care about (subset that carries the most analyst signal).
ITEM_PATTERN = re.compile(
    r"\bitem\s+(1a|1b|1|2|3|5|7a|7|8)\b[.\s:–-]*", re.IGNORECASE
)
ITEM_TITLES = {
    "1": "Business", "1a": "Risk Factors", "1b": "Unresolved Staff Comments",
    "2": "Properties", "3": "Legal Proceedings", "5": "Market for Equity",
    "7": "Management Discussion & Analysis (MD&A)", "7a": "Market Risk Disclosures",
    "8": "Financial Statements",
}


def _session(ua: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    return s


def resolve_cik(ticker: str, sess: requests.Session) -> str:
    """Map a ticker symbol to a zero-padded 10-digit CIK."""
    data = sess.get(TICKERS_URL, timeout=30).json()
    t = ticker.upper()
    for row in data.values():
        if row["ticker"].upper() == t:
            return f"{int(row['cik_str']):010d}"
    raise ValueError(f"ticker {ticker!r} not found in EDGAR ticker map")


def latest_10k_doc(cik10: str, sess: requests.Session) -> tuple[str, str]:
    """Return (filing_url, accession) for the most recent 10-K."""
    subs = sess.get(SUBMISSIONS_URL.format(cik10=cik10), timeout=30).json()
    recent = subs["filings"]["recent"]
    for form, acc, doc in zip(recent["form"], recent["accessionNumber"], recent["primaryDocument"]):
        if form == "10-K":
            acc_nodash = acc.replace("-", "")
            cik_int = int(cik10)
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"
            return url, acc
    raise ValueError(f"no 10-K found for CIK {cik10}")


def html_to_text(html: str) -> str:
    """Strip tags to plain text (lazy import so offline --sample needs no bs4)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def segment_items(text: str) -> list[dict]:
    """Split a flat 10-K text into Item sections using the heading pattern."""
    matches = list(ITEM_PATTERN.finditer(text))
    sections: list[dict] = []
    for i, m in enumerate(matches):
        num = m.group(1).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body) < 200:  # skip the table-of-contents hits (no real body)
            continue
        sections.append({"section": f"Item {num.upper()}",
                         "title": ITEM_TITLES.get(num, "Other"), "text": body})
    return sections


def ingest_ticker(ticker: str, ua: str, out_dir: str) -> Path:
    sess = _session(ua)
    cik = resolve_cik(ticker, sess)
    time.sleep(0.2)  # be polite to EDGAR
    url, acc = latest_10k_doc(cik, sess)
    time.sleep(0.2)
    html = sess.get(url, timeout=60).text
    sections = segment_items(html_to_text(html))
    if not sections:
        raise RuntimeError("no Item sections parsed — filing layout may be non-standard")
    return _write(ticker, cik, "10-K", sections, out_dir)


def write_sample(out_dir: str) -> Path:
    """Tiny synthetic filing so the pipeline runs with no network/API."""
    sections = [
        {"section": "Item 1A", "title": "Risk Factors",
         "text": ("Our business faces risks from intense competition, supply chain "
                  "disruptions, and foreign currency fluctuations. A significant portion of "
                  "revenue depends on a small number of large customers; the loss of any one "
                  "could materially harm results. Cybersecurity incidents could expose "
                  "customer data and trigger regulatory penalties under GDPR and CCPA.")},
        {"section": "Item 7", "title": "Management Discussion & Analysis (MD&A)",
         "text": ("Total revenue increased 14% year over year to $4.2 billion, driven by "
                  "growth in the cloud services segment, which grew 31%. Gross margin "
                  "expanded 180 basis points to 62% on a favorable product mix. Operating "
                  "expenses rose 9% reflecting investment in research and development.")},
        {"section": "Item 1", "title": "Business",
         "text": ("We design and sell enterprise software across three segments: cloud "
                  "services, on-premise licenses, and professional services. We operate in "
                  "North America, EMEA, and APAC, serving over 10,000 customers.")},
    ]
    return _write("SAMPLE", "0000000000", "10-K", sections, out_dir)


def _write(ticker: str, cik: str, form: str, sections: list[dict], out_dir: str) -> Path:
    out = Path(out_dir) / f"{ticker.upper()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for s in sections:
            f.write(json.dumps({"ticker": ticker.upper(), "cik": cik, "form": form, **s}) + "\n")
    print(f"wrote {len(sections)} sections -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="ingest a 10-K from SEC EDGAR")
    ap.add_argument("--ticker", help="e.g. AAPL, MSFT")
    ap.add_argument("--sample", action="store_true", help="write a synthetic offline filing")
    ap.add_argument("--user-agent", default=DEFAULT_UA, help="SEC requires a real contact")
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    if args.sample:
        write_sample(args.out_dir)
    elif args.ticker:
        ingest_ticker(args.ticker, args.user_agent, args.out_dir)
    else:
        raise SystemExit("pass --ticker SYMBOL or --sample")


if __name__ == "__main__":
    main()
