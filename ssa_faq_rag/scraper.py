"""
Scraper for the SSA (Social Security Administration) FAQ pages.

Fetches the index of all FAQ questions from https://www.ssa.gov/faqs/en/questions/
and then scrapes each individual FAQ page to extract the question and answer text.
Results are cached locally as JSON to avoid repeated HTTP requests.
"""

import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

FAQ_INDEX_URL = "https://www.ssa.gov/faqs/en/questions/"
CACHE_FILE = Path("ssa_faq_cache.json")
REQUEST_DELAY = 0.5  # seconds between requests — be polite to the server
REQUEST_TIMEOUT = 20  # seconds per request


def _get(url: str) -> requests.Response:
    """Perform a GET request with a standard User-Agent header."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; SSA-FAQ-RAG-Bot/1.0; "
            "+https://github.com/vairavarajramasamy/app_review)"
        )
    }
    return requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)


def get_all_faq_links() -> list[dict]:
    """
    Parse the SSA FAQ index page and return a list of dicts with
    {"question": <text>, "url": <absolute url>}.
    """
    response = _get(FAQ_INDEX_URL)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    seen_urls: set[str] = set()
    links: list[dict] = []

    for a_tag in soup.find_all("a", href=True):
        href: str = a_tag["href"]
        if "/faqs/en/questions/KA-" not in href:
            continue

        full_url = href if href.startswith("http") else f"https://www.ssa.gov{href}"
        if full_url in seen_urls:
            continue

        question = a_tag.get_text(separator=" ", strip=True)
        if not question:
            continue

        seen_urls.add(full_url)
        links.append({"question": question, "url": full_url})

    return links


def _extract_answer(soup: BeautifulSoup) -> str:
    """
    Extract the answer body from an individual FAQ page.

    The SSA FAQ pages follow a consistent pattern:
      <main> or <article>  →  <h1> title  →  date paragraph  →  answer paragraphs
    We grab every paragraph / list / heading that comes *after* the date line
    and *before* the social-media footer.
    """
    # Locate the main content region
    main_tag = soup.find("main") or soup.find("article") or soup.body
    if main_tag is None:
        return ""

    # Collect text blocks from the main content area, skipping nav/footer noise
    content_parts: list[str] = []
    collecting = False  # start collecting after we pass the date line

    for tag in main_tag.descendants:
        # Only look at direct block-level elements to avoid duplicates
        if tag.name not in ("p", "li", "h2", "h3", "h4"):
            continue

        text = tag.get_text(separator=" ", strip=True)
        if not text:
            continue

        # The date line on SSA pages typically starts with a month name
        if not collecting:
            months = (
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            )
            if any(text.startswith(m) for m in months):
                collecting = True
            continue  # skip title / nav items before the date

        # Stop at the social-media / footer section
        footer_signals = (
            "Social Security on Facebook",
            "Social Security Administration",
            "SSA.gov An official",
            "Looking for U.S. government",
            "About SSA",
        )
        if any(sig in text for sig in footer_signals):
            break

        content_parts.append(text)

    answer = " ".join(content_parts).strip()

    # Fallback: if the heuristic above yields nothing, grab all <p> text from main
    if not answer:
        answer = " ".join(
            p.get_text(separator=" ", strip=True)
            for p in main_tag.find_all("p")
        )

    return answer[:4000]  # cap length to stay within token limits


def scrape_faq_page(url: str) -> tuple[str, str]:
    """
    Fetch a single FAQ page and return (question_title, answer_text).
    Returns ("", "") on failure.
    """
    try:
        response = _get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Question title is always in the <h1>
        h1 = soup.find("h1")
        question = h1.get_text(strip=True) if h1 else ""

        answer = _extract_answer(soup)
        return question, answer

    except requests.RequestException as exc:
        print(f"    [WARN] Could not fetch {url}: {exc}")
        return "", ""


def build_faq_corpus(
    cache_file: Path = CACHE_FILE,
    delay: float = REQUEST_DELAY,
) -> list[dict]:
    """
    Build (or load from cache) the full SSA FAQ corpus.

    Each entry in the returned list has:
        {
            "question": str,   # question title
            "answer":   str,   # answer body
            "url":      str,   # source URL
        }
    """
    if cache_file.exists():
        print(f"Loading cached FAQ data from '{cache_file}' ...")
        with open(cache_file, encoding="utf-8") as fh:
            corpus = json.load(fh)
        print(f"  Loaded {len(corpus)} FAQ entries from cache.")
        return corpus

    print("Fetching FAQ link index from SSA website ...")
    links = get_all_faq_links()
    print(f"  Found {len(links)} FAQ entries — scraping individual pages ...")

    corpus: list[dict] = []
    for i, item in enumerate(links, 1):
        print(f"  [{i:>3}/{len(links)}] {item['question'][:70]} ...")
        q_title, answer = scrape_faq_page(item["url"])

        # Use the link-text question if the scraped h1 is blank
        corpus.append(
            {
                "question": q_title or item["question"],
                "answer": answer,
                "url": item["url"],
            }
        )
        time.sleep(delay)

    # Persist to disk
    with open(cache_file, "w", encoding="utf-8") as fh:
        json.dump(corpus, fh, indent=2, ensure_ascii=False)

    print(f"Saved {len(corpus)} FAQ entries to '{cache_file}'.")
    return corpus
