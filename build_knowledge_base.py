
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "knowledge" / "articles.json"

SITE = "https://www.investor.gov"
TARGET = 3
MAX_CANDIDATES = 5

USER_AGENT = "FinnieCapstoneResearch/1.0"
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

# Sources for discovering educational article links
DISCOVERY_PAGES = [
    SITE + "/site-map",
    SITE + "/introduction-investing",
    SITE + "/introduction-investing/investing-basics",
    SITE + "/introduction-investing/getting-started",
    SITE + "/info-sheets",
]

ALLOWED_PATHS = (
    "/introduction-investing/",
    "/additional-resources/",
)


def clean_url(url):
    parts = urlsplit(urljoin(SITE, url))

    if parts.scheme != "https":
        return None

    if parts.hostname != "www.investor.gov":
        return None

    path = parts.path.rstrip("/")

    if not path.startswith(ALLOWED_PATHS):
        return None

    if path.lower().endswith(
        (".pdf", ".jpg", ".png", ".zip", ".xml")
    ):
        return None

    return urlunsplit((
        "https", "www.investor.gov", path, "", ""
    ))


def fetch(url):
    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()

        if "text/html" not in response.headers.get(
            "Content-Type", ""
        ):
            return None

        time.sleep(0.3)
        return BeautifulSoup(
            response.text, "html.parser"
        )

    except requests.RequestException as exc:
        print(f"Skipped {url}: {exc}")
        return None


def discover_urls():
    urls = set()

    # A few verified educational pages
    seeds = [
        "/introduction-investing",
        "/introduction-investing/investing-basics/investment-products",
        "/introduction-investing/investing-basics/investment-products/stocks",
        "/introduction-investing/getting-started/asset-allocation",
        "/introduction-investing/getting-started/investing-your-own",
        "/introduction-investing/getting-started/five-questions-ask-you-invest",
        "/introduction-investing/investing-basics/save-and-invest/learn-about-investment-options",
    ]

    for path in seeds:
        url = clean_url(path)
        if url:
            urls.add(url)

    for page_url in DISCOVERY_PAGES:
        soup = fetch(page_url)

        if soup is None:
            continue

        for link in soup.select("a[href]"):
            url = clean_url(link.get("href"))

            if url:
                urls.add(url)

    return sorted(urls)


def extract_article(url):
    soup = fetch(url)

    if soup is None:
        return None

    heading = soup.find("h1")
    if not heading:
        return None

    title = heading.get_text(" ", strip=True)

    # Prefer article body, rather than navigation.
    body = (
        soup.select_one(".field--name-body")
        or soup.select_one("article")
        or soup.select_one("main")
    )

    if not body:
        return None

    for unwanted in body.select(
        "script, style, nav, footer, aside, form, "
        ".breadcrumb, .share, .social-share"
    ):
        unwanted.decompose()

    paragraphs = []

    for element in body.select("p, li"):
        text = element.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text)

        if len(text.split()) >= 7:
            paragraphs.append(text)

    # Remove duplicate paragraphs
    paragraphs = list(dict.fromkeys(paragraphs))
    content = "\n".join(paragraphs)

    # Reject empty/short pages and navigation pages
    if len(content.split()) < 90:
        return None

    return {
        "title": title,
        "source": "SEC Investor.gov",
        "url": url,
        "content": content
    }


def build_knowledge_base():
    OUTPUT.parent.mkdir(exist_ok=True)

    candidates = discover_urls()

    print(f"Discovered {len(candidates)} candidate URLs")

    print("First 5 candidate URLs:")
    for url in candidates[:5]:
        print(" ", url)

    if not candidates:
        raise RuntimeError("No candidate URLs discovered.")

    robots = RobotFileParser()
    robots.set_url(SITE + "/robots.txt")

    try:
        robots.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not check site crawling permissions."
        ) from exc

    articles = []
    content_seen = set()

    for url in candidates[:MAX_CANDIDATES]:
        if len(articles) >= TARGET:
            break

        if not robots.can_fetch(USER_AGENT, url):
            print(f"ROBOTS BLOCKED: {url}")
            continue

        print(f"FETCHING: {url}")

        article = extract_article(url)

        if article is None:
            print(f"EXTRACTION FAILED: {url}")
            continue

        # Avoid identical pages under different URLs
        signature = re.sub(
            r"\s+", " ", article["content"]
        ).strip().lower()

        if signature in content_seen:
            continue

        content_seen.add(signature)
        articles.append(article)

        print(
            f"[{len(articles)}/{TARGET}] "
            f"{article['title']}"
        )

    if not articles:
        raise RuntimeError(
            "No articles could be retrieved. "
            "Existing articles.json was not changed."
        )

    OUTPUT.write_text(
        json.dumps(
            articles,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nSaved {len(articles)} distinct articles.")

    if len(articles) < TARGET:
        print(
            "Below the 50-article target. "
            "Review skipped pages and add more "
            "verified source URLs before submission."
        )


if __name__ == "__main__":
    build_knowledge_base()
