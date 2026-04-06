import os
from pathlib import Path

from dotenv import load_dotenv
from paper_sources import PAPER_SOURCES
from firecrawl import Firecrawl

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "source_data"


def ensure_source_dir() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)


def build_markdown_document(title: str, url: str, scraped_markdown: str) -> str:
    return f"""# {title}

Source URL: {url}
Fetched with: Firecrawl

{scraped_markdown.strip()}"""


def fetch_paper_markdown(url: str) -> str:
    FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
    client = Firecrawl(api_key=FIRECRAWL_API_KEY)
    result = client.scrape(
        url,
        formats=["markdown"],
        only_main_content=True,
    )

    markdown = None
    if isinstance(result, dict):
        markdown = result.get("markdown")
    else:
        markdown = getattr(result, "markdown", None)
        if markdown is None and hasattr(result, "data"):
            data = getattr(result, "data")
            if isinstance(data, dict):
                markdown = data.get("markdown")

    if not markdown:
        raise RuntimeError(f"Firecrawl returned no markdown for {url}")

    return markdown


def crawl_papers() -> None:
    ensure_source_dir()
    for path in SOURCE_DIR.glob("*.md"):
        path.unlink()

    print("--- Start: Firecrawl paper ingestion ---")
    for paper in PAPER_SOURCES:
        print(f"Fetching: {paper['title']}")
        markdown = fetch_paper_markdown(paper["url"])
        output_path = SOURCE_DIR / f"{paper['slug']}.md"
        output_path.write_text(
            build_markdown_document(
                title=paper["title"],
                url=paper["url"],
                scraped_markdown=markdown,
            ),
            encoding="utf-8",
        )
        print(f"Saved: {output_path}")
    print("--- End: Firecrawl paper ingestion complete ---")


def main() -> None:
    load_dotenv()
    crawl_papers()


if __name__ == "__main__":
    main()
