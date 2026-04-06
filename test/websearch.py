import os
import sys

from dotenv import load_dotenv
from tavily import TavilyClient

DEFAULT_QUERY = "What are the latest advancements in AI research?"
MAX_RESULTS = 3


def web_search(query: str) -> None:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set.")

    client = TavilyClient(api_key=api_key)
    search_results = client.search(query=query, max_results=MAX_RESULTS)
    results = search_results.get("results", [])

    print(f"Query: {query}")
    print(f"Results: {len(results)}\n")

    for index, item in enumerate(results, start=1):
        content = item.get("content") or item.get("snippet") or "(no content returned)"
        print(f"[{index}] {item.get('title', '(untitled)')}")
        print(f"URL: {item.get('url', '(no url)')}")
        print(f"Content: {content}\n")


def main() -> None:
    load_dotenv()
    query = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUERY
    web_search(query)


if __name__ == "__main__":
    main()
