
from urllib.parse import urlsplit

from rag_tools import (
    load_articles,
    search_knowledge
)


def test_knowledge_base_size():
    articles = load_articles()

    assert 50 <= len(articles) <= 100


def test_unique_article_urls():
    articles = load_articles()

    urls = [article["url"] for article in articles]

    assert len(urls) == len(set(urls))


def test_knowledge_metadata():
    articles = load_articles()

    required = {"title", "source", "url", "content"}

    for article in articles:
        assert required.issubset(article.keys())

        for key in required:
            assert isinstance(article[key], str)
            assert article[key].strip()

        parsed = urlsplit(article["url"])
        assert parsed.scheme == "https"
        assert parsed.hostname


def test_faiss_retrieval():
    results = search_knowledge(
        "What is asset allocation?",
        top_k=3
    )

    assert len(results) >= 1

    for result in results:
        assert "title" in result
        assert "content" in result
        assert "url" in result
        assert "similarity" in result
