"""
AnotherSelf_Rag - Modular RAG Library

Author: Another Self
"""

__version__ = "0.1.0"

from .loaders import (
    # PDF Loader
    AnotherPDFLoader,
    PageResult,
    load_pdf,
    # Structure Loader (PP-Structure)
    AnotherStructureLoader,
    StructuredPage,
    LayoutElement,
    RecoveredDocument,
    load_structure,
    # Visual PDF Loader
    VisualPDFLoader,
    VisualPageResult,
    VisualPDFResult,
    create_searchable_pdf,
)

from .retriever import (
    # Web Crawler & Scraper
    AsyncCrawlScraper,
    CrawlConfig,
    ScrapeRule,
    PageData,
    DataSaver,
    quick_scrape,
)

__all__ = [
    # PDF Loader
    "AnotherPDFLoader",
    "PageResult",
    "load_pdf",
    # Structure Loader (PP-Structure)
    "AnotherStructureLoader",
    "StructuredPage",
    "LayoutElement",
    "RecoveredDocument",
    "load_structure",
    # Visual PDF Loader
    "VisualPDFLoader",
    "VisualPageResult",
    "VisualPDFResult",
    "create_searchable_pdf",
    # Web Crawler & Scraper
    "AsyncCrawlScraper",
    "CrawlConfig",
    "ScrapeRule",
    "PageData",
    "DataSaver",
    "quick_scrape",
]
