"""
Searcher agent: find suppliers by category and region.
Python 3.11.2 compatible.
"""

from typing import Any, Optional

from tools.db import search_suppliers as db_search


def run(
    category: Optional[str] = None,
    region: Optional[str] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    Return list of suppliers with keys: supplier_id, name, category, region, profile.
    """
    return db_search(category=category, region=region, limit=limit)
