"""Bounded Embedding Cache for ResearchGraph AI.
Provides thread-safe, bounded LRU caching of document and passage embedding vectors:
1. Keys incorporate:
   - Canonical model name (e.g., 'BAAI/bge-small-en-v1.5')
   - Model version (e.g., '1.5.0')
   - Stable chunk ID (e.g., 'chunk:paper_id:passage_id:hash')
   - Content hash (SHA-256 prefix of normalized text)
2. Incompatible model versions never mix or collide.
3. Content edits automatically invalidate stale entries via content hash changes.
4. Document-level invalidation (`invalidate_document`) for uploaded paper replacement.
5. Zero sensitive text or secret logging (only chunk IDs and hash digests are tracked).
6. Bounded in-memory footprint (default max 10,000 entries, ~15 MB RAM maximum).
"""

import collections
import hashlib
import logging
import threading
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Thread-safe, bounded LRU cache for embedding vectors."""

    def __init__(self, max_entries: int = 10000):
        self.max_entries = max(1, max_entries)
        self._lock = threading.RLock()
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

    @staticmethod
    def compute_content_hash(text: str) -> str:
        """Compute SHA-256 digest prefix of normalized text."""
        normalized = " ".join(text.strip().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def build_cache_key(
        cls,
        model_name: str,
        model_version: str,
        chunk_id: str,
        text: str
    ) -> str:
        """Construct isolated cache key containing model, version, chunk_id, and content hash."""
        c_hash = cls.compute_content_hash(text)
        clean_model = model_name.strip().lower().replace("/", "_")
        clean_version = model_version.strip().lower()
        return f"{clean_model}::{clean_version}::{chunk_id}::{c_hash}"

    def get(
        self,
        model_name: str,
        model_version: str,
        chunk_id: str,
        text: str
    ) -> Optional[List[float]]:
        """Retrieve cached embedding vector. Returns None on cache miss."""
        key = self.build_cache_key(model_name, model_version, chunk_id, text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            self._misses += 1
            return None

    def put(
        self,
        model_name: str,
        model_version: str,
        chunk_id: str,
        text: str,
        vector: List[float]
    ) -> None:
        """Store embedding vector in cache with LRU eviction."""
        if not vector or not isinstance(vector, list):
            return
        key = self.build_cache_key(model_name, model_version, chunk_id, text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = vector
            else:
                if len(self._cache) >= self.max_entries:
                    self._cache.popitem(last=False)
                    self._evictions += 1
                self._cache[key] = vector

    def get_batch(
        self,
        model_name: str,
        model_version: str,
        items: List[Tuple[str, str]]  # List of (chunk_id, text)
    ) -> Tuple[Dict[int, List[float]], List[Tuple[int, str, str]]]:
        """Look up batch of items. Returns:
        - hits: Dict mapping original index -> cached vector
        - misses: List of (original index, chunk_id, text) requiring computation
        """
        hits = {}
        misses = []
        with self._lock:
            for idx, (chunk_id, text) in enumerate(items):
                key = self.build_cache_key(model_name, model_version, chunk_id, text)
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self._hits += 1
                    hits[idx] = self._cache[key]
                else:
                    self._misses += 1
                    misses.append((idx, chunk_id, text))
        return hits, misses

    def put_batch(
        self,
        model_name: str,
        model_version: str,
        items: List[Tuple[str, str, List[float]]]  # List of (chunk_id, text, vector)
    ) -> None:
        """Store batch of newly computed vectors."""
        with self._lock:
            for chunk_id, text, vector in items:
                if not vector:
                    continue
                key = self.build_cache_key(model_name, model_version, chunk_id, text)
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self._cache[key] = vector
                else:
                    if len(self._cache) >= self.max_entries:
                        self._cache.popitem(last=False)
                        self._evictions += 1
                    self._cache[key] = vector

    def invalidate_document(self, paper_id: str) -> int:
        """Purge all cached embeddings belonging to paper_id."""
        removed = 0
        search_token = f":{paper_id}:"
        with self._lock:
            keys_to_remove = [k for k in self._cache if search_token in k]
            for k in keys_to_remove:
                del self._cache[k]
                removed += 1
        return removed

    def invalidate_model(self, model_name: str) -> int:
        """Purge all cached embeddings for a specific model."""
        clean_model = model_name.strip().lower().replace("/", "_")
        prefix = f"{clean_model}::"
        removed = 0
        with self._lock:
            keys_to_remove = [k for k in self._cache if k.startswith(prefix)]
            for k in keys_to_remove:
                del self._cache[k]
                removed += 1
        return removed

    def clear(self) -> None:
        """Clear all cached entries and reset metrics."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def get_stats(self) -> Dict[str, Any]:
        """Return cache health metrics."""
        with self._lock:
            total_lookups = self._hits + self._misses
            hit_rate = (self._hits / total_lookups) if total_lookups > 0 else 0.0
            return {
                "size": len(self._cache),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": round(hit_rate, 4),
            }


# Singleton global cache instance
_GLOBAL_EMBEDDING_CACHE: Optional[EmbeddingCache] = None
_CACHE_LOCK = threading.Lock()


def get_embedding_cache() -> EmbeddingCache:
    """Return shared global EmbeddingCache instance."""
    global _GLOBAL_EMBEDDING_CACHE
    if _GLOBAL_EMBEDDING_CACHE is None:
        with _CACHE_LOCK:
            if _GLOBAL_EMBEDDING_CACHE is None:
                _GLOBAL_EMBEDDING_CACHE = EmbeddingCache()
    return _GLOBAL_EMBEDDING_CACHE
