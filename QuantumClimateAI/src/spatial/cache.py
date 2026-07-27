import os
import hashlib
from typing import Dict, Any, Optional
import rasterio
from src.utils.logger import get_logger

logger = get_logger(__name__)

class SpatialCache:
    """
    In-memory caching mechanism for frequently accessed spatial datasets to prevent 
    redundant heavy I/O operations (like reloading the same global GeoTIFF).
    """
    def __init__(self, capacity: int = 5):
        self.capacity = capacity
        self.cache: Dict[str, Any] = {}
        
    def _generate_key(self, filepath: str) -> str:
        return hashlib.md5(filepath.encode()).hexdigest()
        
    def get(self, filepath: str) -> Optional[Any]:
        key = self._generate_key(filepath)
        if key in self.cache:
            logger.debug(f"Cache HIT for {filepath}")
            return self.cache[key]
        logger.debug(f"Cache MISS for {filepath}")
        return None
        
    def set(self, filepath: str, dataset: Any):
        if len(self.cache) >= self.capacity:
            # Simple FIFO eviction if over capacity
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            logger.debug("Spatial cache capacity reached. Evicted oldest entry.")
            
        key = self._generate_key(filepath)
        self.cache[key] = dataset
        logger.debug(f"Cached {filepath}")
        
    def clear(self):
        self.cache.clear()
        logger.info("Spatial cache cleared.")
