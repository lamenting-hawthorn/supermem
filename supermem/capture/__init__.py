"""Capture system — records observations, manages sessions, compresses memory."""

from supermem.capture.session import SessionManager
from supermem.capture.observation import ObservationCapture
from supermem.capture.timeline import TimelineQuery
from supermem.capture.compressor import MemoryCompressor
from supermem.capture.fact_extractor import ExtractedFact, FactExtractor

__all__ = [
    "SessionManager",
    "ObservationCapture",
    "TimelineQuery",
    "MemoryCompressor",
    "ExtractedFact",
    "FactExtractor",
]
