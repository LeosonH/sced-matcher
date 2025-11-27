"""SCED Matcher: match K-12 course names and descriptions to NCES SCED codes."""

from .catalog import SCED_VERSION, Catalog, Course, load_catalog, normalize_code
from .matcher import DEFAULT_MODEL, SCEDMatch, SCEDMatcher
from .providers import AnthropicProvider, GeminiProvider, OpenAIProvider, RefusalError, get_provider

__version__ = "0.3.0"
__author__ = "Leoson Hoay"

__all__ = [
    "AnthropicProvider",
    "DEFAULT_MODEL",
    "GeminiProvider",
    "OpenAIProvider",
    "RefusalError",
    "get_provider",
    "SCED_VERSION",
    "Catalog",
    "Course",
    "SCEDMatch",
    "SCEDMatcher",
    "load_catalog",
    "normalize_code",
]
