"""
Language detection utilities for the Local RAG Document Assistant.
Detects the language of input text to apply appropriate processing:
- Embedding model selection
- Reranker toggle (disable for unsupported languages)
- Chunking separator selection
"""

try:
    from langdetect import DetectorFactory, detect

    HAS_LANGDETECT = True
    # Set seed for deterministic detection
    DetectorFactory.seed = 0
except ImportError:
    HAS_LANGDETECT = False


# Map langdetect codes to our internal language tags
LANGUAGE_MAP = {
    "ne": "ne",  # Nepali
    "en": "en",  # English
    "hi": "hi",  # Hindi (shares Devanagari script)
    "mr": "mr",  # Marathi (shares Devanagari script)
    "sa": "sa",  # Sanskrit (shares Devanagari script)
    "bn": "bn",  # Bengali
    "gu": "gu",  # Gujarati
    "or": "or",  # Odia
}

# Languages that use Devanagari script
DEVANAGARI_LANGUAGES = {"ne", "hi", "mr", "sa"}


def detect_language(text: str) -> str:
    """
    Detect the language of the input text.

    Returns a language code (e.g., 'en', 'ne', 'hi', 'sa') or 'en' as fallback.
    """
    if not text or not text.strip():
        return "en"

    if not HAS_LANGDETECT:
        # Fallback: check for Devanagari script characters
        devanagari_chars = sum(1 for c in text if "\u0900" <= c <= "\u097f")
        if devanagari_chars > len(text) * 0.3:
            return "ne"  # Assume Nepali if mostly Devanagari
        return "en"

    try:
        lang = detect(text)
        return LANGUAGE_MAP.get(lang, "en")
    except Exception:  # noqa: BLE001
        # Fallback: check for Devanagari script characters
        devanagari_chars = sum(1 for c in text if "\u0900" <= c <= "\u097f")
        if devanagari_chars > len(text) * 0.3:
            return "ne"
        return "en"


def is_devanagari_language(lang_code: str) -> bool:
    """Check if a language code uses the Devanagari script."""
    return lang_code in DEVANAGARI_LANGUAGES


def get_chunk_separators(lang_code: str = "en") -> list:
    """Get appropriate text chunk separators for a language."""
    if is_devanagari_language(lang_code):
        return [
            "\n\n",
            "\n",
            "।",
            "। ",
            "॥",
            "॥ ",
            "।",
            "॥",
            " ",
            "",
        ]
    return [
        "\n\n",
        "\n",
        ". ",
        ". ",
        "! ",
        "? ",
        ".",
        "!",
        "?",
        " ",
        "",
    ]


def should_use_reranker(lang_code: str) -> bool:
    """Check if reranking should be used for a language.

    The cross-encoder reranker models are primarily English-trained.
    For non-English languages, skipping reranking may give better results.
    """
    # The multilingual reranker (mmarco-mMiniLMv2-L12-H384-v1) supports
    # many languages including Nepali, Hindi, etc.
    # But for best results, we can skip reranking for languages
    # where the reranker may not perform well.
    return True  # mmarco-mMiniLMv2-L12-H384-v1 supports Nepali
