"""
src/base/text_utils.py

Utilitaires texte partagés entre LLM / STT / TTS.

- fix_encoding() — Point 4: corrige le mojibake (texte mal encodé, ex: "Ã©"
  au lieu de "é", ou "Ø¹Ù†ÙˆØ§Ù†" au lieu de texte arabe correct) via `ftfy`.
  ftfy est conçu pour être un no-op sur du texte déjà correct, donc sûr à
  appliquer partout par défaut.
- normalize_whitespace() — Point 5: espaces multiples/tabs -> un seul espace,
  pas d'espace juste avant la ponctuation. NE TOUCHE PAS à la ponctuation
  elle-même — contrairement à STT (remove_punctuation), TTS a besoin de la
  ponctuation pour la prosodie (pauses, intonation).
"""
import re

try:
    import ftfy
    _FTFY_AVAILABLE = True
except ImportError:
    _FTFY_AVAILABLE = False

_warned = {"ftfy_missing": False}

_WHITESPACE_RE = re.compile(r'\s+')
_SPACE_BEFORE_PUNCT_RE = re.compile(r'\s+([.,!?;:؟،؛])')


def fix_encoding(text: str) -> str:
    """
    Corrige le mojibake via ftfy.fix_text(). Si `ftfy` n'est pas installé
    (pip install ftfy), retourne le texte tel quel et affiche UN SEUL
    avertissement pour tout le run (pas à chaque ligne).
    """
    if not isinstance(text, str) or not text:
        return text
    if not _FTFY_AVAILABLE:
        if not _warned["ftfy_missing"]:
            print("⚠️ 'ftfy' not installed — skipping encoding recovery. Run: pip install ftfy")
            _warned["ftfy_missing"] = True
        return text
    return ftfy.fix_text(text)


def normalize_whitespace(text: str) -> str:
    """
    Normalise les espaces sans toucher à la ponctuation. Exemple:
    "salut   ,  ça  va ?" -> "salut, ça va ?"
    """
    if not isinstance(text, str) or not text:
        return text
    text = _WHITESPACE_RE.sub(' ', text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r'\1', text)
    return text.strip()