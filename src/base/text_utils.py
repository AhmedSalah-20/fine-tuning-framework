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
def _is_empty_value(value) -> bool:
    """Un seul point de vérité pour "vide": None, chaîne vide/whitespace-only,
    ou séquence/mapping vide. Un dict audio réel ({"array":..., "sampling_rate":...})
    a toujours >=2 clés, donc n'est JAMAIS considéré vide ici — cette fonction
    n'a pas besoin de connaître la forme des colonnes audio pour être correcte."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def find_empty_columns(dataset, protected_columns=()):
    """
    Renvoie la liste des colonnes de `dataset` où CHAQUE valeur est vide
    (voir _is_empty_value). Deux garde-fous délibérés:

    1. `protected_columns` ne sont JAMAIS retournées, même si elles sont
       vides. Sert à protéger les colonnes ESSENTIELLES du pipeline appelant
       (texte/audio) — si une colonne essentielle est réellement vide partout,
       c'est un problème de données qui doit échouer bruyamment via le
       filtrage ligne-par-ligne déjà en place (ex: le compteur "empty"/
       "empty_text" existant), pas une colonne qui disparaît en silence et
       fait planter gold() plus loin avec un KeyError confus.
    2. Datasets streaming (IterableDataset — pas de longueur connue, pas de
       .column_names garanti) sont ignorés: retourne [] plutôt que de
       consommer tout le stream pour répondre à une question de taille O(n).

    Ne charge JAMAIS une colonne audio en mémoire si elle est dans
    `protected_columns` — c'est aussi une protection mémoire, pas seulement
    une protection de schéma: sur le corpus STT complet (Kaggle, §2), tirer
    une colonne audio entière en liste Python serait des gigaoctets de
    tableaux numpy, pour une question dont la réponse est de toute façon
    "non, jamais vide en pratique".
    """
    if not hasattr(dataset, "column_names"):
        return []

    empty_cols = []
    for col in dataset.column_names:
        if col in protected_columns:
            continue
        try:
            values = dataset[col]
        except Exception:
            continue  # colonne illisible/type exotique — pas notre rôle de deviner
        if len(values) == 0:
            continue  # dataset vide — rien à décider ici
        if all(_is_empty_value(v) for v in values):
            empty_cols.append(col)
    return empty_cols


def extend_tokenizer_for_arabic(tokenizer):
    """
    Ajoute le bloc Unicode arabe (0x0600-0x06FF, 256 points de code) au
    vocabulaire d'un tokenizer. DOIT être appelée avec exactement la même
    entrée, dans le même ordre, partout où un tokenizer SpeechT5 est
    construit — les input_ids du Gold layer (tts_pipeline.py::
    _gold_speecht5) et la matrice d'embedding redimensionnée du trainer
    (speecht5_trainer.py::load_model) doivent s'accorder sur les mêmes ids
    pour les mêmes caractères, sinon l'entraînement se corrompt en silence
    au lieu de planter. Extraite ici pour que cette garantie soit
    structurelle (une seule fonction, un seul endroit à changer) plutôt que
    deux copies qu'il faut se rappeler de garder synchronisées (§9).

    Retourne le nombre de tokens réellement ajoutés (0 si déjà présents —
    tokenizer.add_tokens() est un no-op sur des tokens déjà dans le
    vocabulaire).
    """
    arabic_chars = [chr(c) for c in range(0x0600, 0x0700)]
    return tokenizer.add_tokens(arabic_chars)