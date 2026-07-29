# src/trainers/tts_trainer.py
#
# ⚠️ PLACEHOLDER — l'entraînement TTS N'EST PAS IMPLÉMENTÉ (CLAUDE.md Phase 5).
#
# ZÉRO dépendance TTS n'est importée ici — ni au niveau module, ni différée
# dans une méthode, ni dans un try/except. C'est volontaire:
#   - la librairie Coqui `TTS` n'est pas installée dans cet environnement;
#   - même un import différé garde une référence statique que le linter
#     (Pylance/VS Code) signale en "Import TTS.api could not be resolved";
#   - et surtout: la décision d'architecture Coqui-TTS vs
#     transformers.VitsModel n'est PAS tranchée (Phase 5), donc écrire un
#     import Coqui ici pré-engagerait ce choix.
# Le seul import restant est BaseTrainer, sans lequel la classe ne peut pas
# exister. Résultat: ce fichier s'importe proprement partout, sans installer
# quoi que ce soit.
#
# --- Pourquoi ces méthodes LÈVENT au lieu de ne rien faire -------------------
# Avant le 2026-07-28, cette classe faisait semblant de réussir. TrainingRunner
# exécutait:
#     load_model()  -> import Coqui échoue -> self.model = None, AUCUNE exception
#     train()       -> imprimait 2 lignes, retournait None (aucun Trainer HF,
#                      donc TrainingProgressCallback n'était JAMAIS appelé)
#     save_model()  -> imprimait "💾 saved", n'écrivait rien
#   -> _write_result_file(STATUS_COMPLETED) + statut "completed"
# L'UI affichait donc "Training complete." en ~2 secondes, 0 step, courbes
# vides — et laissait sur disque un training_result.json marqué "completed"
# pour un run qui n'avait rien entraîné. C'est le pire mode d'échec possible
# ici: la Phase 4 (Benchmarking) lira ce fichier et traitera ce faux résultat
# comme un vrai. Échouer bruyamment est la seule option correcte tant que
# l'implémentation réelle n'existe pas.
#
# --- Ce que la Phase 5 devra faire (DEUX chantiers, pas un) ------------------
# 1. TRAINER: trancher Coqui-TTS vs transformers.VitsModel pour
#    facebook/mms-tts-ara (le model_id réel dans tts_config.yaml). L'ancien
#    code chargeait "tts_models/en/ljspeech/glow-tts" — un modèle ANGLAIS
#    codé en dur, qui ignorait config['model']['model_id'] et n'était pas
#    compatible peft/LoRA. Le vrai train() devra construire un Trainer HF et
#    lui passer `callbacks=getattr(self, "callbacks", None) or None`
#    (comme llm_trainer.py / stt_trainer.py), sinon le streaming SSE de la
#    Phase 3 restera muet pour TTS.
# 2. GOLD LAYER: tts_pipeline.gold() fait `dataset.map(normalize)` SANS
#    remove_columns et ne produit que `tts_normalized_text` (+ l'audio et le
#    texte d'origine). Il n'y a NI texte tokenisé (input_ids) NI cible
#    mel/waveform — à comparer à stt_pipeline.gold(), qui sort exactement
#    input_features + labels. Le Gold TTS n'est donc pas entraînable tel quel:
#    il faudra y ajouter une vraie étape d'extraction de features.

from src.base.base_trainer import BaseTrainer


class TTSTrainer(BaseTrainer):
    """
    Placeholder TTS — hérite de BaseTrainer pour satisfaire l'ABC et rester
    découvrable par resolve_trainer_class(), mais chaque méthode du cycle de
    vie lève NotImplementedError. Voir l'en-tête du fichier pour le détail.
    """

    _PHASE5_NOTE = (
        "L'entraînement TTS n'est pas implémenté (CLAUDE.md Phase 5 — décision "
        "Coqui-TTS vs transformers.VitsModel pour facebook/mms-tts-ara non tranchée, "
        "et le Gold layer TTS n'est pas encore entraînable: pas d'input_ids ni de "
        "cible mel/waveform). Utilise les pipelines LLM ou STT en attendant."
    )

    def load_model(self):
        raise NotImplementedError(f"TTSTrainer.load_model(): {self._PHASE5_NOTE}")

    def train(self, train_dataset, eval_dataset):
        """
        NON IMPLÉMENTÉ — volontairement bruyant.

        Ne PAS remplacer ce raise par un no-op: c'est exactement ce qui
        produisait un faux "completed" (voir l'en-tête du fichier).
        """
        raise NotImplementedError(f"TTSTrainer.train(): {self._PHASE5_NOTE}")

    def save_model(self, output_path):
        raise NotImplementedError(
            f"TTSTrainer.save_model(): rien n'a été écrit dans {output_path}. "
            f"{self._PHASE5_NOTE}"
        )

    def inference(self, input_data):
        """
        Levait auparavant un wav silencieux en base64 en fallback. Retiré:
        aucun appelant n'existe aujourd'hui (vérifié dans app.py et
        training_runner.py), et rendre un audio vide "valide" est la même
        classe de faux succès que celle corrigée dans train().
        BaseTrainer.inference() lève déjà NotImplementedError par défaut —
        on override juste pour donner un message explicite.
        """
        raise NotImplementedError(f"TTSTrainer.inference(): {self._PHASE5_NOTE}")