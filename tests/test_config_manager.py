# tests/test_config_manager.py
#
# Covers OI-20 (closed 2026-08-23) and the override-precedence rule §6.1
# already documents as this project's single most recurring bug family.

import copy

from src.base.config_manager import ConfigManager, LORA_PRESETS, ENVIRONMENT_PROFILES


def _base_config():
    return {"model": {}, "peft": {}, "training": {}, "dataset": {}}


class TestApplyPresetDoesNotLeakMutableState:
    """OI-20: apply_preset() used to assign a preset's own list value
    (e.g. target_modules) directly into the merged config — sharing the
    SAME list object as the module-level LORA_PRESETS dict. Any later
    in-place mutation of the merged config would silently corrupt the
    preset for every future request. Fixed via copy.deepcopy()."""

    def test_mutating_merged_target_modules_does_not_corrupt_the_preset(self):
        original_preset_targets = copy.deepcopy(LORA_PRESETS["llm"]["conservative"]["target_modules"])

        cm = ConfigManager("llm", _base_config())
        cm.apply_preset("conservative")
        merged_targets = cm.merged()["peft"]["target_modules"]

        # Mutate the CALLER's copy in place, the way real downstream code
        # (or a second request) plausibly could.
        merged_targets.append("a_fake_module_that_should_never_appear_in_the_preset")

        assert LORA_PRESETS["llm"]["conservative"]["target_modules"] == original_preset_targets, (
            "Mutating the merged config's target_modules list corrupted the "
            "module-level LORA_PRESETS -- the OI-20 regression."
        )

    def test_two_independent_requests_get_independent_lists(self):
        cm1 = ConfigManager("llm", _base_config())
        cm1.apply_preset("conservative")
        cm2 = ConfigManager("llm", _base_config())
        cm2.apply_preset("conservative")

        assert cm1.merged()["peft"]["target_modules"] is not cm2.merged()["peft"]["target_modules"]


class TestPresetAndEnvironmentOnlyFillGaps:
    """§6.1's central rule: an explicit per-request override always wins --
    apply_preset()/apply_environment() must only fill keys the caller
    didn't already send, never overwrite one that's already there."""

    def test_explicit_lora_r_override_survives_apply_preset(self):
        cm = ConfigManager("llm", _base_config(), overrides={"peft": {"lora_r": 4}})
        cm.apply_preset("conservative")  # conservative's own lora_r is 16
        assert cm.merged()["peft"]["lora_r"] == 4

    def test_missing_key_gets_filled_by_preset(self):
        cm = ConfigManager("llm", _base_config(), overrides={"peft": {"lora_r": 4}})
        cm.apply_preset("conservative")
        # lora_alpha wasn't overridden -- preset should fill it.
        assert cm.merged()["peft"]["lora_alpha"] == LORA_PRESETS["llm"]["conservative"]["lora_alpha"]

    def test_explicit_batch_size_override_survives_apply_environment(self):
        cm = ConfigManager(
            "llm", _base_config(),
            overrides={"training": {"per_device_train_batch_size": 99}},
        )
        cm.apply_environment("local")
        assert cm.merged()["training"]["per_device_train_batch_size"] == 99

    def test_missing_model_id_gets_filled_by_environment(self):
        cm = ConfigManager("llm", _base_config())
        cm.apply_environment("local")
        assert cm.merged()["model"]["model_id"] == ENVIRONMENT_PROFILES["llm"]["local"]["model_id"]

    def test_unknown_preset_raises_keyerror(self):
        cm = ConfigManager("llm", _base_config())
        try:
            cm.apply_preset("definitely_not_a_real_preset")
            assert False, "expected KeyError"
        except KeyError:
            pass

    def test_unknown_environment_raises_keyerror(self):
        cm = ConfigManager("llm", _base_config())
        try:
            cm.apply_environment("definitely_not_a_real_environment")
            assert False, "expected KeyError"
        except KeyError:
            pass


class TestOI22DeadMaxSamplesKeyStaysGone:
    """OI-22, closed: confirmed apply_environment() never writes
    dataset.max_samples -- every ENVIRONMENT_PROFILES entry had it removed.
    A regression here (someone re-adding it) would silently resurrect a
    dead, misleading UI-facing key."""

    def test_apply_environment_never_touches_dataset_key(self):
        cm = ConfigManager("llm", _base_config())
        cm.apply_environment("local")
        assert "max_samples" not in cm.merged().get("dataset", {})

    def test_no_environment_profile_defines_max_samples(self):
        for pipeline_type, profiles in ENVIRONMENT_PROFILES.items():
            for env_name, profile in profiles.items():
                # tts profiles are nested by architecture -- check one level deeper
                if pipeline_type == "tts" and "max_samples" not in profile:
                    for arch_profile in profile.values() if isinstance(profile, dict) else []:
                        if isinstance(arch_profile, dict):
                            assert "max_samples" not in arch_profile
                    continue
                assert "max_samples" not in profile, f"{pipeline_type}/{env_name} still has max_samples"
