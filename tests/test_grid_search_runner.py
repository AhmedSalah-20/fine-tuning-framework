# tests/test_grid_search_runner.py
#
# Covers OI-16: MAX_CELLS=60 had never been tested right at the boundary.
# Also covers expand_grid()'s real cartesian-product behavior, since
# validate_cell_count() is only meaningful in combination with it.

from src.base.grid_search_runner import expand_grid, validate_cell_count, MAX_CELLS


class TestExpandGrid:
    def test_single_axis_produces_one_cell_per_value(self):
        cells = expand_grid({"peft": {"lora_r": 8}}, {"peft.lora_r": [8, 16, 32]})
        assert len(cells) == 3
        assert [c["peft"]["lora_r"] for c in cells] == [8, 16, 32]

    def test_two_axes_produce_the_real_cartesian_product(self):
        cells = expand_grid(
            {"peft": {"lora_r": 8}, "training": {"learning_rate": 1e-4}},
            {"peft.lora_r": [8, 16], "training.learning_rate": [1e-4, 5e-5]},
        )
        assert len(cells) == 4
        combos = {(c["peft"]["lora_r"], c["training"]["learning_rate"]) for c in cells}
        assert combos == {(8, 1e-4), (8, 5e-5), (16, 1e-4), (16, 5e-5)}

    def test_empty_grid_axes_returns_a_single_cell_with_base_overrides(self):
        cells = expand_grid({"peft": {"lora_r": 8}}, {})
        assert len(cells) == 1
        assert cells[0]["peft"]["lora_r"] == 8

    def test_cells_are_independent_deep_copies(self):
        base = {"peft": {"target_modules": ["q_proj"]}}
        cells = expand_grid(base, {"peft.lora_r": [8, 16]})
        cells[0]["peft"]["target_modules"].append("mutated")
        assert base["peft"]["target_modules"] == ["q_proj"]
        assert cells[1]["peft"]["target_modules"] == ["q_proj"]


class TestValidateCellCountBoundary:
    def test_exactly_max_cells_is_allowed(self):
        assert validate_cell_count(MAX_CELLS) is None

    def test_one_over_max_cells_is_rejected(self):
        error = validate_cell_count(MAX_CELLS + 1)
        assert error is not None
        assert str(MAX_CELLS) in error

    def test_one_cell_is_allowed(self):
        assert validate_cell_count(1) is None

    def test_zero_cells_is_rejected_with_its_own_message(self):
        error = validate_cell_count(0)
        assert error is not None
        assert "vide" in error  # distinct message from the >MAX_CELLS case

    def test_a_realistic_60_cell_grid_actually_produces_60_cells_and_passes(self):
        # Real end-to-end check, not just the boundary function in isolation:
        # a grid genuinely shaped to land exactly on MAX_CELLS.
        cells = expand_grid(
            {"peft": {"lora_r": 8}},
            {
                "peft.lora_r": [8, 16, 32, 64, 128],
                "training.learning_rate": [1e-5, 5e-5, 1e-4, 5e-4],
                "peft.lora_dropout": [0.0, 0.05, 0.1],
            },
        )
        assert len(cells) == MAX_CELLS
        assert validate_cell_count(len(cells)) is None

    def test_one_more_axis_value_pushes_a_60_cell_grid_over_the_limit(self):
        cells = expand_grid(
            {"peft": {"lora_r": 8}},
            {
                "peft.lora_r": [8, 16, 32, 64, 128, 256],  # 6, not 5 -> 6*4*3=72
                "training.learning_rate": [1e-5, 5e-5, 1e-4, 5e-4],
                "peft.lora_dropout": [0.0, 0.05, 0.1],
            },
        )
        assert len(cells) == 72
        assert len(cells) > MAX_CELLS
        assert validate_cell_count(len(cells)) is not None
