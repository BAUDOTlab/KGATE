"""Tests for the configuration presets (kgate/presets)."""
import tomllib

import pytest
import torch

from kgate.config import Configuration
from kgate.constants import SUPPORTED_DECODERS


AVAILABLE_PRESETS = Configuration.available_presets()
LIBRARY_PRESETS = ["TorchKGE", "PyKEEN", "PyG", "AmpliGraph", "DGL-KE"]


class TestShippedPresets:
    @pytest.mark.parametrize("decoder", SUPPORTED_DECODERS)
    def test_every_decoder_has_a_base_preset(self, decoder):
        assert decoder in AVAILABLE_PRESETS
        _, weight, preset = Configuration.load_preset(decoder)
        assert weight == 1
        assert preset["model"]["decoder"]["name"] == decoder

    @pytest.mark.parametrize("name", list(AVAILABLE_PRESETS))
    def test_preset_starts_with_a_link(self, name):
        first_line = AVAILABLE_PRESETS[name].read_text().splitlines()[0]
        assert first_line.startswith("#")
        assert "https://" in first_line

    @pytest.mark.parametrize("name", list(AVAILABLE_PRESETS))
    def test_preset_builds_a_valid_configuration(self, name):
        with open(AVAILABLE_PRESETS[name], "rb") as f:
            assert "preset_weight" in tomllib.load(f)

        config = Configuration(config_dict = {"presets": [name]})

        assert name in config.presets
        # The template only defines known keys: a typo in a preset section would
        # silently create a new section instead of setting the intended parameter.
        template = Configuration.parse("", {"auto_preset": False})
        _, _, preset = Configuration.load_preset(name)

        def check_sections(preset_section, template_section, path):
            for key, value in preset_section.items():
                assert key in template_section, f"Unknown parameter {'.'.join(path + [key])} in preset {name}"
                # Tables left empty in the template are free-form keyword arguments (e.g. optimizer.params)
                if isinstance(value, dict) and template_section[key]:
                    check_sections(value, template_section[key], path + [key])

        check_sections(preset, template, [])

        # Decoder-specific parameters are checked the same way
        with open(AVAILABLE_PRESETS[name], "rb") as f:
            decoder_specific = tomllib.load(f).get("decoder_specific", {})
        for decoder, parameters in decoder_specific.items():
            assert decoder in SUPPORTED_DECODERS, f"Unknown decoder {decoder} in preset {name}"
            check_sections(parameters, template, ["decoder_specific", decoder])

    @pytest.mark.parametrize("name", [name for name in AVAILABLE_PRESETS if "_" in name])
    def test_graph_presets_match_their_decoder(self, name):
        decoder = name.split("_")[0]
        _, weight, preset = Configuration.load_preset(name)
        assert weight == 5
        assert preset["model"]["decoder"]["name"] == decoder


class TestPresetResolution:
    def test_base_preset_applied_automatically(self):
        config = Configuration()
        assert config.presets == ["TransE"]
        assert config.normalizer.initial_parameters == "edge"
        assert config.normalizer.training_parameters == "node"

    def test_base_preset_follows_decoder(self):
        config = Configuration(config_dict = {"model": {"decoder": {"name": "ComplEx"}}})
        assert config.presets == ["ComplEx"]
        assert config.loss.name == "BCE"

    def test_auto_preset_disabled(self):
        config = Configuration(config_dict = {"auto_preset": False})
        assert config.presets == []
        assert config.normalizer.initial_parameters == "all"

    def test_inline_value_wins_over_preset(self):
        config = Configuration(config_dict = {"model": {"normalizer": {"initial_parameters": "all"}}})
        assert config.normalizer.initial_parameters == "all"
        # Parameters not set by the user still come from the preset
        assert config.normalizer.training_parameters == "node"

    def test_file_value_wins_over_preset(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text('presets = ["TransE_FB15k"]\n[optimizer.params]\nlearning_rate = 0.5\n')
        config = Configuration(config_path = str(config_file))
        assert config.optimizer.learning_rate == 0.5
        assert config.node_embedding_dimensions == 50

    def test_presets_applied_by_weight(self):
        # Given in the "wrong" order: the weights still apply them base -> graph -> library
        config = Configuration(config_dict = {"presets": ["TorchKGE", "TransE_FB15k"]})
        assert config.presets == ["TransE", "TransE_FB15k", "TorchKGE"]
        # From TransE_FB15k
        assert config.decoder.dissimilarity == "L1"
        assert config.node_embedding_dimensions == 50
        # From TorchKGE, overwriting TransE and TransE_FB15k
        assert config.loss.reduction == "sum"
        assert config.optimizer.weight_decay == 0

    def test_short_graph_preset_name(self):
        config = Configuration(config_dict = {"model": {"decoder": {"name": "TransE"}},
                                              "presets": ["FB15k"]})
        assert config.presets == ["TransE", "TransE_FB15k"]

    def test_decoder_selected_by_preset(self):
        config = Configuration(config_dict = {"presets": ["DistMult_FB15k"]})
        assert config.decoder.name == "DistMult"
        assert config.presets == ["DistMult", "DistMult_FB15k"]

    def test_presets_given_as_string(self):
        config = Configuration(config_dict = {"presets": "TorchKGE"})
        assert config.presets == ["TransE", "TorchKGE"]

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError, match = "not found"):
            Configuration(config_dict = {"presets": ["NotAPreset"]})

    def test_custom_preset_file_applied_last(self, tmp_path):
        preset_file = tmp_path / "my_preset.toml"
        preset_file.write_text('[model.loss]\nreduction = "mean"\nmargin = 7\n')
        config = Configuration(config_dict = {"presets": [str(preset_file), "TorchKGE"]})
        assert config.presets == ["TransE", "TorchKGE", str(preset_file)]
        assert config.loss.reduction == "mean"
        assert config.loss.margin == 7

    def test_saved_configuration_reloads_identically(self, tmp_path):
        config = Configuration(config_dict = {"presets": ["TransE_FB15k", "TorchKGE"]})
        config_file = tmp_path / "saved.toml"
        config.save(config_file)

        reloaded = Configuration(config_path = str(config_file))
        assert reloaded._configuration == config._configuration


class TestLibraryPresets:
    @pytest.mark.parametrize("name", LIBRARY_PRESETS)
    def test_library_preset_weight(self, name):
        _, weight, _ = Configuration.load_preset(name)
        assert weight == 10

    @pytest.mark.parametrize("name", LIBRARY_PRESETS)
    @pytest.mark.parametrize("decoder", SUPPORTED_DECODERS)
    def test_library_preset_with_every_decoder(self, name, decoder):
        config = Configuration(config_dict = {"model": {"decoder": {"name": decoder}}, "presets": [name]})
        assert config.presets[-1] == name
        assert config.decoder.name == decoder

    def test_decoder_specific_parameters(self):
        transe = Configuration(config_dict = {"presets": ["TorchKGE"]})
        assert transe.regularizer.name == "L2"
        assert transe.regularizer.params == "node"
        assert transe.normalizer.initial_parameters == "all"

        complex_config = Configuration(config_dict = {"model": {"decoder": {"name": "ComplEx"}}, "presets": ["TorchKGE"]})
        assert complex_config.regularizer.name == "None"
        assert complex_config.normalizer.training_normalization == "None"

        # Decoder-specific values of the library overwrite the graph presets
        transr = Configuration(config_dict = {"presets": ["TransR_WN18", "TorchKGE"]})
        assert transr.decoder.dissimilarity == "L2"

    def test_decoder_specific_table_is_not_a_parameter(self):
        _, _, preset = Configuration.load_preset("TorchKGE")
        assert "decoder_specific" not in preset
        _, _, preset = Configuration.load_preset("TorchKGE", "TransE")
        assert "decoder_specific" not in preset
        assert preset["model"]["regularizer"]["constraint"]["name"] == "L2"

    def test_user_value_wins_over_decoder_specific(self):
        config = Configuration(config_dict = {"presets": ["TorchKGE"], "model": {"regularizer": {"name": "None"}}})
        assert config.regularizer.name == "None"

    def test_dgl_ke_semantic_matching_margin(self):
        config = Configuration(config_dict = {"model": {"decoder": {"name": "DistMult"}}, "presets": ["DGL-KE"]})
        assert config.loss.name == "SelfAdversarial"
        assert config.loss.margin == 0.0
        assert config.optimizer.name == "Adagrad"


class TestLibraryPresetModels:
    @pytest.mark.parametrize("name", LIBRARY_PRESETS)
    @pytest.mark.parametrize("decoder", SUPPORTED_DECODERS)
    def test_model_initializes(self, name, decoder, tmp_path):
        # Catches preset values that only fail when the model is built (e.g. distribution parameters
        # merged into a decoder-specific distribution that does not accept them)
        import logging
        import sys
        sys.path.insert(0, "tests")
        from conftest import make_hetero_dataframe, make_hetero_metadata
        from kgate import Architect
        from kgate.knowledgegraph import KnowledgeGraph

        logging.disable(logging.WARNING)
        try:
            kg = KnowledgeGraph(dataframe = make_hetero_dataframe(), metadata = make_hetero_metadata())
            architect = Architect(knowledge_graph = kg, output_directory = str(tmp_path), presets = [name],
                                  model = {"decoder": {"name": decoder}, "node_embedding_dimensions": 4,
                                           "edge_embedding_dimensions": 4},
                                  negative_sampler = {"negative_triplet_count": 2},
                                  preprocessing = {"run_preprocessing": False})
            architect.initialize_model()
            loss = architect.process_batch(None, kg.graphindices.T)
            architect.apply_regularizer()
            architect.apply_normalizer()
        finally:
            logging.disable(logging.NOTSET)
        assert torch.isfinite(torch.as_tensor(loss))
