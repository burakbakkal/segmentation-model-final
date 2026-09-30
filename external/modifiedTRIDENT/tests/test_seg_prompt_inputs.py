"""Regression tests for SEG-pipeline prompt files and ordered WSI inputs."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_batch_of_slides as batch_mod
from segmentation_model.auxiliary_classes_prompt_set import (
    HISTOSELECT_CLASSES,
    HISTOSELECT_TEMPLATES,
)
from trident.patch_encoder_models.load import (
    _load_seg_histoselect_ontology,
    _load_seg_prompt_set,
)


# CHANGE for SEG Pipeline: verify direct prompt files and generic legacy wrappers.
class TestPromptSetLoading(unittest.TestCase):
    def _write(self, root: str, payload: dict, name: str = "prompts.json") -> Path:
        path = Path(root) / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_direct_prompt_set_is_preferred(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(
                root,
                {
                    "classnames": {
                        "tumor": {
                            "synonyms_and_alternative_names": [
                                "tumor",
                                "malignant tissue",
                            ]
                        }
                    },
                    "templates": ["CLASSNAME."],
                },
            )
            loaded = _load_seg_prompt_set(path)
            self.assertEqual(
                loaded["classnames"]["tumor"],
                ["tumor", "malignant tissue"],
            )

    def test_named_synonym_field_is_required_for_object_entries(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(
                root,
                {
                    "classnames": {"tumor": {"names": ["tumor"]}},
                    "templates": ["CLASSNAME."],
                },
            )
            with self.assertRaisesRegex(
                ValueError,
                "synonyms_and_alternative_names",
            ):
                _load_seg_prompt_set(path)

    def test_arbitrarily_named_single_wrapper_remains_compatible(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(
                root,
                {
                    "prompt set of CAMELYON16": {
                        "classnames": {"tumor": ["tumor"]},
                        "templates": ["CLASSNAME."],
                    }
                },
            )
            loaded = _load_seg_prompt_set(path)
            self.assertEqual(loaded["templates"], ["CLASSNAME."])

    def test_multiple_wrapped_sets_are_rejected_as_ambiguous(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(
                root,
                {
                    "one": {"classnames": {"a": ["a"]}, "templates": ["CLASSNAME."]},
                    "two": {"classnames": {"b": ["b"]}, "templates": ["CLASSNAME."]},
                },
            )
            with self.assertRaisesRegex(ValueError, "one prompt JSON file per WSI folder"):
                _load_seg_prompt_set(path)

    def test_histoselect_uses_complete_conch_template_ensemble(self):
        official_path = (
            Path(__file__).parents[2]
            / "CONCH/prompts/crc100k_prompts_all_per_class.json"
        )
        official = json.loads(official_path.read_text(encoding="utf-8"))
        self.assertEqual(
            list(HISTOSELECT_TEMPLATES),
            official["0"]["templates"],
        )

    # CHANGE for SEG Pipeline: prove TRIDENT resolves the same shared tuple
    # objects instead of embedding a second auxiliary ontology definition.
    def test_trident_uses_shared_histoselect_ontology(self):
        class_names, templates = _load_seg_histoselect_ontology()
        self.assertIs(class_names, HISTOSELECT_CLASSES)
        self.assertIs(templates, HISTOSELECT_TEMPLATES)


# CHANGE for SEG Pipeline: verify comma-separated path pairing and input-order preservation.
class TestInputPromptPairing(unittest.TestCase):
    def _args(self, **overrides) -> argparse.Namespace:
        values = {
            "wsi_input_folder_paths": None,
            "prompt_set_paths": None,
            "custom_list_of_wsis": None,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_unquoted_spaces_around_commas_are_supported(self):
        args = self._args(
            wsi_input_folder_paths=["wsi-one", ",", "wsi-two", ",", "wsi-three"],
            prompt_set_paths=["one.json", ",", "two.json", ",", "three.json"],
        )
        self.assertEqual(
            batch_mod.resolve_input_prompt_pairs(args),
            [
                ("wsi-one", "one.json"),
                ("wsi-two", "two.json"),
                ("wsi-three", "three.json"),
            ],
        )

    def test_pair_counts_must_match(self):
        args = self._args(
            wsi_input_folder_paths=["one,two"],
            prompt_set_paths=["only-one.json"],
        )
        with self.assertRaisesRegex(ValueError, "same number"):
            batch_mod.resolve_input_prompt_pairs(args)

    def test_single_folder_uses_the_required_list_interface(self):
        args = self._args(
            wsi_input_folder_paths=["wsis"],
            prompt_set_paths=["prompts.json"],
        )
        self.assertEqual(
            batch_mod.resolve_input_prompt_pairs(args),
            [("wsis", "prompts.json")],
        )

    def test_main_dispatches_each_pair_in_order(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            wsi_one = root_path / "wsis-one"
            wsi_two = root_path / "wsis-two"
            wsi_one.mkdir()
            wsi_two.mkdir()
            (wsi_one / "one.tif").touch()
            (wsi_two / "two.tif").touch()
            prompt_one = root_path / "one.json"
            prompt_two = root_path / "two.json"
            prompt_payload = {
                "classnames": {"tumor": ["tumor"]},
                "templates": ["CLASSNAME."],
            }
            prompt_one.write_text(json.dumps(prompt_payload), encoding="utf-8")
            prompt_two.write_text(json.dumps(prompt_payload), encoding="utf-8")
            job = root_path / "job"
            dispatched: list[tuple[str, str]] = []

            def capture_pair(args, _gpu_ids):
                dispatched.append((args.wsi_dir, args.seg_prompt_config_path))

            argv = [
                "run_batch_of_slides.py",
                "--job_dir", str(job),
                "--wsi_ext", ".tif",
                "--gpus", "-1",
                "--wsi_input_folder_paths", str(wsi_one), ",", str(wsi_two),
                "--prompt_set_paths", str(prompt_one), ",", str(prompt_two),
            ]
            with patch.object(batch_mod.sys, "argv", argv), \
                 patch.object(batch_mod, "run_input_prompt_pair", side_effect=capture_pair), \
                 patch.object(batch_mod, "start_run", return_value="rid"), \
                 patch.object(batch_mod, "finalize_run"):
                batch_mod.main()

            self.assertEqual(
                dispatched,
                [(str(wsi_one), str(prompt_one)), (str(wsi_two), str(prompt_two))],
            )

    def test_duplicate_wsi_stems_across_folders_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            wsi_one = root_path / "wsis-one"
            wsi_two = root_path / "wsis-two"
            wsi_one.mkdir()
            wsi_two.mkdir()
            (wsi_one / "duplicate.tif").touch()
            (wsi_two / "duplicate.tif").touch()
            prompt = root_path / "prompts.json"
            prompt.write_text(
                json.dumps(
                    {
                        "classnames": {"tumor": ["tumor"]},
                        "templates": ["CLASSNAME."],
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                custom_list_of_wsis=None,
                wsi_ext=[".tif"],
                search_nested=False,
                max_workers=0,
            )
            # CHANGE for SEG Pipeline: duplicate stems must fail before output creation.
            with self.assertRaisesRegex(ValueError, "Duplicate WSI stem"):
                batch_mod.validate_input_prompt_pairs(
                    args,
                    [(str(wsi_one), str(prompt)), (str(wsi_two), str(prompt))],
                )


if __name__ == "__main__":
    unittest.main()
