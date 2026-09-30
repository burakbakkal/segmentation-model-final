import os
import tempfile
import unittest

import geopandas as gpd
import h5py
import numpy as np
import torch
from PIL import Image
from shapely.geometry import Polygon

from trident.IO import read_coords
# CHANGE for SEG Pipeline: import the coordinate writer used by the extended HDF5 regression test.
from trident.IO import coords_to_h5
from trident.patch_encoder_models.load import (  # CHANGE for SEG Pipeline: test mapping syntax without model weights.
    _parse_seg_png_export_mask_values,
    _parse_seg_mask_value_to_target_class,
)
from trident.wsi_objects.ImageWSI import ImageWSI


class DummyPatchEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_name = "dummy_patch"
        self.precision = torch.float32
        self.embedding_dim = 4

    @staticmethod
    def eval_transforms(img):
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def forward(self, x):
        # Deterministic lightweight embedding with shape [B, 4]
        bsz = x.shape[0]
        pooled = x.mean(dim=(2, 3))
        out = torch.zeros((bsz, self.embedding_dim), dtype=pooled.dtype, device=pooled.device)
        out[:, : min(pooled.shape[1], self.embedding_dim)] = pooled[:, : min(pooled.shape[1], self.embedding_dim)]
        return out


# CHANGE for SEG Pipeline: emulate CONCH's named embedding and attention outputs without downloading weights.
class DummyAttentionPatchEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_name = "conch_v1"
        self.precision = torch.float32
        self.embedding_dim = 512
        self.target_img_size = 224
        # CHANGE for SEG Pipeline: default test encoder represents raw inference without annotations.
        self.seg_ground_truth_mask_dir = None
        self.seg_ground_truth_mask_suffix = "_mask.tif"
        self.seg_mask_value_to_target_class = {}
        self.seg_png_export_mask_values = None
        # CHANGE for SEG Pipeline: emulate CONCH's exponentiated temperature for immediate softmax tests.
        self.seg_conch_logit_scale = 1.0
        # CHANGE for SEG Pipeline: leave sparse target attribution disabled unless a test requests it.
        self.seg_attribution_target_class = ""
        self.seg_reuse_patch_features_dir = None
        self.target_class_names = ("target class",)
        self.forward_rows = 0
        self.attribution_rows = 0

    @staticmethod
    def eval_transforms(img):
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def forward_with_attention(self, x):
        batch_size = x.shape[0]
        self.forward_rows += int(batch_size)
        base = x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        normal = base.repeat(1, self.embedding_dim)
        projected = torch.nn.functional.normalize(normal, dim=-1)
        attention = torch.full(
            (batch_size, 14, 14),
            1.0 / (14 * 14),
            dtype=x.dtype,
            device=x.device,
        )
        outputs = {
            "features": normal,
            # CHANGE for SEG Pipeline: mirror the non-duplicated text-space feature schema.
            "features_projected_to_text_space": projected,
            "attention_maps": attention,
            "cls_attention_weights": torch.full(
                (batch_size,),
                0.1,
                dtype=x.dtype,
                device=x.device,
            ),
        }
        return outputs

    # CHANGE for SEG Pipeline: emulate a positive token-gradient map for sparse-writer tests.
    def forward_target_gradient_attribution(self, x):
        # CHANGE for SEG Pipeline: regression-check that WSI extraction does not call gradient attribution under inference mode.
        if torch.is_inference_mode_enabled():
            raise RuntimeError("gradient attribution received inference-mode tensors")
        batch_size = x.shape[0]
        self.attribution_rows += int(batch_size)
        positive = torch.zeros(
            (batch_size, 14, 14),
            dtype=torch.float32,
            device=x.device,
        )
        positive[:, 0, 0] = 0.75
        positive[:, 0, 1] = 0.25
        return positive

    # CHANGE for SEG Pipeline: provide deterministic class evidence without loading real CONCH weights.
    def prepare_segmentation_class_evidence(self):
        histoselect_embeddings = torch.zeros(
            (1, self.embedding_dim), dtype=torch.float32
        )
        target_embeddings = torch.zeros(
            (len(self.target_class_names), self.embedding_dim),
            dtype=torch.float32,
        )
        histoselect_embeddings[0, 0] = 1.0
        for index in range(len(self.target_class_names)):
            target_embeddings[index, index + 1] = 1.0
        return (
            histoselect_embeddings,
            ("auxiliary class",),
            target_embeddings,
            self.target_class_names,
        )


class DummySlideEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.precision = torch.float32
        self.called = False

    def forward(self, batch, device="cpu"):
        self.called = True
        # Return one deterministic slide embedding
        return torch.zeros((1, 8), dtype=torch.float32, device=device)


class TestEmptyCoordsPipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir_ctx = tempfile.TemporaryDirectory()
        self.tmpdir = self.tmpdir_ctx.name
        self.slide_path = os.path.join(self.tmpdir, "synthetic_slide.png")

        # Synthetic 20x-equivalent image with sparse signal.
        img = np.full((1024, 1024, 3), 255, dtype=np.uint8)
        img[100:120, 100:120, :] = 0
        Image.fromarray(img).save(self.slide_path)

    def tearDown(self):
        self.tmpdir_ctx.cleanup()

    # CHANGE for SEG Pipeline: require the user-facing comma-separated mask mapping syntax.
    def test_parse_comma_separated_mask_value_mappings(self):
        self.assertEqual(
            _parse_seg_mask_value_to_target_class(
                "1=benign tissue, 2=malignant tissue,3=stroma"
            ),
            {1: "benign tissue", 2: "malignant tissue", 3: "stroma"},
        )
        with self.assertRaisesRegex(ValueError, "mapped more than once"):
            _parse_seg_mask_value_to_target_class("1=benign tissue,1=stroma")
        with self.assertRaisesRegex(ValueError, "VALUE=CLASS_NAME"):
            _parse_seg_mask_value_to_target_class("malignant tissue")

    # CHANGE for SEG Pipeline: validate independent comma-separated PNG export values.
    def test_parse_png_export_mask_values(self):
        self.assertIsNone(_parse_seg_png_export_mask_values(""))
        self.assertEqual(_parse_seg_png_export_mask_values("2"), frozenset({2}))
        self.assertEqual(
            _parse_seg_png_export_mask_values("1, 2"),
            frozenset({1, 2}),
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            _parse_seg_png_export_mask_values("2,2")
        with self.assertRaisesRegex(ValueError, "comma-separated integers"):
            _parse_seg_png_export_mask_values("tumor")

    @staticmethod
    def _tiny_tissue_mask():
        return gpd.GeoDataFrame(
            geometry=[
                Polygon(
                    [
                        (100, 100),
                        (120, 100),
                        (120, 120),
                        (100, 120),
                        (100, 100),
                    ]
                )
            ]
        )

    def _build_wsi_with_mask(self):
        wsi = ImageWSI(slide_path=self.slide_path, mpp=0.5, lazy_init=False)
        wsi.gdf_contours = self._tiny_tissue_mask()
        return wsi

    def test_high_min_tissue_proportion_produces_empty_coords(self):
        wsi = self._build_wsi_with_mask()
        coords_path = wsi.extract_tissue_coords(
            target_mag=1.25,
            patch_size=256,
            save_coords=self.tmpdir,
            overlap=0,
            min_tissue_proportion=0.25,
        )
        attrs, coords = read_coords(coords_path)
        self.assertEqual(coords.shape, (0, 2))
        self.assertEqual(attrs["patch_size"], 256)

    def test_visualize_coords_handles_empty_coords(self):
        wsi = self._build_wsi_with_mask()
        coords_path = wsi.extract_tissue_coords(
            target_mag=1.25,
            patch_size=256,
            save_coords=self.tmpdir,
            min_tissue_proportion=0.25,
        )
        viz_dir = os.path.join(self.tmpdir, "viz")
        viz_path = wsi.visualize_coords(coords_path=coords_path, save_patch_viz=viz_dir)
        self.assertTrue(os.path.exists(viz_path))
        with Image.open(viz_path) as img:
            self.assertGreater(img.size[0], 0)
            self.assertGreater(img.size[1], 0)

    def test_extract_patch_features_handles_empty_coords(self):
        wsi = self._build_wsi_with_mask()
        coords_path = wsi.extract_tissue_coords(
            target_mag=1.25,
            patch_size=256,
            save_coords=self.tmpdir,
            min_tissue_proportion=0.25,
        )

        feats_dir = os.path.join(self.tmpdir, "features")
        out_path = wsi.extract_patch_features(
            patch_encoder=DummyPatchEncoder(),
            coords_path=coords_path,
            save_features=feats_dir,
            device="cpu",
            saveas="h5",
            batch_limit=16,
        )
        self.assertTrue(os.path.exists(out_path))
        with h5py.File(out_path, "r") as f:
            self.assertEqual(f["coords"].shape, (0, 2))
            self.assertEqual(f["features"].shape, (0, 4))

    # CHANGE for SEG Pipeline: keep the renamed CONCH feature schema valid for an empty coordinate set.
    def test_extract_attention_features_handles_empty_coords(self):
        wsi = self._build_wsi_with_mask()
        coords_path = wsi.extract_tissue_coords(
            target_mag=1.25,
            patch_size=256,
            save_coords=self.tmpdir,
            min_tissue_proportion=0.25,
        )

        out_path = wsi.extract_patch_features(
            patch_encoder=DummyAttentionPatchEncoder(),
            coords_path=coords_path,
            save_features=os.path.join(self.tmpdir, "empty_attention_features"),
            device="cpu",
            saveas="h5",
            batch_limit=16,
        )

        with h5py.File(out_path, "r") as f:
            self.assertEqual(f["features"].shape, (0, 512))
            self.assertEqual(
                f["features_projected_to_text_space"].shape,
                (0, 512),
            )
            self.assertEqual(f["attention_maps"].shape, (0, 14, 14))
            self.assertEqual(f["attention_summaries"].shape, (0, 6))
            self.assertEqual(f["attention_summary_names"].shape, (6,))
            self.assertEqual(f["cls_attention_weights"].shape, (0,))
            self.assertEqual(f["class_text_embeddings"].shape, (1, 512))
            self.assertEqual(f["all_class_names"].shape, (1,))
            self.assertEqual(f["target_classes_names"].shape, (1,))
            self.assertEqual(f["cosine_similarities"].shape, (0, 1))
            self.assertEqual(f["histoselect_class_text_embeddings"].shape, (1, 512))
            self.assertEqual(f["histoselect_class_names"].shape, (1,))
            self.assertEqual(f["histoselect_cosine_similarities"].shape, (0, 1))
            # CHANGE for SEG Pipeline: require independently normalized empty auxiliary probabilities.
            self.assertEqual(f["histoselect_softmax_probabilities"].shape, (0, 1))
            self.assertEqual(f["histoselect_softmax_entropy"].shape, (0,))
            self.assertEqual(f["histoselect_softmax_class_names"].shape, (1,))
            self.assertEqual(f["target_class_text_embeddings"].shape, (1, 512))
            self.assertEqual(f["target_cosine_similarities"].shape, (0, 1))
            # CHANGE for SEG Pipeline: require independently normalized empty target probabilities.
            self.assertEqual(f["target_softmax_probabilities"].shape, (0, 1))
            self.assertEqual(f["target_softmax_entropy"].shape, (0,))
            self.assertEqual(f["target_classes_names"].shape, (1,))
            self.assertEqual(f["ratios_of_target_classes_per_patch"].shape, (0, 1))
            self.assertEqual(f["has_png_files"].shape, (0,))
            self.assertEqual(f["image_file_paths"].shape, (0,))
            self.assertEqual(f["mask_file_paths"].shape, (0,))
            self.assertNotIn("image_embeddings", f)
            self.assertNotIn("image_embeddings_projected", f)

    # CHANGE for SEG Pipeline: verify that every additional CONCH HDF5 row remains aligned with coords.
    def test_extract_patch_features_saves_seg_conch_outputs(self):
        wsi = self._build_wsi_with_mask()
        # CHANGE for SEG Pipeline: keep this lightweight HDF5 regression test single-process.
        wsi.max_workers = 0
        coords_dir = os.path.join(self.tmpdir, "manual_coords")
        os.makedirs(os.path.join(coords_dir, "patches"), exist_ok=True)
        coords_path = os.path.join(
            coords_dir,
            "patches",
            f"{wsi.name}_patches.h5",
        )
        coords_to_h5(
            coords=[[0, 0], [512, 512]],
            save_path=coords_path,
            patch_size=224,
            # CHANGE for SEG Pipeline: model the CAMELYON 40x level-0 to 20x extraction footprint.
            src_mag=40,
            target_mag=20,
            save_coords=coords_dir,
            width=1024,
            height=1024,
            name=wsi.name,
            overlap=0,
        )
        # CHANGE for SEG Pipeline: model mask-first coordinate files that
        # already contain exact level-0 target ratios.
        with h5py.File(coords_path, "a") as coordinate_file:
            coordinate_file.create_dataset(
                "target_classes_names",
                data=np.asarray(["normal tissue", "tumor"], dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            coordinate_ratios = coordinate_file.create_dataset(
                "ratios_of_target_classes_per_patch",
                data=np.asarray(
                    [
                        [1.0 / (448 * 448), 0.0],
                        [0.0, 1.0 / (448 * 448)],
                    ],
                    dtype=np.float32,
                ),
            )
            coordinate_ratios.attrs["mask_values"] = np.asarray(
                [1, 2], dtype=np.int64
            )
            coordinate_ratios.attrs["mask_level"] = 0
            coordinate_mask_paths = coordinate_file.create_dataset(
                "precomputed_mask_file_paths",
                data=np.asarray(
                    [
                        "",
                        (
                            "manual_coords/target_patch_masks/synthetic_slide/"
                            "000001_x512_y512_mask.png"
                        ),
                    ],
                    dtype=object,
                ),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            coordinate_mask_paths.attrs["png_export_mask_values"] = (
                np.asarray([2], dtype=np.int64)
            )
            coordinate_mask_paths.attrs["mask_level"] = 0

        # CHANGE for SEG Pipeline: create one normal-only patch and one tumor-containing patch.
        ground_truth_dir = os.path.join(self.tmpdir, "ground_truth_masks")
        os.makedirs(ground_truth_dir, exist_ok=True)
        ground_truth = np.zeros((1024, 1024), dtype=np.uint8)
        ground_truth[10, 10] = 1
        ground_truth[522, 522] = 2
        Image.fromarray(ground_truth).save(
            os.path.join(ground_truth_dir, f"{wsi.name}_mask.tif")
        )
        precomputed_mask_dir = os.path.join(
            coords_dir,
            "target_patch_masks",
            wsi.name,
        )
        os.makedirs(precomputed_mask_dir, exist_ok=True)
        Image.fromarray(ground_truth[512:960, 512:960]).save(
            os.path.join(
                precomputed_mask_dir,
                "000001_x512_y512_mask.png",
            )
        )
        encoder = DummyAttentionPatchEncoder()
        encoder.seg_ground_truth_mask_dir = ground_truth_dir
        encoder.seg_mask_value_to_target_class = {1: "normal tissue", 2: "tumor"}
        encoder.seg_png_export_mask_values = frozenset({2})
        # CHANGE for SEG Pipeline: request sparse maps only for ground-truth tumor-containing rows.
        encoder.seg_attribution_target_class = "tumor"
        encoder.target_class_names = ("normal tissue", "tumor")

        out_path = wsi.extract_patch_features(
            patch_encoder=encoder,
            coords_path=coords_path,
            save_features=os.path.join(self.tmpdir, "attention_features"),
            device="cpu",
            saveas="h5",
            batch_limit=2,
        )

        with h5py.File(out_path, "r") as f:
            self.assertEqual(f["features"].shape, (2, 512))
            # CHANGE for SEG Pipeline: require one normal feature dataset and one explicitly text-aligned dataset.
            self.assertNotIn("image_embeddings", f)
            self.assertNotIn("image_embeddings_projected", f)
            self.assertEqual(
                f["features_projected_to_text_space"].shape,
                (2, 512),
            )
            self.assertEqual(f["attention_maps"].shape, (2, 14, 14))
            # CHANGE for SEG Pipeline: require full float32 attention-map storage.
            self.assertEqual(f["attention_maps"].dtype, np.dtype(np.float32))
            # CHANGE for SEG Pipeline: persist dense attention summaries in the
            # same six-column spatial contract as tumor attribution summaries.
            self.assertEqual(f["attention_summaries"].shape, (2, 6))
            self.assertEqual(
                [
                    value.decode("utf-8")
                    for value in f["attention_summary_names"][:]
                ],
                [
                    "normalized_entropy",
                    "center_x",
                    "center_y",
                    "sigma_x",
                    "sigma_y",
                    "spatial_spread",
                ],
            )
            np.testing.assert_allclose(
                f["attention_summaries"][:, 0],
                np.ones(2, dtype=np.float32),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                f["attention_summaries"][:, 1:3],
                np.full((2, 2), 0.5, dtype=np.float32),
                atol=1e-6,
            )
            self.assertEqual(
                f["attention_summaries"].attrs["row_alignment"],
                "coords",
            )
            self.assertEqual(
                f["attention_summaries"].attrs[
                    "column_alignment"
                ],
                "attention_summary_names",
            )
            self.assertEqual(f["cls_attention_weights"].shape, (2,))
            self.assertEqual(f["coords"].shape, (2, 2))
            self.assertEqual(f["class_text_embeddings"].shape, (2, 512))
            self.assertEqual(
                [value.decode("utf-8") for value in f["all_class_names"][:]],
                ["normal tissue", "tumor"],
            )
            self.assertEqual(
                [value.decode("utf-8") for value in f["target_classes_names"][:]],
                ["normal tissue", "tumor"],
            )
            self.assertEqual(f["cosine_similarities"].shape, (2, 2))
            self.assertEqual(
                [value.decode("utf-8") for value in f["histoselect_class_names"][:]],
                ["auxiliary class"],
            )
            self.assertEqual(f["histoselect_class_text_embeddings"].shape, (1, 512))
            self.assertEqual(f["histoselect_cosine_similarities"].shape, (2, 1))
            # CHANGE for SEG Pipeline: verify auxiliary softmax is stored immediately and normalized only across auxiliaries.
            self.assertEqual(f["histoselect_softmax_probabilities"].shape, (2, 1))
            np.testing.assert_allclose(
                f["histoselect_softmax_probabilities"][:],
                np.ones((2, 1), dtype=np.float32),
            )
            # CHANGE for SEG Pipeline: a one-class auxiliary distribution has zero uncertainty.
            np.testing.assert_allclose(
                f["histoselect_softmax_entropy"][:],
                np.zeros(2, dtype=np.float32),
            )
            self.assertEqual(
                [value.decode("utf-8") for value in f["histoselect_softmax_class_names"][:]],
                ["auxiliary class"],
            )
            self.assertEqual(f["target_class_text_embeddings"].shape, (2, 512))
            self.assertEqual(f["target_cosine_similarities"].shape, (2, 2))
            # CHANGE for SEG Pipeline: verify target softmax is stored immediately and normalized only across targets.
            self.assertEqual(f["target_softmax_probabilities"].shape, (2, 2))
            np.testing.assert_allclose(
                f["target_softmax_probabilities"][:].sum(axis=1),
                np.ones(2, dtype=np.float32),
                atol=1e-6,
            )
            # CHANGE for SEG Pipeline: a uniform binary distribution has maximum normalized entropy one.
            np.testing.assert_allclose(
                f["target_softmax_entropy"][:],
                np.ones(2, dtype=np.float32),
                atol=1e-6,
            )
            self.assertEqual(
                [value.decode("utf-8") for value in f["target_classes_names"][:]],
                ["normal tissue", "tumor"],
            )
            # CHANGE for SEG Pipeline: general attention covers every patch, while positive tumor gradients are sparse.
            self.assertEqual(
                f["tumor_attribution_maps"].shape,
                (1, 14, 14),
            )
            self.assertEqual(
                f["tumor_attribution_maps"].dtype,
                np.dtype(np.float32),
            )
            np.testing.assert_array_equal(
                f["tumor_attribution_h5_indices"][:],
                np.asarray([1], dtype=np.int64),
            )
            self.assertEqual(
                f["tumor_attribution_maps"].attrs["target_class"],
                "tumor",
            )
            self.assertTrue(
                bool(
                    f["tumor_attribution_maps"].attrs[
                        "gradient_based"
                    ]
                )
            )
            # CHANGE for SEG Pipeline: require a nonnegative, sum-normalized support map.
            positive_map = f["tumor_attribution_maps"][0]
            self.assertGreater(float(positive_map.max()), 0.0)
            self.assertGreaterEqual(float(positive_map.min()), 0.0)
            self.assertAlmostEqual(float(positive_map.sum()), 1.0, places=6)
            # CHANGE for SEG Pipeline: persist the same six summaries from a temporary positive-only view.
            self.assertEqual(
                f["tumor_attribution_summaries"].shape,
                (1, 6),
            )
            self.assertEqual(
                [
                    value.decode("utf-8")
                    for value in f[
                        "tumor_attribution_summary_names"
                    ][:]
                ],
                [
                    "normalized_entropy",
                    "center_x",
                    "center_y",
                    "sigma_x",
                    "sigma_y",
                    "spatial_spread",
                ],
            )
            self.assertNotIn("target_class_positive_attribution_summary_available", f)
            self.assertAlmostEqual(
                float(f["tumor_attribution_summaries"][0, 0]),
                float(
                    -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
                    / np.log(14 * 14)
                ),
                places=6,
            )
            # CHANGE for SEG Pipeline: summaries and stored map retain the same positive evidence.
            self.assertAlmostEqual(float(positive_map[0, 1]), 0.25, places=6)
            self.assertEqual(f["ratios_of_target_classes_per_patch"].shape, (2, 2))
            np.testing.assert_allclose(
                f["ratios_of_target_classes_per_patch"][:],
                [
                    [1.0 / (448 * 448), 0.0],
                    [0.0, 1.0 / (448 * 448)],
                ],
            )
            self.assertEqual(
                f["ratios_of_target_classes_per_patch"].attrs[
                    "precomputed_coordinate_ratio_row_count"
                ],
                2,
            )
            # The coordinate-stage tumor mask PNG avoids every mask reread.
            self.assertEqual(
                f["ratios_of_target_classes_per_patch"].attrs[
                    "newly_scanned_mask_row_count"
                ],
                0,
            )
            self.assertEqual(
                f["ratios_of_target_classes_per_patch"].attrs[
                    "precomputed_coordinate_mask_png_count"
                ],
                1,
            )
            # CHANGE for SEG Pipeline: normal-only patches retain ratios but receive no PNG pair.
            np.testing.assert_array_equal(f["has_png_files"][:], [False, True])
            image_paths = [value.decode("utf-8") for value in f["image_file_paths"][:]]
            mask_paths = [value.decode("utf-8") for value in f["mask_file_paths"][:]]
            self.assertEqual(image_paths[0], "")
            self.assertEqual(mask_paths[0], "")
            self.assertTrue(image_paths[1].endswith("000001_x512_y512.png"))
            self.assertTrue(mask_paths[1].endswith("000001_x512_y512_mask.png"))
            self.assertFalse(os.path.isabs(image_paths[1]))
            self.assertFalse(os.path.isabs(mask_paths[1]))
            self.assertTrue(os.path.isfile(os.path.join(self.tmpdir, image_paths[1])))
            self.assertTrue(os.path.isfile(os.path.join(self.tmpdir, mask_paths[1])))
            # CHANGE for SEG Pipeline: input PNG stays 224x224 while ground truth remains 448x448.
            with Image.open(os.path.join(self.tmpdir, image_paths[1])) as image_patch:
                self.assertEqual(image_patch.size, (224, 224))
            with Image.open(os.path.join(self.tmpdir, mask_paths[1])) as mask_patch:
                self.assertEqual(mask_patch.size, (448, 448))
                # CHANGE for SEG Pipeline: saved mask PNGs retain source values rather than target-index remapping.
                mask_values = np.asarray(mask_patch)
                self.assertEqual(int(mask_values[10, 10]), 2)
                self.assertEqual(set(np.unique(mask_values).tolist()), {0, 2})
            np.testing.assert_allclose(
                f["attention_maps"][:].sum(axis=(1, 2)),
                np.ones(2),
                atol=1e-3,
            )

    # CHANGE for SEG Pipeline: reuse old CONCH rows after coordinate reordering,
    # encode only a newly introduced coordinate, and remap sparse attribution.
    def test_extract_patch_features_reuses_exact_coordinate_matches(self):
        wsi = self._build_wsi_with_mask()
        wsi.max_workers = 0
        ground_truth_dir = os.path.join(self.tmpdir, "reuse_ground_truth")
        os.makedirs(ground_truth_dir, exist_ok=True)
        ground_truth = np.zeros((1024, 1024), dtype=np.uint8)
        ground_truth[10, 10] = 2       # Existing coordinate (0, 0).
        ground_truth[522, 10] = 2      # New coordinate (0, 512).
        Image.fromarray(ground_truth).save(
            os.path.join(ground_truth_dir, f"{wsi.name}_mask.tif")
        )

        def configured_encoder():
            encoder = DummyAttentionPatchEncoder()
            encoder.seg_ground_truth_mask_dir = ground_truth_dir
            encoder.seg_mask_value_to_target_class = {
                1: "normal tissue",
                2: "tumor",
            }
            encoder.seg_png_export_mask_values = frozenset({2})
            encoder.seg_attribution_target_class = "tumor"
            encoder.target_class_names = ("normal tissue", "tumor")
            return encoder

        source_coords_dir = os.path.join(self.tmpdir, "reuse_source_coords")
        os.makedirs(os.path.join(source_coords_dir, "patches"), exist_ok=True)
        source_coords_path = os.path.join(
            source_coords_dir,
            "patches",
            f"{wsi.name}_patches.h5",
        )
        coords_to_h5(
            coords=[[0, 0], [512, 512]],
            save_path=source_coords_path,
            patch_size=224,
            src_mag=40,
            target_mag=20,
            save_coords=source_coords_dir,
            width=1024,
            height=1024,
            name=wsi.name,
            overlap=0,
        )
        # Match the production layout <job>/<coords>/features_conch_v1 so
        # reusable relative PNG paths resolve from the prior TRIDENT job root.
        source_features_dir = os.path.join(
            source_coords_dir,
            "features_conch_v1",
        )
        source_path = wsi.extract_patch_features(
            patch_encoder=configured_encoder(),
            coords_path=source_coords_path,
            save_features=source_features_dir,
            device="cpu",
            saveas="h5",
            batch_limit=2,
        )

        new_coords_dir = os.path.join(self.tmpdir, "reuse_new_coords")
        os.makedirs(os.path.join(new_coords_dir, "patches"), exist_ok=True)
        new_coords_path = os.path.join(
            new_coords_dir,
            "patches",
            f"{wsi.name}_patches.h5",
        )
        coords_to_h5(
            # Old row 1, one new row, then old row 0.
            coords=[[512, 512], [0, 512], [0, 0]],
            save_path=new_coords_path,
            patch_size=224,
            src_mag=40,
            target_mag=20,
            save_coords=new_coords_dir,
            width=1024,
            height=1024,
            name=wsi.name,
            overlap=0,
        )
        reuse_encoder = configured_encoder()
        reuse_encoder.seg_reuse_patch_features_dir = source_features_dir
        output_path = wsi.extract_patch_features(
            patch_encoder=reuse_encoder,
            coords_path=new_coords_path,
            save_features=os.path.join(self.tmpdir, "reuse_output_features"),
            device="cpu",
            saveas="h5",
            batch_limit=2,
        )

        self.assertEqual(reuse_encoder.forward_rows, 1)
        self.assertEqual(reuse_encoder.attribution_rows, 1)
        with h5py.File(source_path, "r") as source, h5py.File(
            output_path, "r"
        ) as output:
            for name in (
                "features",
                "features_projected_to_text_space",
                "attention_maps",
                "cls_attention_weights",
            ):
                np.testing.assert_array_equal(output[name][0], source[name][1])
                np.testing.assert_array_equal(output[name][2], source[name][0])
            np.testing.assert_array_equal(
                output["tumor_attribution_h5_indices"][:],
                np.asarray([1, 2], dtype=np.int64),
            )
            np.testing.assert_array_equal(
                output["tumor_attribution_maps"][1],
                source["tumor_attribution_maps"][0],
            )
            # CHANGE for SEG Pipeline: exact matches also reuse level-0 mask
            # ratios and hard-link paired PNGs under their new HDF5 indices.
            np.testing.assert_array_equal(
                output["ratios_of_target_classes_per_patch"][0],
                source["ratios_of_target_classes_per_patch"][1],
            )
            np.testing.assert_array_equal(
                output["ratios_of_target_classes_per_patch"][2],
                source["ratios_of_target_classes_per_patch"][0],
            )
            self.assertEqual(
                output["ratios_of_target_classes_per_patch"].attrs[
                    "reused_annotation_row_count"
                ],
                2,
            )
            self.assertEqual(
                output["ratios_of_target_classes_per_patch"].attrs[
                    "newly_scanned_mask_row_count"
                ],
                1,
            )
            source_image_relative = source["image_file_paths"][0]
            output_image_relative = output["image_file_paths"][2]
            source_mask_relative = source["mask_file_paths"][0]
            output_mask_relative = output["mask_file_paths"][2]
            for source_relative, output_relative in (
                (source_image_relative, output_image_relative),
                (source_mask_relative, output_mask_relative),
            ):
                if isinstance(source_relative, bytes):
                    source_relative = source_relative.decode("utf-8")
                if isinstance(output_relative, bytes):
                    output_relative = output_relative.decode("utf-8")
                source_file = os.path.join(self.tmpdir, source_relative)
                output_file = os.path.join(self.tmpdir, output_relative)
                self.assertTrue(os.path.isfile(output_file))
                self.assertEqual(
                    os.stat(source_file).st_ino,
                    os.stat(output_file).st_ino,
                )
            self.assertEqual(output["coords"].shape, (3, 2))

    def test_extract_slide_features_skips_encoder_on_empty_patch_features(self):
        wsi = self._build_wsi_with_mask()
        coords_path = wsi.extract_tissue_coords(
            target_mag=1.25,
            patch_size=256,
            save_coords=self.tmpdir,
            min_tissue_proportion=0.25,
        )
        patch_feats_path = wsi.extract_patch_features(
            patch_encoder=DummyPatchEncoder(),
            coords_path=coords_path,
            save_features=os.path.join(self.tmpdir, "features"),
            device="cpu",
            saveas="h5",
            batch_limit=16,
        )

        slide_encoder = DummySlideEncoder()
        slide_out = wsi.extract_slide_features(
            patch_features_path=patch_feats_path,
            slide_encoder=slide_encoder,
            save_features=os.path.join(self.tmpdir, "slide_features"),
            device="cpu",
        )
        self.assertTrue(os.path.exists(slide_out))
        self.assertFalse(slide_encoder.called)
        with h5py.File(slide_out, "r") as f:
            self.assertEqual(f["features"].shape, (0,))
            self.assertEqual(f["coords"].shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
