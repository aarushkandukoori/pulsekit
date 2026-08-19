"""Convert exported PulseNet weights to Core ML packages.

Produces an fp16 ML Program (``PulseNet.mlpackage``) and a 6-bit palettized
variant (``PulseNetPalettized.mlpackage``), both targeting iOS 17, then
reloads each package and checks the I/O contract with a prediction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch

from torch_model import CLASS_LABELS, INPUT_NAME, INPUT_SHAPE, OUTPUT_NAME, build_model

REPO_ROOT = Path(__file__).resolve().parents[1]

_LICENSE = (
    "Weights trained on the MIT-BIH Arrhythmia Database (PhysioNet), ODC-BY 1.0. "
    "Code licensing: see the PulseKit repository LICENSE."
)


def _apply_metadata(mlmodel: ct.models.MLModel, variant: str) -> None:
    mlmodel.short_description = (
        f"PulseNet on-device ECG beat classifier ({variant}); "
        f"AAMI classes {', '.join(CLASS_LABELS)}."
    )
    mlmodel.license = _LICENSE
    mlmodel.input_description[INPUT_NAME] = (
        "1.0 s single-lead ECG (MLII) at 360 Hz, centered on the R-peak, "
        "z-normalized per window; Float32 (1, 1, 360)."
    )
    mlmodel.output_description[OUTPUT_NAME] = (
        "Raw logits over the AAMI beat classes; Float32 (1, 5)."
    )
    mlmodel.user_defined_metadata["class_labels"] = ",".join(CLASS_LABELS)


def _check_contract(path: Path) -> None:
    """Reload the saved package and verify input/output names and shapes."""
    mlmodel = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
    out = mlmodel.predict({INPUT_NAME: np.zeros(INPUT_SHAPE, dtype=np.float32)})
    logits = out[OUTPUT_NAME]
    if logits.shape != (1, len(CLASS_LABELS)):
        raise RuntimeError(
            f"{path.name}: expected {OUTPUT_NAME} shape (1, {len(CLASS_LABELS)}), got {logits.shape}"
        )


def _size_kib(package: Path) -> float:
    return sum(f.stat().st_size for f in package.rglob("*") if f.is_file()) / 1024


def convert(weights: Path, out_dir: Path) -> list[Path]:
    model = build_model(weights)
    traced = torch.jit.trace(model, torch.zeros(*INPUT_SHAPE))
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=INPUT_NAME, shape=INPUT_SHAPE, dtype=np.float32)],
        outputs=[ct.TensorType(name=OUTPUT_NAME, dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_metadata(mlmodel, "fp16")
    fp16_path = out_dir / "PulseNet.mlpackage"
    mlmodel.save(str(fp16_path))

    palettized = cto.palettize_weights(
        mlmodel,
        cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=6)),
    )
    _apply_metadata(palettized, "fp16, 6-bit palettized")
    palettized_path = out_dir / "PulseNetPalettized.mlpackage"
    palettized.save(str(palettized_path))

    for path in (fp16_path, palettized_path):
        _check_contract(path)
        print(f"wrote {path} ({_size_kib(path):.0f} KiB)")
    return [fp16_path, palettized_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / "training" / "artifacts" / "weights.npz",
        help="exported MLX weights (spec key layout)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="directory to write both .mlpackage bundles into",
    )
    args = parser.parse_args()
    convert(args.weights, args.out_dir)


if __name__ == "__main__":
    main()
