#!/usr/bin/env python3
"""Train and run a shower-origin classifier on CORSIKA and generated-shower files.

Input may be voxel NPZ files with ``ijk``, ``off``, ``t``, and ``q`` arrays
(the corsika_voxel / showerlm format in the starter archive), or sparse NPZ
files with ``xyz`` and ``nphotons`` arrays. Each file is one shower.

Examples
--------
python shower_classifier.py train --corsika data/corsika_voxel --showerlm data/showerlm --model shower_model.joblib
python shower_classifier.py predict --input new_showers --model shower_model.joblib --output predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Geometry and units documented in explore_showers.ipynb.
Z_TOP_M = 50.0
C_M_PER_NS = 0.299792458
GRID_ORIGIN_M = np.array([-10.0, -10.0, 30.0])
GRID_SIZE_M = 20.0
GRID_CELLS = 960
VOXEL_M = GRID_SIZE_M / GRID_CELLS
FEATURE_VERSION = 1
CLASS_NAMES = ("CORSIKA", "ShowerLM")

DEPTH_EDGES_M = np.arange(0.0, 20.0 + 1e-9, 2.0)
RADIUS_EDGES_M = np.r_[0.0, np.geomspace(VOXEL_M, 15.0, 13)]
TIME_EDGES_NS = np.arange(0.0, 80.0 + 1e-9, 2.0)


def _read_shower(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return x, y, depth (m), time since injection (ns), and photon weights."""
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if {"ijk", "off", "t", "q"} <= keys:
                ijk = np.asarray(data["ijk"], dtype=np.int64)
                off = np.asarray(data["off"], dtype=np.float64)
                q = np.asarray(data["q"], dtype=np.float64).reshape(-1)
                t_relative = np.asarray(data["t"], dtype=np.float64).reshape(-1)
                if ijk.ndim != 2 or ijk.shape[1] != 3 or off.shape != ijk.shape:
                    raise ValueError("ijk and off must both have shape (number_of_voxels, 3)")
                if len(q) != len(ijk) or len(t_relative) != len(ijk):
                    raise ValueError("ijk, off, t, and q arrays have inconsistent lengths")
                xyz = GRID_ORIGIN_M + (ijk + 0.5 + off) * VOXEL_M
                depth = Z_TOP_M - xyz[:, 2]
                # Stored t is relative to the light front at the voxel center.
                z_center = GRID_ORIGIN_M[2] + (ijk[:, 2] + 0.5) * VOXEL_M
                time_ns = t_relative + (Z_TOP_M - z_center) / C_M_PER_NS
                x, y = xyz[:, 0], xyz[:, 1]
            elif {"xyz", "nphotons"} <= keys:
                xyz = np.asarray(data["xyz"], dtype=np.float64)
                q = np.asarray(data["nphotons"], dtype=np.float64).reshape(-1)
                if xyz.ndim != 2 or xyz.shape[1] != 3 or len(q) != len(xyz):
                    raise ValueError("xyz must have shape (number_of_voxels, 3) and match nphotons")
                x, y, depth = xyz[:, 0], xyz[:, 1], Z_TOP_M - xyz[:, 2]
                # Sparse-v2 files have no time coordinate, so their time profile is empty.
                time_ns = np.full(len(q), np.nan, dtype=np.float64)
            else:
                raise ValueError(
                    "unrecognized NPZ schema; expected ijk/off/t/q or xyz/nphotons, "
                    f"found keys: {', '.join(sorted(keys))}"
                )
    except Exception as exc:
        raise ValueError(f"Could not read shower {path}: {exc}") from exc

    if not all(np.all(np.isfinite(a)) for a in (x, y, depth, q)):
        raise ValueError(f"{path}: coordinates and photon weights must be finite")
    if np.any(q < 0):
        raise ValueError(f"{path}: photon weights cannot be negative")
    return x, y, depth, time_ns, q


def _mass_hist(values: np.ndarray, weights: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, float]:
    """Photon probability mass in fixed bins, plus fraction captured by the bins."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    total = float(weights[valid].sum())
    hist = np.histogram(values[valid], bins=edges, weights=weights[valid])[0].astype(np.float64)
    captured = float(hist.sum())
    if captured > 0:
        hist /= captured
    return hist, (captured / total if total > 0 else 0.0)


def shower_features(path: Path) -> np.ndarray:
    """Extract a fixed-length, photon-weighted feature vector for one shower."""
    x, y, depth, time_ns, q = _read_shower(path)
    radius = np.hypot(x, y)
    total_photons = float(q.sum())
    n_voxels = int(np.count_nonzero(q > 0))

    depth_mass, depth_coverage = _mass_hist(depth, q, DEPTH_EDGES_M)
    radius_mass, radius_coverage = _mass_hist(radius, q, RADIUS_EDGES_M)
    time_mass, time_coverage = _mass_hist(time_ns, q, TIME_EDGES_NS)

    # Radial shape conditioned on depth. This compares the transverse light
    # profile at successive 2 m depths without confusing shape and light yield.
    joint = np.histogram2d(
        depth,
        radius,
        bins=(DEPTH_EDGES_M, RADIUS_EDGES_M),
        weights=q,
    )[0].astype(np.float64)
    row_total = joint.sum(axis=1, keepdims=True)
    radial_by_depth = np.divide(joint, row_total, out=np.zeros_like(joint), where=row_total > 0)
    depth_occupancy = row_total.reshape(-1) / total_photons if total_photons > 0 else np.zeros(len(DEPTH_EDGES_M) - 1)

    scalars = np.array(
        [
            np.log10(total_photons + 1.0),
            np.log10(n_voxels + 1.0),
            depth_coverage,
            radius_coverage,
            time_coverage,
        ],
        dtype=np.float64,
    )
    features = np.concatenate((scalars, depth_mass, depth_occupancy, radius_mass, time_mass, radial_by_depth.ravel()))
    if not np.all(np.isfinite(features)):
        raise ValueError(f"Feature extraction produced non-finite values for {path}")
    return features


def _files(path_text: str, recursive: bool = True) -> list[Path]:
    path = Path(path_text).expanduser()
    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(f"Expected an NPZ shower file: {path}")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input path does not exist: {path}")
    found = path.rglob("*.npz") if recursive else path.glob("*.npz")
    files = sorted(p for p in found if p.is_file())
    if not files:
        raise ValueError(f"No .npz shower files found in {path}")
    return files


def _extract(files: list[Path]) -> np.ndarray:
    return np.vstack([shower_features(path) for path in files])


def _classifier(c_value: float):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, class_weight="balanced", max_iter=5000, solver="lbfgs"),
    )


def train(args: argparse.Namespace) -> int:
    corsika_files = _files(args.corsika, recursive=not args.no_recursive)
    showerlm_files = _files(args.showerlm, recursive=not args.no_recursive)
    files = corsika_files + showerlm_files
    labels = np.r_[np.zeros(len(corsika_files), dtype=np.int64), np.ones(len(showerlm_files), dtype=np.int64)]
    print(f"Loading features for {len(corsika_files)} CORSIKA and {len(showerlm_files)} ShowerLM showers...")
    X = _extract(files)

    min_class_count = min(len(corsika_files), len(showerlm_files))
    folds = min(args.folds, min_class_count)
    if folds >= 2:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
        predicted = cross_val_predict(_classifier(args.c), X, labels, cv=cv, method="predict")
        print(f"\n{folds}-fold stratified cross-validation (split by shower):")
        print(f"Accuracy:          {accuracy_score(labels, predicted):.3f}")
        print(f"Balanced accuracy: {balanced_accuracy_score(labels, predicted):.3f}")
        print("Confusion matrix (rows=true, columns=predicted; CORSIKA, ShowerLM):")
        print(confusion_matrix(labels, predicted, labels=[0, 1]))
        print(classification_report(labels, predicted, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))
    else:
        print("Skipping cross-validation: need at least two showers in each class.")

    model = _classifier(args.c).fit(X, labels)
    payload = {
        "feature_version": FEATURE_VERSION,
        "class_names": CLASS_NAMES,
        "estimator": model,
        "n_features": X.shape[1],
        "training_files": [str(p.resolve()) for p in files],
    }
    output = Path(args.model).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output)
    print(f"\nSaved fitted model to {output.resolve()}")
    return 0


def predict(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = joblib.load(Path(args.model).expanduser())
    if payload.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Model feature version does not match this script")
    files = _files(args.input, recursive=not args.no_recursive)
    X = _extract(files)
    if X.shape[1] != payload["n_features"]:
        raise ValueError("Extracted features do not match the saved model")
    estimator = payload["estimator"]
    classes = list(payload["class_names"])
    predicted = estimator.predict(X)
    probabilities = estimator.predict_proba(X)

    out = sys.stdout if args.output == "-" else open(args.output, "w", newline="", encoding="utf-8")
    try:
        writer = csv.writer(out)
        writer.writerow(["file", "predicted_class", *[f"probability_{name}" for name in classes]])
        for path, label, row in zip(files, predicted, probabilities):
            writer.writerow([str(path), classes[int(label)], *[f"{p:.8g}" for p in row]])
    finally:
        if out is not sys.stdout:
            out.close()
    if args.output != "-":
        print(f"Wrote predictions for {len(files)} showers to {Path(args.output).resolve()}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify showers as CORSIKA or ShowerLM from per-shower NPZ files.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="cross-validate and fit a classifier")
    p_train.add_argument("--corsika", required=True, help="CORSIKA directory or NPZ file")
    p_train.add_argument("--showerlm", required=True, help="ShowerLM directory or NPZ file")
    p_train.add_argument("--model", required=True, help="output joblib model path")
    p_train.add_argument("--folds", type=int, default=5, help="maximum stratified CV folds (default: 5)")
    p_train.add_argument("--c", type=float, default=0.1, help="inverse regularization strength (default: 0.1)")
    p_train.add_argument("--seed", type=int, default=7, help="cross-validation random seed")
    p_train.add_argument("--no-recursive", action="store_true", help="read only files directly inside each directory")
    p_train.set_defaults(func=train)

    p_predict = subparsers.add_parser("predict", help="classify one or more previously unseen showers")
    p_predict.add_argument("--input", required=True, help="directory of NPZ files or one NPZ file")
    p_predict.add_argument("--model", required=True, help="model produced by the train command")
    p_predict.add_argument("--output", default="-", help="CSV output path; default writes to stdout")
    p_predict.add_argument("--no-recursive", action="store_true", help="read only files directly inside the input directory")
    p_predict.set_defaults(func=predict)
    return parser


def main() -> int:
    args = make_parser().parse_args()
    if getattr(args, "folds", 1) < 2:
        raise SystemExit("--folds must be at least 2")
    if getattr(args, "c", 1.0) <= 0:
        raise SystemExit("--c must be positive")
    try:
        return args.func(args)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

