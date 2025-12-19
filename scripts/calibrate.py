"""Fit probability calibrators using out-of-fold (OOF) predictions.

This script reads a training bundle, fits calibrators on OOF predictions, and
writes a new calibrated bundle so downstream prediction can use calibrated
probabilities.
"""

from __future__ import annotations

import argparse
import pickle
from datetime import datetime
from pathlib import Path

from src.config import load_config, resolve_path
from src.evaluation.calibration import CalibrationMethod, add_calibration_to_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit probability calibration models on OOF preds.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/config.yaml).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help=(
            "Optional explicit bundle path (default: latest training bundle in models dir, "
            "i.e. bundle_<timestamp>.pkl)."
        ),
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["platt", "isotonic"],
        default="isotonic",
        help="Calibration method.",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="ensemble",
        help=(
            "Comma-separated targets in bundle['oof']['preds'] to calibrate " "(default: ensemble)."
        ),
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=15,
        help="Number of bins used for calibration diagnostics (ECE + curves).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Write reliability diagram PNGs into reports/metrics/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output bundle path (default: models/final/bundle_calibrated_<timestamp>.pkl).",
    )
    return parser.parse_args()


def load_latest_bundle(models_dir: Path) -> dict:
    candidates = sorted(models_dir.glob("bundle_[0-9]*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            f"No training bundles found in {models_dir} (expected bundle_<timestamp>.pkl)"
        )
    bundle_path = candidates[-1]
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def _plot_reliability(curve_before, curve_after, *, title: str, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    mean_pred_b = curve_before["mean_pred"]
    frac_pos_b = curve_before["frac_pos"]
    mean_pred_a = curve_after["mean_pred"]
    frac_pos_a = curve_after["frac_pos"]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    ax.plot(mean_pred_b, frac_pos_b, marker="o", label="before")
    ax.plot(mean_pred_a, frac_pos_a, marker="o", label="after")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else load_config()

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    method: CalibrationMethod = args.method  # type: ignore[assignment]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    if args.bundle:
        bundle_path = resolve_path(args.bundle)
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        bundle["_bundle_path"] = str(bundle_path)
    else:
        bundle = load_latest_bundle(models_dir)
        bundle_path = Path(bundle["_bundle_path"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    created_at = timestamp

    add_calibration_to_bundle(
        bundle,
        method=method,
        targets=targets,
        n_bins=args.bins,
        created_at=created_at,
    )

    print(f"Loaded bundle: {bundle_path}")
    print(f"Calibration method: {method}  bins={args.bins}")

    calib_targets = bundle["calibration"]["targets"]
    for target, entry in calib_targets.items():
        before = entry["metrics_before"]
        after = entry["metrics_after"]
        print(
            f"- {target}: log_loss {before['log_loss']:.6f} → {after['log_loss']:.6f} | "
            f"brier {before['brier']:.6f} → {after['brier']:.6f} | "
            f"ece {before['ece']:.6f} → {after['ece']:.6f}"
        )

        if args.plot:
            out_dir = resolve_path("reports/metrics")
            out_path = out_dir / f"calibration_{target}_{timestamp}.png"
            _plot_reliability(
                entry["curve_before"],
                entry["curve_after"],
                title=f"{target} calibration ({method})",
                out_path=out_path,
            )
            print(f"  plot: {out_path}")

    out_path = (
        resolve_path(args.out) if args.out else models_dir / f"bundle_calibrated_{timestamp}.pkl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved calibrated bundle: {out_path}")


if __name__ == "__main__":
    main()
