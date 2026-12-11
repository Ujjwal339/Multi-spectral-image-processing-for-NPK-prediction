
#!/usr/bin/env python3
"""
Export Soil NPK CNN to ONNX without retraining.

- Loads Fold 1 from the existing checkpoint.
- Exports N, P and K models.
- Replaces AdaptiveAvgPool1d(16) with a fixed-bin equivalent.
- Checks PyTorch vs ONNX Runtime numerical equivalence.
- Benchmarks CPU inference latency.
- Does not modify the checkpoint.

IMPORTANT:
The pooling replacement is accepted only if the numerical parity test passes.
"""

from pathlib import Path
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

CHECKPOINT = Path("FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt")
OUTPUT_DIR = Path("onnx_export")

FOLD_INDEX = 0
SPECTRAL_LENGTH = 4200
OPSET = 17

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100

# Numerical comparison tolerances.
ATOL = 1e-4
RTOL = 1e-4

torch.set_num_threads(1)
DEVICE = torch.device("cpu")


# ------------------------------------------------------------
# Model architecture
# ------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=5, dropout=0.0):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(
                channels, channels,
                kernel_size=kernel,
                padding=kernel // 2,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(
                channels, channels,
                kernel_size=kernel,
                padding=kernel // 2,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class TargetCNN(nn.Module):
    def __init__(
        self,
        aux_size,
        output_size=1,
        bounded_output=False,
        output_bound=3.5,
    ):
        super().__init__()

        self.bounded_output = bool(bounded_output)
        self.output_bound = float(output_bound)

        self.spec_net = nn.Sequential(
            nn.Conv1d(
                2, 32,
                kernel_size=11,
                stride=2,
                padding=5,
                bias=False,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            ResidualBlock(32, kernel=5, dropout=0.05),

            nn.Conv1d(
                32, 64,
                kernel_size=5,
                stride=2,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            ResidualBlock(64, kernel=5, dropout=0.05),

            nn.Conv1d(
                64, 128,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            ResidualBlock(128, kernel=3, dropout=0.05),

            # This is replaced below for ONNX export.
            nn.AdaptiveAvgPool1d(16),

            nn.Flatten(),

            nn.Linear(128 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )

        self.aux_net = nn.Sequential(
            nn.Linear(aux_size, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(96, 48),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Linear(256 + 48, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),

            nn.Linear(128, output_size),
        )

    def forward(self, spec, aux):
        spec_features = self.spec_net(spec)
        aux_features = self.aux_net(aux)

        out = self.head(
            torch.cat([spec_features, aux_features], dim=1)
        )

        if self.bounded_output:
            out = torch.tanh(out) * self.output_bound

        return out


# ------------------------------------------------------------
# ONNX-friendly fixed-bin pooling
# ------------------------------------------------------------

class FixedBinAveragePool1d(nn.Module):
    """
    Adaptive average pooling for the fixed input length used here.

    For input length 263 and output length 16, adaptive average pooling
    uses bins with boundaries floor(i * 263 / 16) and ceil((i+1) * 263 / 16).

    This implementation explicitly reproduces those bins. It uses
    slicing and mean operations, which are exportable to ONNX.

    This is deliberately fixed to the expected feature length.
    """

    def __init__(self, output_size=16, input_length=263):
        super().__init__()

        self.output_size = int(output_size)
        self.input_length = int(input_length)

        if self.input_length <= 0 or self.output_size <= 0:
            raise ValueError("Pooling dimensions must be positive.")

    def forward(self, x):
        # Expected x shape: [batch, channels, 263]
        outputs = []

        for i in range(self.output_size):
            start = (i * self.input_length) // self.output_size
            end = (
                (i + 1) * self.input_length
                + self.output_size - 1
            ) // self.output_size

            outputs.append(x[..., start:end].mean(dim=-1, keepdim=True))

        return torch.cat(outputs, dim=-1)


def replace_adaptive_pool(model):
    """
    Replace the adaptive pooling layer after loading the original weights.
    The pooling layer has no learned parameters.
    """
    for module in model.modules():
        if isinstance(module, nn.Sequential):
            for i, child in enumerate(module):
                if isinstance(child, nn.AdaptiveAvgPool1d):
                    output_size = child.output_size

                    if isinstance(output_size, tuple):
                        output_size = output_size[0]

                    if int(output_size) != 16:
                        raise RuntimeError(
                            f"Unexpected adaptive pool output: {output_size}"
                        )

                    module[i] = FixedBinAveragePool1d(
                        output_size=16,
                        input_length=263,
                    )

    return model


# ------------------------------------------------------------
# Checkpoint loading
# ------------------------------------------------------------

def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path.resolve()}"
        )

    print(f"Loading trusted checkpoint: {path.resolve()}")

    # Only use weights_only=False for a checkpoint you trust.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint root is not a dictionary.")

    if "models_by_fold" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'models_by_fold'."
        )

    folds = checkpoint["models_by_fold"]

    if not isinstance(folds, (list, tuple)):
        raise TypeError("'models_by_fold' is not a list or tuple.")

    if not 0 <= FOLD_INDEX < len(folds):
        raise IndexError(
            f"Fold index {FOLD_INDEX} is invalid; "
            f"checkpoint has {len(folds)} folds."
        )

    pipeline = checkpoint.get("pipeline_version", "not recorded")

    print(f"Pipeline version: {pipeline}")
    print(f"Number of folds: {len(folds)}")

    return checkpoint, folds[FOLD_INDEX]


# ------------------------------------------------------------
# Build target model
# ------------------------------------------------------------

def build_target_model(target, fold):
    if "models" not in fold:
        raise KeyError("Fold has no 'models' dictionary.")

    models = fold["models"]

    if target not in models:
        raise KeyError(f"Target {target} not present in this fold.")

    cfg = models[target]

    aux_size = int(cfg["aux_size"])

    # The stored config confirms these values for your checkpoint.
    bounded = bool(cfg.get("k_output_bounded", False))

    bound_value = cfg.get("k_output_bound_standardized", 3.5)
    if bound_value is None:
        bound_value = 3.5

    bound = float(bound_value)

    model = TargetCNN(
        aux_size=aux_size,
        output_size=1,
        bounded_output=bounded,
        output_bound=bound,
    )

    state_dict = cfg.get("state_dict")
    if state_dict is None:
        raise KeyError(f"{target}: missing state_dict.")

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Check all learned tensors before export.
    for name, tensor in model.state_dict().items():
        if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"{target}: non-finite checkpoint tensor: {name}"
            )

    # Original model: run first, before replacing pooling.
    original_model = model

    # Export model: same weights, ONNX-friendly pooling implementation.
    export_model = TargetCNN(
        aux_size=aux_size,
        output_size=1,
        bounded_output=bounded,
        output_bound=bound,
    )
    export_model.load_state_dict(state_dict, strict=True)
    export_model.eval()
    replace_adaptive_pool(export_model)

    return original_model, export_model, aux_size


# ------------------------------------------------------------
# Numerical equivalence test
# ------------------------------------------------------------

def test_pooling_equivalence():
    print("\nTesting adaptive pooling replacement...")

    torch.manual_seed(2026)

    original_pool = nn.AdaptiveAvgPool1d(16).eval()
    replacement_pool = FixedBinAveragePool1d(
        output_size=16,
        input_length=263,
    ).eval()

    x = torch.randn(2, 128, 263)

    with torch.no_grad():
        y_original = original_pool(x)
        y_replacement = replacement_pool(x)

    max_error = (
        y_original - y_replacement
    ).abs().max().item()

    print(f"Pooling maximum absolute error: {max_error:.10g}")

    if not torch.allclose(
        y_original,
        y_replacement,
        atol=ATOL,
        rtol=RTOL,
    ):
        raise RuntimeError(
            "Pooling replacement is not equivalent. "
            "No ONNX model will be accepted."
        )

    print("Pooling replacement: PASS")


def check_model_equivalence(target, original, replacement, aux_size):
    torch.manual_seed(1234)

    spec = torch.randn(
        1, 2, SPECTRAL_LENGTH, dtype=torch.float32
    )
    aux = torch.randn(1, aux_size, dtype=torch.float32)

    with torch.no_grad():
        expected = original(spec, aux).cpu().numpy()
        actual = replacement(spec, aux).cpu().numpy()

    max_error = float(np.max(np.abs(expected - actual)))
    print(f"{target}: PyTorch pooling-replacement max error = {max_error:.10g}")

    if not np.allclose(expected, actual, atol=ATOL, rtol=RTOL):
        raise RuntimeError(
            f"{target}: replacement model differs from original model. "
            "Export refused."
        )

    print(f"{target}: replacement model equivalence PASS")

    return spec, aux, expected


# ------------------------------------------------------------
# ONNX export and runtime validation
# ------------------------------------------------------------

def export_target(target, original, export_model, aux_size, output_dir):
    spec, aux, expected = check_model_equivalence(
        target, original, export_model, aux_size
    )

    output_path = output_dir / f"npk_{target.lower()}_fold1.onnx"

    print(f"Exporting: {output_path}")

    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (spec, aux),
            str(output_path),
            export_params=True,
            opset_version=OPSET,
            do_constant_folding=True,
            input_names=["spectra", "auxiliary"],
            output_names=["prediction"],
            dynamic_axes={
                "spectra": {0: "batch_size"},
                "auxiliary": {0: "batch_size"},
                "prediction": {0: "batch_size"},
            },
            dynamo=False,
        )

    # Structural ONNX validation.
    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    print(f"{target}: ONNX checker PASS")

    # CPU ONNX Runtime validation.
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(output_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    feeds = {
        "spectra": spec.cpu().numpy().astype(np.float32),
        "auxiliary": aux.cpu().numpy().astype(np.float32),
    }

    actual = session.run(["prediction"], feeds)[0]

    max_error = float(np.max(np.abs(expected - actual)))
    print(f"{target}: ONNX max absolute error = {max_error:.10g}")

    if not np.allclose(expected, actual, atol=ATOL, rtol=RTOL):
        raise RuntimeError(
            f"{target}: ONNX Runtime differs from PyTorch. "
            "Do not deploy this file."
        )

    print(f"{target}: ONNX Runtime parity PASS")

    # Warm-up.
    for _ in range(WARMUP_RUNS):
        session.run(["prediction"], feeds)

    # Latency benchmark.
    timings_ms = []

    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        session.run(["prediction"], feeds)
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    timings_ms = np.asarray(timings_ms)

    model_size_mb = output_path.stat().st_size / (1024 * 1024)

    result = {
        "target": target,
        "file": str(output_path),
        "size_mb": model_size_mb,
        "mean_ms": float(np.mean(timings_ms)),
        "median_ms": float(np.median(timings_ms)),
        "p95_ms": float(np.percentile(timings_ms, 95)),
        "max_abs_error": max_error,
        "status": "PASS",
    }

    print(f"{target}: model size = {model_size_mb:.3f} MB")
    print(f"{target}: mean CPU latency = {result['mean_ms']:.3f} ms")
    print(f"{target}: median CPU latency = {result['median_ms']:.3f} ms")
    print(f"{target}: p95 CPU latency = {result['p95_ms']:.3f} ms")

    return result


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SOIL NPK CNN -> ONNX EXPORT")
    print("=" * 72)
    print(f"PyTorch: {torch.__version__}")
    print(f"ONNX: {onnx.__version__}")
    print(f"ONNX Runtime: {ort.__version__}")
    print(f"Checkpoint: {CHECKPOINT.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print(f"Fold index: {FOLD_INDEX} (Fold {FOLD_INDEX + 1})")
    print(f"Spectral length: {SPECTRAL_LENGTH}")
    print(f"ONNX opset: {OPSET}")

    _, fold = load_checkpoint(CHECKPOINT)

    # First prove that the pooling replacement matches PyTorch.
    test_pooling_equivalence()

    results = []
    failures = []

    for target in ("N", "P", "K"):
        print("\n" + "=" * 72)
        print(f"TARGET {target}")
        print("=" * 72)

        try:
            original_model, export_model, aux_size = build_target_model(
                target, fold
            )

            print(f"Auxiliary input size: {aux_size}")
            print(
                "Bounded output:",
                export_model.bounded_output,
                "Output bound:",
                export_model.output_bound,
            )

            result = export_target(
                target,
                original_model,
                export_model,
                aux_size,
                OUTPUT_DIR,
            )
            results.append(result)

        except Exception as exc:
            message = f"{target}: {type(exc).__name__}: {exc}"
            failures.append(message)
            print(f"ERROR: {message}")
            traceback.print_exc()
            print("Continuing with remaining targets.")

    summary_path = OUTPUT_DIR / "export_summary.txt"

    with summary_path.open("w", encoding="utf-8") as f:
        f.write("SOIL NPK CNN ONNX EXPORT SUMMARY\n")
        f.write("=" * 60 + "\n")
        f.write(f"Checkpoint: {CHECKPOINT.resolve()}\n")
        f.write(f"Fold: {FOLD_INDEX + 1}\n\n")

        for item in results:
            f.write(
                f"{item['target']}: {item['status']}, "
                f"size={item['size_mb']:.3f} MB, "
                f"mean={item['mean_ms']:.3f} ms, "
                f"median={item['median_ms']:.3f} ms, "
                f"p95={item['p95_ms']:.3f} ms, "
                f"max_abs_error={item['max_abs_error']:.10g}\n"
            )

        if failures:
            f.write("\nFAILURES\n")
            for failure in failures:
                f.write(f"- {failure}\n")

    print("\n" + "=" * 72)
    print("EXPORT SUMMARY")
    print("=" * 72)

    for item in results:
        print(
            f"{item['target']}: {item['status']} | "
            f"{item['size_mb']:.3f} MB | "
            f"mean {item['mean_ms']:.3f} ms | "
            f"p95 {item['p95_ms']:.3f} ms"
        )

    if failures:
        print("\nFailed targets:")
        for failure in failures:
            print(" -", failure)

    print(f"\nSummary saved to: {summary_path.resolve()}")

    if failures or len(results) != 3:
        raise SystemExit(
            "Export incomplete. Review the errors before deployment."
        )

    print("\nAll three models exported and passed numerical checks.")


if __name__ == "__main__":
    main()

