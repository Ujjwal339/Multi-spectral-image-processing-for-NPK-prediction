
#!/usr/bin/env python3
"""
Diagnose non-finite outputs in the existing Soil NPK CNN checkpoint.

Checks:
1. Checkpoint and target configuration
2. Non-finite model parameters and buffers
3. BatchNorm running statistics
4. Layer-by-layer activation finiteness
5. Spectral branch, auxiliary branch, and final output

No retraining. No checkpoint modification.
"""

from pathlib import Path
import sys
import traceback

import torch
import torch.nn as nn


# ============================================================
# Configuration
# ============================================================

CHECKPOINT = Path("FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt")
FOLD_INDEX = 0                  # Fold 1
TARGETS = ("N", "P", "K")
SPECTRAL_LENGTH = 4200
RANDOM_SEED = 1234


# ============================================================
# Model architecture: matches the saved CNN architecture
# ============================================================

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=5, dropout=0.0):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel,
                padding=kernel // 2,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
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


# ============================================================
# Diagnostic utilities
# ============================================================

def finite_tensor(tensor):
    return bool(torch.isfinite(tensor).all().item())


def tensor_summary(tensor):
    if not torch.is_tensor(tensor):
        return f"type={type(tensor).__name__}"

    finite = torch.isfinite(tensor)
    finite_count = int(finite.sum().item())
    total = tensor.numel()

    if finite_count == 0:
        return (
            f"shape={tuple(tensor.shape)}, "
            f"finite=0/{total}, no finite values"
        )

    values = tensor[finite]

    return (
        f"shape={tuple(tensor.shape)}, "
        f"finite={finite_count}/{total}, "
        f"min={values.min().item():.6g}, "
        f"max={values.max().item():.6g}"
    )


def check_state_dict(state_dict):
    bad = []

    for name, value in state_dict.items():
        if torch.is_tensor(value) and not finite_tensor(value):
            bad.append(name)

    return bad


def check_model_parameters_and_buffers(model):
    bad_parameters = []

    for name, parameter in model.named_parameters():
        if not finite_tensor(parameter):
            bad_parameters.append(name)

    bad_buffers = []

    for name, buffer in model.named_buffers():
        if buffer.is_floating_point() and not finite_tensor(buffer):
            bad_buffers.append(name)

    return bad_parameters, bad_buffers


def check_batchnorm(model):
    problems = []

    print("\nBatchNorm statistics:")

    for name, module in model.named_modules():
        if not isinstance(module, nn.BatchNorm1d):
            continue

        rv = module.running_var
        rm = module.running_mean

        var_finite = finite_tensor(rv)
        mean_finite = finite_tensor(rm)

        var_min = (
            rv.min().item()
            if rv.numel() and var_finite
            else float("nan")
        )

        print(
            f"  {name}: "
            f"running_var_min={var_min:.8g}, "
            f"variance_finite={var_finite}, "
            f"mean_finite={mean_finite}"
        )

        if not var_finite:
            problems.append(f"{name}.running_var is non-finite")

        if not mean_finite:
            problems.append(f"{name}.running_mean is non-finite")

        if var_finite and (rv < 0).any().item():
            problems.append(f"{name}.running_var contains negative values")

    return problems


def register_layer_hooks(model, prefix):
    handles = []
    layer_results = []

    interesting_types = (
        nn.Conv1d,
        nn.BatchNorm1d,
        nn.Linear,
        nn.AdaptiveAvgPool1d,
    )

    def make_hook(name):
        def hook(module, inputs, output):
            if not torch.is_tensor(output):
                return

            ok = finite_tensor(output)
            record = {
                "name": name,
                "finite": ok,
                "shape": tuple(output.shape),
            }
            layer_results.append(record)

            status = "OK" if ok else "NON-FINITE"

            print(
                f"  [{status}] {prefix}.{name}: "
                f"{tensor_summary(output)}"
            )

        return hook

    for name, module in model.named_modules():
        if name and isinstance(module, interesting_types):
            handles.append(
                module.register_forward_hook(make_hook(name))
            )

    return handles, layer_results


# ============================================================
# Load checkpoint
# ============================================================

def load_pipeline():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT.resolve()}\n"
            "Run this script from the directory containing the checkpoint "
            "or change CHECKPOINT at the top of this script."
        )

    print(f"Loading checkpoint: {CHECKPOINT.resolve()}")

    # Only use weights_only=False with a checkpoint you trust.
    pipeline = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(pipeline, dict):
        raise TypeError(
            f"Expected a dictionary, got {type(pipeline).__name__}"
        )

    if "models_by_fold" not in pipeline:
        raise KeyError(
            "Missing 'models_by_fold'. "
            f"Available keys: {list(pipeline.keys())}"
        )

    folds = pipeline["models_by_fold"]

    if FOLD_INDEX >= len(folds):
        raise IndexError(
            f"Fold index {FOLD_INDEX} unavailable; "
            f"checkpoint has {len(folds)} folds."
        )

    return pipeline, folds[FOLD_INDEX]


# ============================================================
# Diagnose a single target
# ============================================================

def diagnose_target(target, fold):
    print("\n" + "=" * 72)
    print(f"TARGET {target}")
    print("=" * 72)

    config = fold["models"][target]
    state_dict = config["state_dict"]

    aux_size = int(config["aux_size"])

    # Correctly handle absent or None bounds for N and P.
    bounded = bool(config.get("k_output_bounded") or False)

    raw_bound = config.get("k_output_bound_standardized")
    if raw_bound is None:
        raw_bound = 3.5

    output_bound = float(raw_bound)

    print(f"Fold: {fold.get('fold', FOLD_INDEX + 1)}")
    print(f"Auxiliary input size: {aux_size}")
    print(f"Bounded output enabled: {bounded}")
    print(f"Output bound: {output_bound}")

    bad_state = check_state_dict(state_dict)

    print(
        "Non-finite checkpoint state tensors:",
        bad_state if bad_state else "None",
    )

    model = TargetCNN(
        aux_size=aux_size,
        output_size=1,
        bounded_output=bounded,
        output_bound=output_bound,
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    bad_parameters, bad_buffers = (
        check_model_parameters_and_buffers(model)
    )

    print(
        "Non-finite model parameters:",
        bad_parameters if bad_parameters else "None",
    )
    print(
        "Non-finite model buffers:",
        bad_buffers if bad_buffers else "None",
    )

    bn_problems = check_batchnorm(model)

    # Hook each model layer to identify the first non-finite activation.
    handles, layer_results = register_layer_hooks(model, target)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(RANDOM_SEED)

    spec = torch.randn(
        1, 2, SPECTRAL_LENGTH,
        generator=generator,
        dtype=torch.float32,
    )

    aux = torch.randn(
        1, aux_size,
        generator=generator,
        dtype=torch.float32,
    )

    print("\nInput checks:")
    print("  Spectral input:", tensor_summary(spec))
    print("  Auxiliary input:", tensor_summary(aux))

    print("\nForward pass:")

    output = None
    forward_error = None

    try:
        with torch.inference_mode():
            # Test spectral branch independently.
            with torch.inference_mode():
                spec_features = model.spec_net(spec)

            print("\nSpectral branch result:")
            print(" ", tensor_summary(spec_features))

            # Test auxiliary branch independently.
            with torch.inference_mode():
                aux_features = model.aux_net(aux)

            print("\nAuxiliary branch result:")
            print(" ", tensor_summary(aux_features))

            # Full model forward pass.
            output = model(spec, aux)

            print("\nFinal prediction:")
            print(" ", tensor_summary(output))
            print("  Output finite:", finite_tensor(output))

    except Exception as exc:
        forward_error = exc
        print("\nFORWARD PASS FAILED:")
        print(f"  {type(exc).__name__}: {exc}")
        traceback.print_exc()

    finally:
        for handle in handles:
            handle.remove()

    nonfinite_layers = [
        item["name"]
        for item in layer_results
        if not item["finite"]
    ]

    print("\nTarget diagnosis summary:")
    print("  Non-finite checkpoint tensors:", len(bad_state))
    print("  Non-finite parameters:", len(bad_parameters))
    print("  Non-finite buffers:", len(bad_buffers))
    print("  BatchNorm issues:", bn_problems or "None")
    print(
        "  Non-finite layer activations:",
        nonfinite_layers if nonfinite_layers else "None",
    )

    if forward_error is not None:
        print("  Forward pass: FAILED")
    elif output is not None and finite_tensor(output):
        print("  Forward pass: PASS — finite output")
    else:
        print("  Forward pass: FAIL — non-finite output")

    return {
        "target": target,
        "aux_size": aux_size,
        "bad_state": bad_state,
        "bad_parameters": bad_parameters,
        "bad_buffers": bad_buffers,
        "batchnorm_problems": bn_problems,
        "nonfinite_layers": nonfinite_layers,
        "output_finite": (
            output is not None and finite_tensor(output)
        ),
        "forward_error": (
            repr(forward_error) if forward_error is not None else None
        ),
    }


# ============================================================
# Main
# ============================================================

def main():
    torch.set_num_threads(1)
    torch.manual_seed(RANDOM_SEED)

    print("=" * 72)
    print("SOIL NPK CNN NON-FINITE DIAGNOSTIC")
    print("=" * 72)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Fold index: {FOLD_INDEX}")
    print(f"Spectral input length: {SPECTRAL_LENGTH}")

    pipeline, fold = load_pipeline()

    print(f"Number of folds: {len(pipeline['models_by_fold'])}")
    print(f"Pipeline version: {pipeline.get('version', 'not recorded')}")
    print(f"Input mode: {pipeline.get('input_mode', 'not recorded')}")

    results = []

    for target in TARGETS:
        try:
            results.append(diagnose_target(target, fold))
        except Exception as exc:
            print(
                f"\nTARGET {target} DIAGNOSTIC FAILED: "
                f"{type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    print("\n" + "=" * 72)
    print("OVERALL SUMMARY")
    print("=" * 72)

    for result in results:
        print(
            f"{result['target']}: "
            f"output_finite={result['output_finite']}, "
            f"nonfinite_layers={result['nonfinite_layers']}, "
            f"forward_error={result['forward_error']}"
        )

    print("\nDiagnostic finished. No weights were changed.")


if __name__ == "__main__":
    main()

