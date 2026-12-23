# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the package may import, beyond what lint-imports keeps:

- no file imports TAO's own packages, by an import statement or by name in a string (a lazy load): the
  deploy code KHAI ships is its own;
- the ops never import PyTorch: the deploy image has none;
- TensorRT and pycuda reach the ops only through the lazy loader (``khai.core.cv.loading``), never an
  import statement, so importing the ops needs neither (the deployment steps are khai's, and khai's
  gear tests keep TensorRT and pycuda out of them);
- nothing uses ``pycuda.autoinit``, which makes a context at import and leaves it current.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAO = "nvidia" + "_tao"  # spelled apart so this file does not name it itself
AUTOINIT = "pycuda." + "autoinit"
GPU_LIBRARIES = ("tensorrt", "pycuda")


def _sources(*folders):
    for folder in folders:
        yield from sorted((ROOT / folder).rglob("*.py"))


def _imported(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _strings(tree):
    """The string literals that are not docstrings (prose may name what the code must not do)."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.value


def _within(name, package):
    return name == package or name.startswith(package + ".")


def _offenders(folders, check):
    found = []
    for source in _sources(*folders):
        tree = ast.parse(source.read_text())
        found += [f"{source.relative_to(ROOT)}: {item[:60]!r}" for item in check(tree)]
    return found


def test_no_file_imports_or_names_a_tao_package():
    def check(tree):
        yield from (name for name in _imported(tree) if name.startswith(TAO))
        yield from (text for text in _strings(tree) if TAO in text)

    assert _offenders(("ops", "tests"), check) == []


def test_the_ops_never_import_torch():
    def check(tree):
        yield from (name for name in _imported(tree) if _within(name, "torch"))
        yield from (text for text in _strings(tree) if _within(text.partition(":")[0], "torch"))

    assert _offenders(("ops",), check) == []


def test_tensorrt_and_pycuda_reach_the_ops_only_through_the_lazy_loader():
    def check(tree):
        yield from (name for name in _imported(tree) for library in GPU_LIBRARIES if _within(name, library))

    assert _offenders(("ops",), check) == []


def test_nothing_uses_pycuda_autoinit():
    def check(tree):
        yield from (name for name in _imported(tree) if name == AUTOINIT)
        yield from (text for text in _strings(tree) if AUTOINIT in text)

    assert _offenders(("ops", "tests"), check) == []


MODEL_IDS = ("siglip", "dinov3", "segformer", "oneformer", "mask-grounding-dino")


def test_no_source_names_a_model_id():
    """The deploy image compiles whatever export.json says: no catalog model id (nor a family prefix like
    ``siglip``) may appear in its source — the export is the whole interface.
    """
    def check(tree):
        yield from (text for text in _strings(tree) for model in MODEL_IDS if model in text)

    offenders = _offenders(("ops",), check)
    for source in (ROOT / "contracts.py", ROOT / "engine.py"):
        offenders += [f"{source.name}: {item[:60]!r}" for item in check(ast.parse(source.read_text()))]
    assert offenders == []
