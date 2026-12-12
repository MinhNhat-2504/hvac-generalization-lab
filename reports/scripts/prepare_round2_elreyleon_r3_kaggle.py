"""Build a local Kaggle draft for the locked M1+R3 controller from the P6 layout."""
from hashlib import sha256
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
ROUND2 = REPO / "experiments/round2"
P6_PACKAGE = ROUND2 / "elreyleon_p6_20261208/kaggle_push"
R3_RUN = ROUND2 / "elreyleon_r3_20261209"
SLUG = "sb26-elreyleon-guard-m1-r3"
GUARDS = "reports/scripts/elreyleon_guards.py"
R3 = "reports/scripts/elreyleon_guards_r3.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def source(cell):
    return "".join(cell["source"])


def code_cell(cell_id, text):
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def main():
    protocol_path = R3_RUN / "protocol.json"
    protocol = read_json(protocol_path)
    base = protocol["elreyleon"]
    pinned = {base["path"]: base["sha256"], **protocol["sources"]}
    for path, expected in pinned.items():
        if digest(REPO / path) != expected:
            raise ValueError(f"Locked source has changed: {path}")

    template_path = P6_PACKAGE / "submission.ipynb"
    template = read_json(template_path)
    template_cells = template["cells"]
    original = read_json(REPO / base["path"])["cells"]
    guards = (REPO / GUARDS).read_text(encoding="utf-8")
    if len(template_cells) != 7 or len(original) != 4:
        raise ValueError("Unexpected P6 or upstream notebook layout")
    for template_cell, original_cell in zip(template_cells[1:4], original[:3]):
        if template_cell["cell_type"] != original_cell["cell_type"] or source(template_cell) != source(original_cell):
            raise ValueError("P6 attribution, setup or controller differs from locked upstream notebook")
    policy = source(template_cells[4])
    if not source(original[3]).startswith(policy) or source(template_cells[5]) != guards:
        raise ValueError("Unexpected P6 policy or guard cell")

    r3 = (REPO / R3).read_text(encoding="utf-8")
    guard_import = "import elreyleon_guards as guards"
    if r3.count(guard_import) != 1:
        raise ValueError("Expected one locked guard import in R3")
    # Capture the P6 guard factory before the R3 cell declares its own factory.
    inline_guards = "from types import SimpleNamespace\n\nguards = SimpleNamespace(make=make, CONFIRM_STEPS=CONFIRM_STEPS)"
    r3 = r3.replace(guard_import, inline_guards)

    gateway = source(template_cells[6])
    p6_factory = "make(SubmissionPolicy, ('M1', 'R2'))"
    if gateway.count(p6_factory) != 1 or gateway.count(".run(") != 1:
        raise ValueError("Unexpected P6 gateway cell")
    gateway = gateway.replace(p6_factory, "make(SubmissionPolicy)")
    intro = (
        "# SB26 elreyleon + transfer guards (M1 + R3)\n\n"
        "Base: [public elreyleon notebook](https://www.kaggle.com/code/elreyleon/alifeofavibecoder). "
        "This draft uses the P6 competition setup and the locked M1+R3 factory. "
        "R3 defers release without testing the estimated load drop. "
        "Prepared locally for syntax review. P7 selection and packaged runtime parity are separate checks.\n"
    )
    cells = [
        {"cell_type": "markdown", "id": "r3-intro", "metadata": {}, "source": intro.splitlines(keepends=True)},
        *template_cells[1:4],
        code_cell("submission-policy", policy),
        code_cell("locked-base-guards", guards),
        code_cell("locked-r3", r3),
        code_cell("r3-gateway", gateway),
    ]
    if len({cell["id"] for cell in cells}) != len(cells):
        raise ValueError("Notebook cell IDs are not unique")
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            compile(source(cell), f"<{cell['id']}>", "exec")

    metadata_path = P6_PACKAGE / "kernel-metadata.json"
    metadata = read_json(metadata_path)
    metadata.update(
        id=f"mnhat2504/{SLUG}",
        title=SLUG,
        is_private=True,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=False,
        competition_sources=["neurips-2026-smart-buildings"],
        dataset_sources=[],
        kernel_sources=[],
        model_sources=[],
    )
    output = R3_RUN / "kaggle_push"
    output.mkdir(exist_ok=True)
    notebook_path = output / metadata["code_file"]
    write_json(notebook_path, dict(template, cells=cells))
    metadata_output = output / metadata_path.name
    write_json(metadata_output, metadata)
    write_json(output / "package_preparation.json", {
        "protocol_sha256": digest(protocol_path),
        "pinned_source_sha256": pinned,
        "p6_template_sha256": digest(template_path),
        "p6_metadata_sha256": digest(metadata_path),
        "artifacts_sha256": {path.name: digest(path) for path in (notebook_path, metadata_output)},
        "compiled_code_cells": sum(cell["cell_type"] == "code" for cell in cells),
        "runtime_parity_verified": False,
        "selection_criteria": protocol["criteria"],
        "kaggle_choice": protocol["kaggle_choice"],
        "uploaded": False,
        "submitted": False,
    })
    print(f"Prepared local draft at {output}")


if __name__ == "__main__":
    main()
