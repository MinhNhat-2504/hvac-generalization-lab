"""Build the local K4-2 Kaggle draft from its two frozen source artifacts."""

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUND2 = REPO / "experiments/round2"
PROTOCOL = ROUND2 / "k4_needed_early_soon_20261207/protocol.json"
SOURCE = REPO / "reports/scripts/k4_needed_early_soon.py"
DEST = ROUND2 / "k4_p5_20261207/kaggle_draft"
UPSTREAM = "https://www.kaggle.com/code/penguin069/smart-buildings-hot-loop-full-nov14"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    original = REPO / protocol["base_model"]["path"]
    assert sha(original) == protocol["base_model"]["sha256"]
    assert sha(SOURCE) == protocol["source_sha256"][SOURCE.name]
    notebook = json.loads(original.read_text(encoding="utf-8"))
    notebook["metadata"] = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    cells = notebook["cells"]
    gateway = "".join(cells[-1]["source"])
    token = "SmartBuildingsInferenceServer(SubmissionPolicy)"
    assert gateway.count(token) == 1 and "class SubmissionPolicy(SaturatedHotLoopPolicy," in gateway
    wrapper = dict(
        cell_type="code", id="k4-wrapper", metadata={}, execution_count=None, outputs=[],
        source=SOURCE.read_text(encoding="utf-8").splitlines(keepends=True),
    )
    gateway = gateway.replace(token, "SmartBuildingsInferenceServer(make_early_soon(SubmissionPolicy))")
    cells[-1]["source"] = gateway.splitlines(keepends=True)
    cells.insert(len(cells) - 1, wrapper)
    attribution = (
        "# K4-2 cold-arrival prestart (local draft)\n\n"
        f"Based on [Smart Buildings: Hot Loop Full Nov14 by penguin069]({UPSTREAM}). "
        "The upstream description and source credits are retained below, including the "
        "smooth startup reference, Facilities V42 by jazivxt, and Daniel Wu's controllers. "
        "K4-2 adds a causal prestart flag based on the preceding cold arrival.\n"
        f"Frozen base notebook SHA-256: {sha(original)}. "
        f"K4-2 source SHA-256: {sha(SOURCE)}.\n"
        "The upstream notebook reports a sensitivity to the supplied gas-accounting model; "
        "these sensor-based control experiments do not establish physical fuel savings.\n"
    )
    cells.insert(0, dict(cell_type="markdown", metadata={}, source=attribution.splitlines(keepends=True)))
    notebook["nbformat"], notebook["nbformat_minor"] = 4, 5
    for i, cell in enumerate(cells):
        cell["id"] = f"k4-draft-{i:02}"
        if cell["cell_type"] == "code":
            cell["execution_count"], cell["outputs"] = None, []
            compile("".join(cell["source"]), f"notebook-cell-{i}", "exec")

    DEST.mkdir(parents=True, exist_ok=True)
    output = DEST / "k4_2_draft.ipynb"
    output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    receipt = dict(
        status="local_syntax_verified",
        notebook_sha256=sha(output),
        source_notebook_sha256=sha(original),
        wrapper_sha256=sha(SOURCE),
        code_cells=sum(c["cell_type"] == "code" for c in cells),
        p5_protocol_sha256=sha(DEST.parent / "protocol.json"),
        notebook_execution_checked=False,
        uploaded=False,
        submitted=False,
    )
    (DEST / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    build()
