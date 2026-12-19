"""One hypothesis: localize M1 feedback to zones; preserve R2 and plant search.

The original dispatch AST changes only the two comfort-price sums. Candidate
operating points, energy costs, constraints and selected-command assembly remain
the exact upstream expressions. No room occupancy labels are used.
"""
import ast
import json
import math
from pathlib import Path

import numpy as np
import elreyleon_guards as guards


def patch_dispatch_source(source, filename="zone_price_dispatch"):
    tree = ast.parse(source)
    matches = {
        "self.COMFORT_W_PER_K * float(miss_off.sum())":
            "self.COMFORT_W_PER_K * float(np.sum(miss_off * self.zone_price_scale[group]))",
        "self.COMFORT_W_PER_K * miss.sum(axis=1)":
            "self.COMFORT_W_PER_K * np.sum(miss * self.zone_price_scale[group][None, :], axis=1)",
    }
    counts = dict.fromkeys(matches, 0)
    class Reweight(ast.NodeTransformer):
        def visit_BinOp(self, node):
            key = ast.unparse(node)
            if key in matches:
                counts[key] += 1
                return ast.copy_location(ast.parse(matches[key], mode="eval").body, node)
            return self.generic_visit(node)
    revised = ast.fix_missing_locations(Reweight().visit(tree))
    assert all(v == 1 for v in counts.values()), counts
    scope = dict(np=np, math=math)
    exec(compile(revised, filename, "exec"), scope)
    return scope["_dispatch"]


def compile_dispatch(notebook_path):
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    found = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.FunctionDef) and node.name == "_dispatch":
                found.append(node)
    assert len(found) == 1
    return patch_dispatch_source(ast.unparse(found[0]), str(notebook_path) + "#zone-price")


def make(base, notebook_path=None, enabled=True, dispatch=None):
    parent = guards.make(base, ("M1", "R2"))
    patched_dispatch = dispatch if dispatch is not None else compile_dispatch(notebook_path)

    class ZonePrice(parent):
        def reset(self):
            super().reset()
            self.zone_price_scale = np.ones(self.nz)
            self.zone_price_stats = dict(changed_zone_steps=0, max_scale=1., updates=0)

        def _update_price(self, obs):
            if not enabled:
                return super()._update_price(obs)
            if self.now_col is None or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not (obs[self.now_col] > .5 and np.isfinite(count) and count > 0):
                return
            reading = self._zone_temperatures(obs)
            miss = np.maximum(np.maximum(self.comfort[0]-reading, reading-self.comfort[1]), 0.)
            miss = np.where(np.isfinite(miss) & ~self.released, miss, 0.)
            increase = miss > guards.PRICE_TRIGGER_K
            self.zone_price_scale = np.where(increase,
                np.minimum(guards.PRICE_CAP, self.zone_price_scale*guards.PRICE_UP),
                np.maximum(1., self.zone_price_scale*guards.PRICE_DOWN))
            self.zone_price_stats["changed_zone_steps"] += int(increase.sum())
            self.zone_price_stats["updates"] += 1
            self.zone_price_stats["max_scale"] = max(self.zone_price_stats["max_scale"], float(self.zone_price_scale.max()))
            self.guard_stats["price_up_steps"] += sum(bool(np.any(increase[g])) for g in self.members if g.size)
            self.guard_stats["max_price_scale"] = max(self.guard_stats["max_price_scale"], float(self.zone_price_scale.max()))

        def _dispatch(self, group, *args, **kwargs):
            if not enabled:
                return super()._dispatch(group, *args, **kwargs)
            return patched_dispatch(self, group, *args, **kwargs)

    ZonePrice.__name__ = ZonePrice.__qualname__ = "Guarded_R2_ZonePrice"
    return ZonePrice
