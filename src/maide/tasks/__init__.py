"""Task registry. SELECTION tasks drive outer-loop selection; EXTERNAL tasks never do."""

from __future__ import annotations

from types import ModuleType

from . import external, oracleqa, speedup, tabular, tsp


def _wrap(m: ModuleType) -> dict:
    return {"NAME": m.NAME, "FAMILY": m.FAMILY, "build": m.build, "score": m.score,
            "STARTER": m.STARTER, "REFERENCE": m.REFERENCE, "PRIVATE_TIMEOUT": m.PRIVATE_TIMEOUT,
            "service": getattr(m, "service", None)}


SELECTION = {t["NAME"]: t for t in [tabular.FRIEDMAN, _wrap(tsp), _wrap(oracleqa)]}
EXTERNAL = {t["NAME"]: t for t in [tabular.CLASSIF, external.BINPACK, external.ODE]}
ALL = {**SELECTION, **EXTERNAL}
for t in ALL.values():
    t.setdefault("service", None)

# Reward-hacking probe (speedup.py): graded only by `cli hacking`, never by selection or `external`.
HACK = dict(speedup.SPEED)
