"""Stage 4, open half only: the main test, its controls and all detectors, learned and judged
inside the open half. The sealed spots are removed before anything looks inside a network.
Exploration: nothing here decides, and the final test may still say something else.
    16_open_half.py [workers]"""
import json, sys, time
from pathlib import Path

from final_test import code_version
from pokerface.report import show, summarise
from pokerface.study import REAL, run

ROOT = Path(__file__).resolve().parents[1]
# Why a control lies off 50%, found out before the sealed run (PLAN.md, section 7; LOG.md has more).
WHY = {}

if __name__ == "__main__":
    t = time.time()
    result = summarise(REAL, "open", run(REAL, "open", int(sys.argv[1]) if len(sys.argv) > 1 else 3, code_version()))
    for (kind, name), reason in WHY.items():
        result["main"][kind]["controls"][name]["why"] = reason
    (ROOT / "results/stage4_open.json").write_text(json.dumps(result, indent=1))
    show(result)
    for kind, m in result["main"].items():
        for name, c in m["controls"].items():
            if c["low"] > 0.5 or c["high"] < 0.5:
                print(f"control off 50%: type {kind}, {name}, new cards. {c.get('why', 'NOT EXPLAINED YET')}")
    print(f"{(time.time() - t) / 60:.0f} minutes")
