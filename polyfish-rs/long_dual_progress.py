"""Show completed, validated panels while new variants are still playing."""

import argparse

from long_dual_arena import PANELS, ROOT, arms_config, reserve_seeds, run


def rows(panel):
    for arm, spec in arms_config().items():
        if not (ROOT / panel / (arm + ".json")).is_file():
            continue
        data, row, _ = run(panel, arm, spec, report_only=True)
        budget = data["usage"].get("budget", {})
        yield (
            arm,
            "/".join(map(str, row["wdl"])),
            f"{100 * row['rates'][0]:.3f}",
            f"{row['elapsed']:.2f}",
            row["forecast_edges"],
            row["searches"],
            row["moves"],
            budget.get("limited", 0),
            budget.get("bypassed", 0),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="+", choices=PANELS)
    reserve_seeds()
    for panel in p.parse_args().panels:
        print(panel, "W/D/L goal% loop_s edges roots moves limited bypassed")
        for r in rows(panel):
            print(*r)
