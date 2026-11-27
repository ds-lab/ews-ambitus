"""List cache entries that no config can produce; --delete removes them.

build_plan() already knows every path a config resolves to, so replaying it over
the configs gives the reachable set - everything else in the cache is dead weight
from an older parameter set.

Careful: the scored hash includes the earlywarn build. After rebuilding earlywarn
every score looks orphaned, so read the summary line before passing --delete.

    python ews_eval/prune_cache.py
    python ews_eval/prune_cache.py --delete
"""

import argparse
from pathlib import Path

import yaml

from ews_eval.cache import ParquetCache, earlywarn_fingerprint
from ews_eval.missingness_analysis import analysis_entry
from ews_eval.stage_a_compute import DEFAULT_CACHE_DIR, build_plan
from ews_eval.stage_b_evaluate import EVAL_CONFIG_DIR, label_entry, load_eval_cfg

CONFIG_DIR = Path(__file__).parent / "configs"


def main():
    parser = argparse.ArgumentParser(description="Prune unreachable ews_eval cache entries")
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=sorted(CONFIG_DIR.glob("*.yaml")),
        help=f"Configs defining what is still reachable (default: {CONFIG_DIR}/*.yaml)"
    )
    parser.add_argument(
        "--eval-configs",
        nargs="*",
        type=Path,
        # subfolders such as sensitivity_15min/ hold eval configs too; contrasts/ holds no
        # `evaluation.label`, so load_eval_cfg would raise on it
        default=sorted(
            path for path in EVAL_CONFIG_DIR.rglob("*.yaml") if path.parent.name != "contrasts"
        ),
        help=f"Eval configs whose labels are still reachable "
             f"(default: {EVAL_CONFIG_DIR}/**/*.yaml without contrasts/)"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(DEFAULT_CACHE_DIR),
        help=f"Cache to prune (default: {DEFAULT_CACHE_DIR})"
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually remove the orphans (default: report only)"
    )
    args = parser.parse_args()

    # without configs every entry would look orphaned, never let --delete run into that
    if not args.configs:
        raise SystemExit("No configs found - refusing to continue.")
    if not args.eval_configs and (args.cache_dir / "labels").exists():
        raise SystemExit("Cache has labels but no eval configs were found - refusing to continue.")
    if not args.cache_dir.exists():
        raise SystemExit(f"No cache at {args.cache_dir}.")

    cache = ParquetCache(args.cache_dir)

    label_cfgs = [load_eval_cfg(path)["label"] for path in args.eval_configs]

    keep = set()
    for config in args.configs:
        cfg = yaml.safe_load(config.read_text())
        mode = (cfg.get("cache") or {}).get("earlywarn_fingerprint", "commit")
        cohort_entry, items = build_plan(cfg, cache, earlywarn_fingerprint(mode))
        keep.add(cohort_entry.path)
        keep.update(item.scored_entry.path for item in items)
        keep.update(item.mask_entry.path for item in items if item.mask_entry)
        for label_cfg in label_cfgs:
            labels_entry = label_entry(cfg["dataset"], label_cfg, cache, cohort_entry)
            keep.add(labels_entry.path)
            # the missingness analysis joins the two and caches the result
            keep.add(analysis_entry(cache, cohort_entry, labels_entry, label_cfg).path)

    print(f"Cache:    {args.cache_dir}")
    print(f"Configs:  {', '.join(c.name for c in args.configs)}")
    print(f"Eval:     {', '.join(c.name for c in args.eval_configs) or '-'}")
    print(f"Expected: {len(keep)} parquets\n")

    orphans = sorted(p for p in args.cache_dir.rglob("*.parquet") if p not in keep)
    freed = 0
    for path in orphans:
        size = path.stat().st_size
        freed += size
        print(f"orphan  {path.relative_to(args.cache_dir)}  ({size / 1024**2:.1f} MB)")
        if args.delete:
            path.unlink()
            path.with_suffix(".json").unlink(missing_ok=True)

    verb = "freed" if args.delete else "- pass --delete to remove"
    print(f"\n{len(orphans)} orphans, {freed / 1024**3:.2f} GB {verb}")


if __name__ == "__main__":
    main()
