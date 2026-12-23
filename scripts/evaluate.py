"""Thin validation and protocol-gated test evaluation CLI."""

import argparse
from pathlib import Path

from htl.eval.evaluator import evaluate_test, evaluate_validation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--run-id", action="append")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    options = dict(manifest=args.manifest, cache=args.cache, index=args.index, device=args.device,
                   workers=args.workers, n_resamples=args.resamples)
    if args.split == "val":
        if args.run_dir is None or args.dry_run or any((args.runs_dir, args.run_id, args.freeze)):
            parser.error("Validation requires --run-dir. Freeze and dry-run options apply to test.")
        return evaluate_validation(args.run_dir, **options)
    if args.freeze is None or args.runs_dir is None or not args.run_id or args.run_dir is not None:
        parser.error("Test requires --freeze, --runs-dir and the exact ordered --run-id list.")
    return evaluate_test(args.freeze, repo_root=Path(__file__).resolve().parents[1],
                         runs_dir=args.runs_dir, run_ids=args.run_id, dry_run=args.dry_run, **options)


if __name__ == "__main__":
    main()
