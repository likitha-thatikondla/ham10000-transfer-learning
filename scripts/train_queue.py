"""Execute the synthetic P2.9 queue or a separately approved E0 CUDA queue."""

import argparse
from pathlib import Path

from htl.eval.artifacts import read_json
from htl.train.authorization import ProductionSession
from htl.train.runner import RunInputs, RunRequest, run_queue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path, help="Ordered JSON list of run requests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queue-name", help="Persistent queue name within the shared runs directory")
    parser.add_argument("--approval", type=Path, help="External E0 run and readiness approval record")
    parser.add_argument("--lock", type=Path, help="Approved Colab dependency lock")
    parser.add_argument("--drive", type=Path, help="Persistent project root containing runs/")
    parser.add_argument("--local", type=Path, help="Local cache staging root")
    parser.add_argument("--local-margin-bytes", type=int, help="Local disk margin above the staged cache size")
    parser.add_argument("--device", default=None, help="Authorized CUDA device, default cuda:0")
    args = parser.parse_args(argv)
    records = read_json(args.requests)
    if not isinstance(records, list):
        parser.error("Requests must be an ordered JSON list.")
    requests = [RunRequest(**(row | {"inputs": RunInputs(**row["inputs"])})) for row in records]
    options = (args.approval, args.lock, args.drive, args.local, args.local_margin_bytes)
    session = None
    if any(value is not None for value in (*options, args.device)):
        if any(value is None for value in options):
            parser.error("Production requires --approval, --lock, --drive, --local and --local-margin-bytes.")
        session = ProductionSession(*options, device=args.device or "cuda:0")
    return run_queue(
        requests, args.output, repository=Path(__file__).resolve().parents[1],
        production=session, queue_name=args.queue_name,
    )


if __name__ == "__main__":
    main()
