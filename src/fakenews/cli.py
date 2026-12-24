"""Command line: download, evaluate, train, predict, serve."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import sklearn

from . import __version__
from .combined import load_model
from .data import download_fakenewsnet, load_fakenewsnet, load_isot
from .evaluate import run_all
from .model import HeadlineModel
from .search import load_search


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fakenews", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch FakeNewsNet headlines")
    ev = sub.add_parser("evaluate", help="run every protocol and write the report")
    ev.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    sub.add_parser("train", help="train the served model on all FakeNewsNet headlines")
    pr = sub.add_parser("predict", help="score one headline")
    pr.add_argument("headline")
    sv = sub.add_parser("serve", help="run the API and web page")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    fnn_dir = args.data / "fakenewsnet"
    if args.command == "download":
        for path in download_fakenewsnet(fnn_dir):
            print(path)
    elif args.command == "evaluate":
        report = run_all(load_isot(args.data / "isot"), load_fakenewsnet(fnn_dir))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.out}")
    elif args.command == "train":
        df = load_fakenewsnet(fnn_dir)
        metadata = {
            "version": __version__,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "training_data": "FakeNewsNet headlines (PolitiFact, GossipCop)",
            "headlines": len(df),
            "fake_share": round(float(df["label"].mean()), 4),
            "scikit_learn": sklearn.__version__,
        }
        model = HeadlineModel.train(df["title"], df["label"], df["publisher"], metadata=metadata)
        print(model.save(args.models))
    elif args.command == "predict":
        result = load_model(args.models).predict(args.headline)
        search = load_search(args.models)
        found = [m.__dict__ for m in search(args.headline)] if search else []
        print(json.dumps({**result.__dict__, "fact_checks": found}, indent=2, ensure_ascii=False))
    else:
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(args.models), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
