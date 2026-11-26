"""HelioSentry command line.

    python -m heliosentry all        # everything below, in order
    python -m heliosentry download   # fetch NOAA archives (about 1.2 GB)
    python -m heliosentry dataset    # parse + build the hourly dataset
    python -m heliosentry train      # CV search, calibration, MLflow tracking
    python -m heliosentry selection  # pick model family + alert rule out-of-fold, retrain final model
    python -m heliosentry evaluate   # one-shot test-set evaluation + NOAA head-to-head
    python -m heliosentry replay     # storm-replay events + global SHAP importance
    python -m heliosentry context    # export the recent archive slice for the live engine
    python -m heliosentry skewcheck  # live-vs-archive feature agreement on real data
    python -m heliosentry live       # run one live forecast cycle and print it
    python -m heliosentry serve      # API + dashboard on http://localhost:8000
"""
import sys


def main(argv):
    cmd = argv[0] if argv else "help"
    if cmd in ("download", "all"):
        from . import download
        for f in download.SOURCES.values():
            f()
    if cmd in ("dataset", "all"):
        from . import dataset
        dataset.build(reparse=True)
    if cmd in ("train", "all"):
        from . import train
        train.main()                       # CV search + first model (needed for the selection step)
    if cmd in ("selection", "all"):
        from . import selection, train
        selection.main()                   # choose model family + alert rule on 2009-2022 OOF
        sys.argv.append("--reuse-search")
        train.main()                       # final model with the chosen settings
    if cmd in ("evaluate", "all"):
        from . import evaluate
        evaluate.main()
    if cmd in ("replay", "all"):
        from . import replay
        replay.build()
    if cmd in ("context", "all"):
        from . import live
        live.export_context()
    if cmd in ("skewcheck", "all"):
        from . import skewcheck
        skewcheck.run()
    if cmd == "live":
        import json
        from . import live
        s = live.LiveEngine().cycle()
        print(json.dumps({k: v for k, v in s.items() if k not in ("regions", "recent_flares")}, indent=1, default=str))
    if cmd == "serve":
        import uvicorn
        uvicorn.run("heliosentry.api:app", host="0.0.0.0", port=8000)
    if cmd == "help":
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
