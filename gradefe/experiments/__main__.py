"""python -m gradefe.experiments COMMAND [ARGS] (see gradefe/experiments/__init__.py)."""
import importlib
import os
import sys

COMMANDS = {"run": ("runs", None), "jobs": ("runs", "jobs"), "analysis": ("analysis", None),
            "figures": ("figures", None), "heatmaps": ("heatmaps", None), "convergence": ("convergence", None)}


def main(argv):
    if not argv or argv[0] not in COMMANDS:
        import gradefe.experiments as E
        raise SystemExit(E.__doc__)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")       # reproducible PDF figures
    module, cmd = COMMANDS[argv[0]]
    args = argv[1:]
    if cmd is None:
        cmd, args = (args[0] if args else ""), args[1:]
    importlib.import_module(f"gradefe.experiments.{module}").main(cmd, args)


if __name__ == "__main__":
    main(sys.argv[1:])
