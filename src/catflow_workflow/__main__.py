"""Preview or run CatFlow from the project root using the existing settings."""
import argparse
import subprocess

from .catalog import MODELS, STAGES, plan
from .runner import preflight, run


def main(argv=None):
    """Parse argv and dispatch the selected workflow stages or report an invalid request."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Research settings can be expensive. Use python tools/smoke_test.py "
               "for the original small CPU demonstration. Only run trusted notebooks.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("plan", "Check files and Python syntax without execution"),
                              ("run", "Execute notebooks in separate Python processes")):
        command = actions.add_parser(action, help=help_text)
        command.add_argument("stage", choices=("all", *STAGES), **(
            {"nargs": "?", "default": "all"} if action == "plan" else {}
        ))
        command.add_argument("--model", choices=("both", *MODELS), default="both",
                             help="Training and inference only. Plot filters use plotting_config.py.")
    args = parser.parse_args(argv)
    try:
        jobs = plan(args.stage, args.model)
        for job in jobs:
            print(job.notebook, flush=True)
        if args.stage in ("plotting", "all"):
            print("Plotting reads local results selected by plotting/plotting_config.py.", flush=True)
        if args.action == "plan":
            preflight(jobs)
            print("Inputs and syntax checked. No notebooks executed.")
        else:
            run(jobs)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Stopped after {exc.cmd[-1]} exited with status {exc.returncode}.\n")
    except (OSError, ValueError, KeyError, SyntaxError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
