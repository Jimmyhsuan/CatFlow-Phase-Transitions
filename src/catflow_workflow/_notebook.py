"""Syntax check and execute the existing Python cells, with no notebook writes."""
import json
from pathlib import Path


def code_cells(path: Path):
    """Yield compiled code cells from path in notebook order with their original cell numbers."""
    book = json.loads(path.read_text(encoding="utf-8"))
    if book.get("nbformat") != 4:
        raise ValueError(f"Expected a version 4 notebook: {path}")
    for index, cell in enumerate(book["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            yield compile(source, f"{path} cell {index}", "exec", dont_inherit=True)


def main():
    """Execute the notebook specified on the command line in a shared cell namespace."""
    import sys

    # A script normally searches its own directory first. Use the notebook's
    # directory, as a fresh kernel launched there would do.
    if not sys.flags.safe_path:
        sys.path[0] = str(Path.cwd())
    from IPython.display import display

    namespace = {"__name__": "__main__", "display": display}
    for cell in code_cells(Path(sys.argv[1])):
        exec(cell, namespace)


if __name__ == "__main__":
    main()
