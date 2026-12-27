
import nbformat
from pathlib import Path

folder = Path(__file__).parent

tasks = ["task1", "task2", "task3"]

for task in tasks:

    py_file = folder / f"{task}.py"
    ipynb_file = folder / f"{task}.ipynb"

    if not py_file.exists():
        print(f"ERROR: {py_file.name} not found.")
        continue

    code = py_file.read_text(encoding="utf-8")

    notebook = nbformat.v4.new_notebook()

    notebook.cells.append(
        nbformat.v4.new_markdown_cell(
            f"# {task.upper()}\n\nEmployee Attrition Prediction Project"
        )
    )

    notebook.cells.append(
        nbformat.v4.new_code_cell(code)
    )

    nbformat.write(notebook, ipynb_file)

    print(f"SUCCESS: {ipynb_file.name} created with Python code.")

print("\nNotebook creation completed.")
