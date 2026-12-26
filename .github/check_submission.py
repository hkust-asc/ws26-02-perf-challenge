import ast
import re
import subprocess
import sys
from pathlib import Path


def check(folder):
    required = {"README.md", "modules.txt", "solution.py"}
    if not folder.is_dir() or folder.is_symlink():
        raise SystemExit(f"Create {folder} first.")
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file() or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(py|c|cc|cpp|cxx|cu|cuh|h|hpp|f90|sh|md|txt)", path.name
        ):
            raise SystemExit("Use a flat directory of source files, no links or binaries.")
        if path.stat().st_size > 1024 * 1024:
            raise SystemExit("Each file must be at most 1 MiB.")
        text = path.read_text(encoding="utf-8")
        if text.strip():
            required.discard(path.name)
    if required:
        raise SystemExit(f"Missing or empty: {sorted(required)}")
    check_modules(folder / "modules.txt")
    tree = ast.parse((folder / "solution.py").read_text())
    if not any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
        raise SystemExit("Define solve in solution.py.")


def check_modules(path):
    pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*(?:/[A-Za-z0-9][A-Za-z0-9._+-]*)*")
    modules = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        name = raw.strip()
        if not name or name.startswith("#"):
            continue
        if not pattern.fullmatch(name) or ".." in name:
            raise SystemExit(
                f"Invalid module name {name!r} in modules.txt (line {line_no}). "
                "List one Lmod module name per line (for example: pytorch/2.6-cu124)."
            )
        modules.append(name)
    if not modules:
        raise SystemExit(
            "modules.txt must list at least one module name (one per line; check `module avail` on the cluster)."
        )


if __name__ == "__main__":
    folder = Path("submissions") / sys.argv[1]
    changes = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD"])
    if not changes or any(Path(name).parent != folder for name in changes.decode().split("\0")[:-1]):
        raise SystemExit(f"Change files only inside {folder}/. Match the case of your GitHub handle.")
    check(folder)
    print("Submission layout passed. Numerical results require a separate review and run.")
