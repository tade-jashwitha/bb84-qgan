"""Guard the production package against accidental framework dependencies."""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "from_scratch"
ALLOWED_ROOTS = set(sys.stdlib_module_names) | {"numpy", "from_scratch"}


class ProductionDependencyAuditTests(unittest.TestCase):
    def test_imports_use_only_standard_library_numpy_and_project_modules(self):
        violations = []
        for path in PACKAGE.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".", 1)[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [] if node.level else [node.module.split(".", 1)[0]]
                else:
                    continue
                violations.extend(f"{path.relative_to(ROOT)}:{node.lineno}: {root}"
                                  for root in roots if root not in ALLOWED_ROOTS)
        self.assertEqual(violations, [])

    def test_no_runtime_dynamic_import_or_eval_escape_hatch(self):
        forbidden_calls = {"__import__", "eval", "exec"}
        violations = []
        for path in PACKAGE.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = node.func.id if isinstance(node.func, ast.Name) else None
                    if name in forbidden_calls:
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
                    if (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == "importlib"):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: importlib.import_module")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
