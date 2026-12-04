"""Command imports must work before profiling contacts accelerator servers."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ImportTests(unittest.TestCase):
    def test_command_help_imports_the_complete_router(self):
        for script in ('scripts/profile_backends.py', 'replay/replay.py',
                       'scripts/compare_gapshift.py', 'scripts/sim_compare.py',
                       'router/router.py'):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(ROOT / script), '--help'],
                    cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)

    def test_missing_package_dependency_keeps_its_original_error(self):
        # Reproduce an incomplete branch integration in an isolated package.
        # A package import must not retry unrelated top-level module imports.
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / 'router'
            shutil.copytree(ROOT / 'router', package,
                ignore=shutil.ignore_patterns('__pycache__', 'kv_affinity.py'))
            for module in ('router.router', 'router.hybrid'):
                with self.subTest(module=module):
                    result = subprocess.run([sys.executable, '-c', f'import {module}'],
                        cwd=directory, capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("No module named 'router.kv_affinity'", result.stderr)
                    self.assertNotIn("No module named 'balanced'", result.stderr)
                    self.assertNotIn("No module named 'kv_affinity'", result.stderr)


if __name__ == '__main__':
    unittest.main()
