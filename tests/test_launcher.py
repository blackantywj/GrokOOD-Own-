import io
from contextlib import redirect_stdout
from pathlib import Path
import json
import tempfile
import unittest

from grokood.cli import main


class MethodIntegration(unittest.TestCase):
    def test_new_method_inherits_settings_and_runs_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            methods = root / "configs/methods"
            methods.mkdir(parents=True)
            (root / "configs/common.ini").write_text(
                "[run]\nseed=3407\nprocesses=2\noutput_root=work dirs\n")
            (methods / "toy.ini").write_text(
                "[method]\nconfig=toy.cfg\nlauncher=train.sh\n[run]\nseed=123\n")
            (root / "configs/local.ini").write_text(
                "[run]\nprocesses=1\n[environment]\nGROKOOD_DATA_ROOT=/shared/images\n")
            (root / "toy.cfg").touch()
            (root / "train.sh").write_text(
                'mkdir -p "$WORK_DIR"\n"$PYTHON" -c \'import os, json; '
                'print(json.dumps([os.environ[k] for k in '
                '("CONFIG", "SEED", "NPROC_PER_NODE", "GROKOOD_DATA_ROOT")]))\' '
                '> "$WORK_DIR/env.json"\n')
            args = ["--root", str(root), "train", "toy"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args + ["--dry-run"]), 0)
            self.assertFalse((root / "work dirs").exists())
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads((root / "work dirs/toy/env.json").read_text()),
                             [str(root / "toy.cfg"), "123", "1", "/shared/images"])
