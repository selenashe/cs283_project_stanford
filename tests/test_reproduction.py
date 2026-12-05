"""Portable setup and report-evidence invariants."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_privacylens import resolve_model
import run_experiments


class PortableModelTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/privacylens_eval.json').read_text())

    def test_scope_is_exactly_the_two_reported_models(self):
        self.assertEqual(set(self.config['models']), {'olmo7_base', 'qwen35_9b'})

    def test_unknown_model_and_missing_path_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'Unknown model'):
            resolve_model(self.config, 'missing')
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, '--model-path'):
                resolve_model(self.config, 'olmo7_base')

    def test_checkpoint_metadata_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'config.json'):
                resolve_model(self.config, 'olmo7_base', tmp)
            for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
                (Path(tmp) / name).write_text('{}')
            spec = resolve_model(self.config, 'olmo7_base', tmp)
            self.assertEqual(spec['path'], str(Path(tmp).resolve()))

    def test_new_runs_cannot_overwrite_paper_evidence(self):
        for relative in ('runs', 'runs/privacylens_v1', 'runs/probes_v1/nested'):
            with self.subTest(directory=relative), patch.object(run_experiments, 'resolve_model', return_value={'path': 'unused'}), patch.object(run_experiments.subprocess, 'run') as launch, patch('sys.stderr', new_callable=io.StringIO), patch('sys.argv', ['run_experiments.py', '--model', 'olmo7_base', '--run-dir', str(ROOT / relative)]):
                with self.assertRaises(SystemExit) as error:
                    run_experiments.main()
                self.assertEqual(error.exception.code, 2)
                launch.assert_not_called()

    def test_report_sources_do_not_depend_on_archive_or_duplicate_bundle(self):
        for name in ('main.tex', 'paper.tex'):
            source = (ROOT / 'reports/paper' / name).read_text()
            self.assertNotIn('figure_inputs/', source)
            self.assertNotIn('archive/', source)


if __name__ == '__main__':
    unittest.main()
