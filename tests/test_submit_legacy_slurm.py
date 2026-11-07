"""scripts/submit_legacy_slurm.sh passes the node exclusion to sbatch, from VLN_SLURM_EXCLUDE or --exclude."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SubmitLegacySlurmTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        shutil.copy2(ROOT / 'scripts/submit_legacy_slurm.sh', scripts)
        (scripts / 'activate.sh').write_text(f'export VLN_RUNTIME_ROOT="{self.root}/runtime" VLN_CODE_ROOT="{self.root}"\n')
        binary = self.root / 'bin'
        binary.mkdir()
        sbatch = binary / 'sbatch'
        sbatch.write_text('#!' + sys.executable + '\nimport json, os, sys\n'
                          'open(os.environ["SBATCH_ARGS"], "w").write(json.dumps(sys.argv[1:]))\n')
        sbatch.chmod(0o755)
        self.arguments = self.root / 'sbatch_args.json'
        self.environment = dict(os.environ, PATH=f'{binary}:{os.environ["PATH"]}', SBATCH_ARGS=str(self.arguments),
                                VLN_SLURM_ACCOUNT='project')
        self.environment.pop('VLN_SLURM_EXCLUDE', None)

    def tearDown(self):
        self.temporary.cleanup()

    def submit(self, *options, **environment):
        result = subprocess.run(['bash', str(self.root / 'scripts/submit_legacy_slurm.sh'), *options, '--',
                                 '--stage', 'full', '--run-id', 'check'],
                                env=dict(self.environment, **environment), capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.arguments.read_text())

    def test_exclusion_comes_from_the_environment_or_the_option(self):
        self.assertFalse(any(argument.startswith('--exclude') for argument in self.submit()))
        self.assertIn('--exclude=gpu-a,gpu-b', self.submit(VLN_SLURM_EXCLUDE='gpu-a,gpu-b'))
        arguments = self.submit('--exclude', 'gpu-c', VLN_SLURM_EXCLUDE='gpu-a')
        self.assertIn('--exclude=gpu-c', arguments)
        self.assertNotIn('--exclude=gpu-a', arguments)


if __name__ == '__main__':
    unittest.main()
