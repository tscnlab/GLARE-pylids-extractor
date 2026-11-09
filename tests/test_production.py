"""Verify disjoint participant scheduling and the real one-node shell launcher."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pylidsPipeline.production import assignedParticipants, runLane


class ProductionTests(unittest.TestCase):
    """Exercise scheduling and failures without loading CUDA or neural models."""

    def sources(self, root):
        """Create eight distinct complete eye pairs with uneven file sizes."""
        for index in range(8):
            folder = root / str(300 + index)
            folder.mkdir(parents=True)
            for eye in ("eye0", "eye1"):
                (folder / f"{eye}.mp4").write_bytes(b"x" * (index + 1))

    def test_assignments_cover_each_participant_once(self):
        """All lanes receive disjoint assignments and inventory mistakes stop early."""
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "data"
            self.sources(data)
            groups = [assignedParticipants(data, lane, 4, 8) for lane in range(4)]
            flat = [item for group in groups for item in group]
            self.assertEqual(sorted(flat), [str(300 + index) for index in range(8)])
            self.assertEqual(len(set(flat)), 8)
            self.assertTrue(all(len(group) == 2 for group in groups))
            with self.assertRaisesRegex(ValueError, "Expected 24"):
                assignedParticipants(data, 0, 4, 24)

    def test_failed_participant_does_not_hide_remaining_work(self):
        """Fresh child processes keep their source/settings, and any failure fails the lane."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.sources(root / "data")
            args = SimpleNamespace(data_folder=root / "data", output_folder=root / "out", log_folder=root / "logs",
                                   work_folder=root / "work", lane_index=0, workers=4, expected_participants=8,
                                   require_release=False, threads=8, batch_size=8, seed=20261022, pupil_keypoint_cutoff=.3)
            with patch("pylidsPipeline.production.getExtractorProvenance", return_value={
                    "working_tree_dirty": False, "source_fingerprint": "git:fixed"}), \
                    patch("pylidsPipeline.production.subprocess.run", side_effect=[SimpleNamespace(returncode=7), SimpleNamespace(returncode=0)]) as child:
                self.assertEqual(runLane(args), 1)
            self.assertEqual(child.call_count, 2)
            for call in child.call_args_list:
                command = call.args[0]
                self.assertIn("git:fixed", command)
                self.assertIn("20261022", command)
                self.assertNotIn("--resume", command)

    def test_shell_uses_private_caches_and_waits_for_all_lanes(self):
        """Run the actual shell through command doubles; one failed lane fails the job."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory(prefix="pylids paths ") as temporary:
            root = Path(temporary)
            (root / "run.sh").symlink_to(script)
            (root / "data").mkdir()
            (root / "scratch").mkdir()
            (root / "GLARE-pylids-extractor.sif").touch()
            tools = {
                "srun": f'#!{sys.executable}\nimport subprocess,sys\na=sys.argv[1:]\nwhile a[0].startswith("--"): a.pop(0)\nraise SystemExit(subprocess.call(a))\n',
                "sha256sum": '#!/bin/sh\nprintf "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  image\\n"\n',
                "nvidia-smi": '#!/bin/sh\nexit 0\n',
                "apptainer": f'''#!{sys.executable}
import json,os,sys
from pathlib import Path
a=sys.argv[1:]
if 'cp' in a: raise SystemExit(0)
record={{'args':a,'gpu':os.environ.get('APPTAINERENV_CUDA_VISIBLE_DEVICES')}}
with open(os.environ['CALL_LOG'],'a') as handle: handle.write(json.dumps(record)+'\\n')
raise SystemExit(7 if record['gpu']=='1' else 0)
''',
            }
            for name, content in tools.items():
                path = root / name
                path.write_text(content)
                path.chmod(0o755)
            env = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"], "DATA_ROOT": str(root / "data"),
                   "OUTPUT_ROOT": str(root / "out"), "SLURM_JOB_ID": "test", "SLURM_CPUS_PER_TASK": "32",
                   "SLURM_MEM_PER_NODE": "131072", "SLURM_JOB_NUM_NODES": "1", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                   "SLURM_TMPDIR": str(root / "scratch"), "CALL_LOG": str(root / "calls.jsonl")}
            result = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(call["gpu"] for call in calls), ["0", "1", "2", "3"])
            for call in calls:
                self.assertIn("/model-cache:/opt/pylids-config", ' '.join(call["args"]))
                self.assertIn("--expected-participants", call["args"])
            self.assertFalse(list((root / "scratch").iterdir()))
            self.assertTrue((root / "logs/pylids-test/command.txt").exists())
            # Replay the recorded command through a stub, including paths with spaces.
            recorded = (root / "logs/pylids-test/command.txt").read_text()
            replay = subprocess.run(["bash", "-c", 'sbatch() { printf "<%s>\n" "$@"; }; ' + recorded],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(replay.stdout.splitlines(), ["<run.sh>"])
            again = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(len((root / "calls.jsonl").read_text().splitlines()), 4)


    def test_missing_input_or_image_reports_path_before_creating_outputs(self):
        """Early path failures must explain empty jobs without touching export folders."""
        script = Path(__file__).resolve().parents[1] / "run.sh"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {**os.environ, "DATA_ROOT": str(root / "missing-data"),
                           "OUTPUT_ROOT": str(root / "out"), "CONTAINER_IMAGE": str(root / "missing.sif"),
                           "SLURM_JOB_ID": "test", "SLURM_CPUS_PER_TASK": "32"}
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["DATA_ROOT"], result.stderr)
            self.assertIn("Input directory", result.stderr)
            self.assertFalse((root / "out").exists())
            (root / "missing-data").mkdir()
            result = subprocess.run(["bash", str(script)], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(environment["CONTAINER_IMAGE"], result.stderr)
            self.assertIn("Container image", result.stderr)
            self.assertFalse((root / "out").exists())



if __name__ == "__main__":
    unittest.main()
