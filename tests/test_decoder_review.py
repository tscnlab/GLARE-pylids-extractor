"""Check log windows, timestamp-safe packet alignment and corrupted-JPEG inspection."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from benchmarks.inspect_decoder_warnings import captureNativeStderr, main, packetFrame, warningRegions
from pylidsPipeline.bundle import sha256File


class DecoderReviewTests(unittest.TestCase):
    """Test exact-frame diagnosis independently of neural inference and confidence."""

    def test_warning_windows_merge_model_passes_and_normalize_native_addresses(self):
        """Carriage-return progress output supplies an approximate window, not an exact frame."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"301.log"
            path.write_text("Extracting eyelid for 301/eye1\n\r16/40[mjpeg @ 0x123] error dc\n"
                            "[mjpeg @ 0x123] error y=16 x=1\nExtracting pupil for 301/eye1\n"
                            "\r16/40[mjpeg @ 0x456] error dc\n[mjpeg @ 0x456] error y=16 x=1\n")
            records = warningRegions(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["approximate_frame"], 16)
            self.assertEqual(records[0]["passes"]["eyelid"], records[0]["passes"]["pupil"])
            path.write_text("[mjpeg @ 0x123] error dc\n")
            with self.assertRaisesRegex(ValueError, "Unlocated"):
                warningRegions(path)

    def test_packet_alignment_accounts_for_nonzero_start_and_refuses_ambiguity(self):
        """Known packet PTS maps to irregular source timestamps rather than nominal FPS."""
        times = np.array([0.002, .012, .022, .502, .512])
        index, error = packetFrame({"pts_time": ".502001", "flags": "K__"}, times)
        self.assertEqual(index, 3)
        self.assertLess(abs(error), .00005)
        with self.assertRaisesRegex(ValueError, "aligned safely"):
            packetFrame({"pts_time": ".504", "flags": "K__"}, times)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            packetFrame({"pts_time": ".502", "flags": "K__"}, np.array([.502, .50201]))

    def test_native_stderr_is_captured_and_restored(self):
        """Native decoder messages are associated with just their JPEG packet."""
        def operation():
            """Emit a native-like message and return a successful decode status."""
            os.write(2, b"decoder warning\n")
            return True
        result, message = captureNativeStderr(operation)
        self.assertTrue(result)
        self.assertEqual(message, "decoder warning\n")
        self.assertEqual(captureNativeStderr(lambda: 3), (3, ""))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_exact_corrupt_packet_is_flagged_while_neighbours_and_predictions_are_preserved(self):
        """Damage one JPEG inside an MP4 without changing its size or frame table."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root/"raw/301/000"
            recording.mkdir(parents=True)
            video = recording/"eye1.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc=size=40x24:rate=10:duration=3", "-c:v", "mjpeg", "-q:v", "3",
                            "-threads", "1", str(video)], check=True)
            packets = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_packets", "-show_entries",
                "packet=pos,size", "-of", "json", str(video)], capture_output=True, text=True, check=True).stdout)["packets"]
            packet = packets[15]
            with video.open("r+b") as handle:
                offset, size = int(packet["pos"]), int(packet["size"])
                handle.seek(offset);payload = handle.read(size)
                marker = payload.index(b"\xff\xc0")
                # Invalid SOF height deterministically damages exactly this sample,
                # while preserving the MP4's packet positions and all other JPEGs.
                handle.seek(offset+marker+5);handle.write(b"\x00\x00")
            np.save(recording/"eye1_timestamps.npy", np.arange(30, dtype=float)/10+4000)
            exports = root/"exports"
            attempt = exports/".runs/run-test"
            attempt.mkdir(parents=True)
            (attempt/"301.log").write_text("Extracting eyelid for 301/eye1\n16/30[mjpeg @ 0x123] error dc\n"
                                           "Extracting pupil for 301/eye1\n16/30[mjpeg @ 0x456] error dc\n")
            for feature, points in (("eyelid", 32), ("pupil", 16)):
                folder = exports/"301/eye1"/feature
                folder.mkdir(parents=True)
                data = {"dlc_kpts_x": np.full((30, points), 15.), "dlc_kpts_y": np.full((30, points), 10.),
                        "dlc_confidence": np.full((30, points), .9)}
                if feature == "pupil":
                    data.update(diameter=np.full(30, 8.), confidence=np.full(30, .9))
                np.savez(folder/"dlc_annotation.npz", **data)
                manifest = {"npz_sha256": sha256File(folder/"dlc_annotation.npz"),
                            "input_video_sha256": sha256File(video), "source_video": {"frame_count": 30},
                            "input_video_identity": {"size_bytes": video.stat().st_size},
                            "extraction_config": {"rotate_180": False, "test_start_frame": 0, "test_duration_frames": None}}
                (folder/"manifest.json").write_text(json.dumps(manifest))
            original = sha256File(exports/"301/eye1/eyelid/dlc_annotation.npz")
            output = root/"report"
            report = main(["--recordings-root", str(root/"raw"), "--exports-root", str(exports),
                           "--output", str(output), "--verify-source-hash"])
            self.assertEqual([row["frame_index"] for row in report["confirmed_frames"]], [15])
            self.assertEqual(report["confirmed_frames"][0]["pupil_mean_confidence"], .9)
            self.assertTrue((output/"301-eye1-000014.png").exists())
            self.assertTrue((output/"301-eye1-000016.png").exists())
            self.assertEqual(sha256File(exports/"301/eye1/eyelid/dlc_annotation.npz"), original)
            for filename, digest in report["artifacts_sha256"].items():
                self.assertEqual(sha256File(output/filename), digest)


if __name__ == "__main__":
    unittest.main()
