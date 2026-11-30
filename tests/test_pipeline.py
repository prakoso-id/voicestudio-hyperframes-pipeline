import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


class AlignerTests(unittest.TestCase):
    def test_import_run_align_without_faster_whisper_installed(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            sys.modules.pop("run_align", None)
            import run_align  # noqa: F401

    def test_standalone_punctuation_does_not_mismap_anchors(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": mock.MagicMock()}):
            sys.modules.pop("run_align", None)
            import run_align

        display = "Python — satu dua akhir"
        whisper_words = [
            {"word": "Python", "start": 0.0, "end": 0.3},
            {"word": "sato", "start": 0.4, "end": 0.7},
            {"word": "duwa", "start": 0.8, "end": 1.1},
            {"word": "!", "start": 1.8, "end": 1.85},
            {"word": "akhir", "start": 1.85, "end": 2.0},
        ]
        res = run_align.align_words(display, whisper_words, 2.0)
        by_tok = {item["text"]: item for item in res}
        # "—" right after "Python" (0.3s) must NOT match "!" at 1.8s and push "satu" past 1.8s!
        self.assertLess(by_tok["satu"]["start"], 1.0)

    def test_unicode_words_preserve_distinct_tokens(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": mock.MagicMock()}):
            sys.modules.pop("run_align", None)
            import run_align

        self.assertEqual(run_align.norm("日本語!"), "日本語")
        self.assertEqual(run_align.norm("café-2"), "café2")

    def test_timestamps_never_overlap_or_exceed_audio_duration(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": mock.MagicMock()}):
            sys.modules.pop("run_align", None)
            import run_align

        display = "satu dua tiga empat"
        whisper_words = [
            {"word": "satu", "start": 0.0, "end": 0.50},
            {"word": "empat", "start": 0.52, "end": 1.98},
        ]
        audio_dur = 2.00
        res = run_align.align_words(display, whisper_words, audio_dur)
        self.assertEqual(len(res), 4)
        for i, w in enumerate(res):
            self.assertGreaterEqual(w["start"], 0.0)
            self.assertLessEqual(w["start"], w["end"])
            self.assertLessEqual(w["end"], audio_dur, f"Word {w} exceeded audio_dur={audio_dur}")
            if i > 0:
                self.assertLessEqual(res[i - 1]["end"], w["start"] + 1e-6, f"Overlap at {res[i-1]} -> {w}")

    def test_resolve_whisper_model_ignores_non_ct2_snapshots(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": mock.MagicMock()}):
            sys.modules.pop("run_align", None)
            import run_align

        with tempfile.TemporaryDirectory() as tmp:
            pt_snap = Path(tmp) / ".cache/huggingface/hub/models--openai--whisper-large-v3-turbo/snapshots/111"
            pt_snap.mkdir(parents=True)
            (pt_snap / "model.safetensors").write_text("fake")

            with mock.patch.dict(os.environ, {"HOME": tmp}):
                ref, is_local = run_align.resolve_whisper_model(None)
                self.assertEqual(ref, "deepdml/faster-whisper-large-v3-turbo-ct2")
                self.assertFalse(is_local)

            ct2_snap = Path(tmp) / ".cache/huggingface/hub/models--deepdml--faster-whisper-large-v3-turbo-ct2/snapshots/222"
            ct2_snap.mkdir(parents=True)
            (ct2_snap / "model.bin").write_text("fake")

            with mock.patch.dict(os.environ, {"HOME": tmp}):
                ref2, is_local2 = run_align.resolve_whisper_model(None)
                self.assertEqual(ref2, str(ct2_snap))
                self.assertTrue(is_local2)


class TtsValidationTests(unittest.TestCase):
    def test_validate_scenes_rejects_unknown_only_and_duplicate_ids(self):
        sys.modules.pop("run_tts", None)
        import run_tts

        scenes = [
            {"id": "s1", "display_text": "Hello", "tts_text": "Hello"},
            {"id": "s2", "display_text": "World", "tts_text": "World"},
        ]
        self.assertEqual(run_tts.validate_scenes(scenes, ["s2"]), {"s2"})

        with self.assertRaises(SystemExit):
            run_tts.validate_scenes(scenes, ["s99"])

        dup = [
            {"id": "s1", "display_text": "A"},
            {"id": "s1", "display_text": "B"},
        ]
        with self.assertRaises(SystemExit):
            run_tts.validate_scenes(dup, None)

    def test_select_device_falls_back_gracefully_without_cuda(self):
        sys.modules.pop("run_tts", None)
        import run_tts

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = False
        fake_torch.backends.mps.is_available.return_value = True
        self.assertEqual(run_tts.select_device(fake_torch), "mps")

        fake_torch.backends.mps.is_available.return_value = False
        self.assertEqual(run_tts.select_device(fake_torch), "cpu")


class PipelineOrchestratorTests(unittest.TestCase):
    def test_doctor_flag_runs_without_project_or_scenes(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "run_pipeline.py"), "--doctor"],
            capture_output=True,
            text=True,
        )
        # Should print preflight diagnostics rather than argparse "required: --project" error (code 2)
        self.assertNotEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("[doctor]", proc.stdout)
    def test_render_only_does_not_require_scenes_or_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_pipeline.py"),
                    "--project",
                    tmp,
                    "--render-only",
                    "--skip-check",
                    "--skip-snapshot",
                    "--skip-render",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_mismatched_outro_flags_fail_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenes = Path(tmp) / "scenes.json"
            scenes.write_text('[{"id": "s1", "display_text": "Hi"}]')
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_pipeline.py"),
                    "--project",
                    tmp,
                    "--scenes",
                    str(scenes),
                    "--voice",
                    "test",
                    "--outro-wav",
                    "only_one.wav",
                    "--skip-tts",
                    "--skip-align",
                    "--skip-check",
                    "--skip-snapshot",
                    "--skip-render",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("outro", (proc.stderr + proc.stdout).lower())

    def test_resolve_voxcpm_python_fails_clearly_when_missing(self):
        sys.modules.pop("run_pipeline", None)
        import run_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HOME": tmp}, clear=False):
                os.environ.pop("VOXCPM2_PYTHON", None)
                with mock.patch("importlib.util.find_spec", return_value=None):
                    with self.assertRaises(SystemExit):
                        run_pipeline.resolve_voxcpm_python(None)


class InstallerTests(unittest.TestCase):
    def test_install_sh_prevents_self_deletion_and_supports_universal_targets(self):
        with tempfile.TemporaryDirectory() as tmp_home:
            # Case 1: Repo cloned directly inside ~/.agents/skills/voicestudio-hyperframes-pipeline
            direct_clone = Path(tmp_home) / ".agents" / "skills" / "voicestudio-hyperframes-pipeline"
            direct_clone.mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "install.sh", direct_clone / "install.sh")
            (direct_clone / "SKILL.md").write_text("# test skill\n")

            env = {**os.environ, "HOME": tmp_home}
            proc = subprocess.run(
                ["bash", str(direct_clone / "install.sh"), "--target", "agents"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue((direct_clone / "SKILL.md").is_file(), "install.sh deleted its own SKILL.md!")

            # Case 2: Universal targets (cursor, custom --dir)
            custom_dir = Path(tmp_home) / "custom-agent-skills"
            proc_cursor = subprocess.run(
                ["bash", str(REPO_ROOT / "install.sh"), "--target", "cursor"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_cursor.returncode, 0, proc_cursor.stderr + proc_cursor.stdout)
            self.assertTrue((Path(tmp_home) / ".cursor" / "skills" / "voicestudio-hyperframes-pipeline" / "SKILL.md").exists())

            proc_custom = subprocess.run(
                ["bash", str(REPO_ROOT / "install.sh"), "--dir", str(custom_dir)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_custom.returncode, 0, proc_custom.stderr + proc_custom.stdout)
            self.assertTrue((custom_dir / "voicestudio-hyperframes-pipeline" / "SKILL.md").exists())


if __name__ == "__main__":
    unittest.main()
