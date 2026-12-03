"""Native diagnostic upgrades preserve the original run and committed checkpoint hash."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import diagnostic_upgrade as upgrade
import train


class DiagnosticUpgradeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.old = dict(protocol="olmoe-0924-native-bf16-v1", precision_backend="native_bf16",
                        scheme="bf16", steps=512, world=4, seed=42, accum=2, lr=.0004,
                        data_sha256="packed-data", model_config={"top_k": 8},
                        zero_config={"bf16": {"enabled": True}}, code_sha256=upgrade.NATIVE_V0_CODE.copy())
        self.current = copy.deepcopy(self.old)
        self.current.update(diagnostics=dict(interval=8, samples=128),
                            code_sha256=dict(upgrade.DIAGNOSTIC_RELEASE_CODE, **{"diagnostic_probe.py": "abc"}))
        self.args = train.arguments(["--data", directory.name, "--output", directory.name])
        self.spec = self.output / "run.json"
        self.sidecar = self.output / "diagnostic_config.json"

    def checkpoint(self, step):
        tag = f"step-{step:08d}-abcdef123456"
        folder = self.output / "checkpoints" / tag
        folder.mkdir(parents=True)
        (folder / "shard").write_bytes(b"checkpoint")
        train.json_file(folder / "committed.json", {
            "version": 1, "run_hash": train.fingerprint(self.old), "step": step, "files": {"shard": 10},
        })
        return tag

    def test_compatible_sources_match_this_distribution(self):
        root = Path(upgrade.__file__).resolve().parent
        for path, digest in upgrade.DIAGNOSTIC_RELEASE_CODE.items():
            self.assertEqual(train.sha256(root / path), digest, path)

    def test_existing_native_checkpoint_selects_same_hash_and_persists_coverage(self):
        self.spec.write_text(json.dumps(self.old, indent=1))
        original_bytes = self.spec.read_bytes()
        tag = self.checkpoint(64)
        historical = upgrade.resolve_identity(self.output, self.current)
        self.assertEqual(historical, self.old)
        self.assertEqual(train.choose_resume(self.args, historical), (64, tag))
        doc = upgrade.ensure_diagnostic_config(self.output, self.current, historical, 64)
        self.assertEqual(doc["run_hash"], train.fingerprint(self.old))
        self.assertTrue(doc["upgraded_from_native_v0"])
        self.assertEqual(doc["first_eligible_operator_update"], 65)
        raw = self.sidecar.read_bytes()
        self.assertEqual(upgrade.resolve_identity(self.output, self.current), self.old)
        self.assertEqual(upgrade.ensure_diagnostic_config(self.output, self.current, historical, 128), doc)
        self.assertEqual(self.sidecar.read_bytes(), raw)
        self.assertEqual(self.spec.read_bytes(), original_bytes)

    def test_fresh_run_records_initial_coverage_and_is_strict_on_resume(self):
        chosen = upgrade.resolve_identity(self.output, self.current)
        self.assertFalse(self.spec.exists())
        self.assertIs(chosen, self.current)
        self.assertEqual(train.choose_resume(self.args, chosen), (0, None))
        doc = upgrade.ensure_diagnostic_config(self.output, self.current, chosen, 0)
        self.assertEqual(doc["run_hash"], train.fingerprint(chosen))
        self.assertFalse(doc["upgraded_from_native_v0"])
        self.assertEqual(doc["first_eligible_operator_update"], 1)
        self.assertEqual(upgrade.resolve_identity(self.output, self.current), self.current)
        self.sidecar.unlink()
        with self.assertRaisesRegex(ValueError, "missing diagnostic_config"):
            upgrade.ensure_diagnostic_config(self.output, self.current, chosen, 8)

    def test_resume_pre_diagnostic_release_with_probes_still_disabled(self):
        train.json_file(self.spec, self.old)
        disabled = {**self.old, "code_sha256": upgrade.DIAGNOSTIC_RELEASE_CODE.copy()}
        effective = upgrade.resolve_identity(self.output, disabled)
        self.assertEqual(effective, self.old)
        self.assertIsNone(upgrade.ensure_diagnostic_config(self.output, disabled, effective, 0))
        self.assertFalse(self.sidecar.exists())

    def test_refuses_unverified_or_changed_training_implementations_and_settings(self):
        for field, value in (("protocol", "olmoe-v100-pretrain-v1"), ("steps", 513),
                             ("world", 8), ("scheme", "mxfp8_train"),
                             ("data_sha256", "other"), ("model_config", {}), ("zero_config", {})):
            with self.subTest(field=field):
                train.json_file(self.spec, dict(self.old, **{field: value}))
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    upgrade.resolve_identity(self.output, self.current)
        for filename in self.old["code_sha256"]:
            with self.subTest(filename=filename):
                historical = copy.deepcopy(self.old)
                historical["code_sha256"][filename] = "other"
                train.json_file(self.spec, historical)
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    upgrade.resolve_identity(self.output, self.current)
                train.json_file(self.spec, self.old)
                changed = copy.deepcopy(self.current)
                changed["code_sha256"][filename] = "other"
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    upgrade.resolve_identity(self.output, changed)
        changed = copy.deepcopy(self.current)
        changed["code_sha256"]["different_optimizer.py"] = "other"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            upgrade.resolve_identity(self.output, changed)
        self.assertFalse(self.sidecar.exists())

    def test_migrated_run_locks_diagnostic_code_and_sampling_on_later_resumes(self):
        train.json_file(self.spec, self.old)
        upgrade.ensure_diagnostic_config(self.output, self.current, self.old, 64)
        for field in ("diagnostics", "code_sha256"):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.current)
                if field == "diagnostics":
                    changed["diagnostics"]["interval"] = 16
                else:
                    changed["code_sha256"]["diagnostic_probe.py"] = "other"
                with self.assertRaisesRegex(ValueError, "diagnostic_config.json mismatch"):
                    upgrade.resolve_identity(self.output, changed)
        invalid = json.loads(self.sidecar.read_text())
        invalid["first_eligible_operator_update"] = True
        train.json_file(self.sidecar, invalid)
        with self.assertRaisesRegex(ValueError, "first_eligible"):
            upgrade.resolve_identity(self.output, self.current)

    def test_missing_sidecar_cannot_relabel_existing_samples(self):
        train.json_file(self.spec, self.old)
        journal = self.output / "diagnostics" / "steps"
        journal.mkdir(parents=True)
        (journal / "step-00000064.json.gz").touch()
        with self.assertRaisesRegex(ValueError, "samples are missing"):
            upgrade.resolve_identity(self.output, self.current)


if __name__ == "__main__":
    unittest.main()
