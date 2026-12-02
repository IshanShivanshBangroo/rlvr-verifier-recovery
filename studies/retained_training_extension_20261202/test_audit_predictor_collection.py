"""Synthetic software checks, including raw export-to-predictor integration.

Integration mocks only the separately tested training-record audit to keep the
fixture small. Every diagnostic/endpoint response is independently rescored.
No fixture is a model result, and no fixture is retained after the tests.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_predictor_collection as a
import collect_histories as collector
import predictor as p


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def response(q, history, stage, t, correct=True):
    text = "#### " + (q["gold"] if correct else "0.00")
    score = a.independent_score(text, q["gold"], False)
    score.pop("parsed_value")
    return {**q, **score, "text": text, "truncated": False, "history_id": history["history_id"],
            "prompt_index": int(q["task_id"].rsplit("_", 1)[1]), "sample_index": 0,
            "root_lineage_id": history["root_lineage_id"], "stage": stage, "round": t,
            "retained_rounds": collector.retained_rounds(history, stage, t)}


class IndependentAuditTests(unittest.TestCase):
    def test_exact_relative_fault_boundaries(self):
        for answer, accepted in (("18", 1), ("17.99", 0), ("19.999", 1), ("20.01", 0)):
            scored = a.independent_score("#### " + answer, "20.00", False)
            self.assertEqual(a.independent_reward(scored, "20.00", "relative_underestimate_10pct"), accepted)

    def test_negative_integer_fault_uses_floor(self):
        scored = a.independent_score("#### -1.2", "-1.9", False)
        self.assertEqual(a.independent_reward(scored, "-1.9", "integer_part_equal"), 1)
        self.assertEqual(a.independent_reward(scored, "-2.1", "integer_part_equal"), 0)

    def test_duplicate_and_corrupt_evaluation_rejected(self):
        history = p.build_registry()["histories"][0]
        q = collector.make_questions(set(), 1, 1, 1)["diagnostic"][0]
        row = response(q, history, "prefix", 5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            a.audit_evaluations([row, row], [q], history, {("prefix", 5)})
        row["strict_correct"] = False
        with self.assertRaisesRegex(ValueError, "Saved strict_correct"):
            a.audit_evaluations([row], [q], history, {("prefix", 5)})

    def test_changed_prompt_and_prompt_index_are_rejected(self):
        history = p.build_registry()["histories"][0]
        q = collector.make_questions(set(), 1, 1, 1)["diagnostic"][0]
        row = response(q, history, "prefix", 5)
        row["prompt"] = "A different question"
        with self.assertRaisesRegex(ValueError, "Response question differs"):
            a.audit_evaluations([row], [q], history, {("prefix", 5)})
        row["prompt"] = q["prompt"]; row["prompt_index"] = 5
        with self.assertRaisesRegex(ValueError, "mapping differs"):
            a.audit_evaluations([row], [q], history, {("prefix", 5)})

    def test_training_rounds_rewards_updates_and_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            hd = Path(temp); history = {**p.build_registry()["histories"][0], "exposure_rounds": 1}
            pools = collector.make_questions(set())
            schedules = {s: collector.schedule(history, s, n, domain)
                         for s, n, domain in (("prefix", 5, "prefix"), ("clean_source", 1, "exposure"),
                                              ("fault_source", 1, "exposure"))}
            metrics = []
            with (hd / "rollouts.jsonl").open("w") as stream:
                for stage, total, initial in (("prefix", 5, 0), ("clean_source", 1, 5), ("fault_source", 1, 5)):
                    for t in range(1, total + 1):
                        sch = schedules[stage][t - 1]
                        for i, index in enumerate(sch["training_indices"]):
                            for j in range(8):
                                row = response(pools["train"][index], history, stage, t, j < 4)
                                row.update(prompt_index=i, sample_index=j, reward=float(j < 4))
                                stream.write(json.dumps(row) + "\n")
                        metrics.append({"history_id": history["history_id"], "stage": stage, "round": t,
                            "generation_seed": sch["generation_seed"], "update_seed": sch["update_seed"],
                            "optimizer_updated": True, "optimizer_step": initial + t, "data_cursor": t * 8})
            (hd / "training_metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in metrics))
            result = a.audit_training(hd, history, pools, schedules, a.SOURCE_STAGES)
            self.assertTrue(p.is_sha(result["scored_training_records_sha256"]))
            metrics[0]["optimizer_step"] += 1
            (hd / "training_metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in metrics))
            with self.assertRaisesRegex(ValueError, "Optimizer-step"):
                a.audit_training(hd, history, pools, schedules, a.SOURCE_STAGES)

    def test_raw_export_to_fit_prediction_and_heldout_evaluation(self):
        registry = p.build_registry()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root / "prepared"; run = root / "run"
            prepared.mkdir(); run.mkdir()
            pools = collector.make_questions(set())
            write(prepared / "registry.json", registry); write(prepared / "questions.json", pools)
            write(prepared / "schedules.json", {h["history_id"]: {} for h in registry["histories"]})
            for source in (Path(a.__file__), Path(p.__file__)):
                (prepared / source.name).write_bytes(source.read_bytes())
            write(prepared / "FREEZE.json", {"files": {name: a.sha(prepared / name) for name in
                                                       ("registry.json", "questions.json", "schedules.json", "predictor.py", "audit_predictor_collection.py")}})
            freeze_sha = a.sha(prepared / "FREEZE.json")
            manifest = {"freeze_sha256": freeze_sha, "status": "phase_complete_pending_audit"}
            write(run / "manifest.json", manifest)
            def write_endpoints(hd, h, i):
                with (hd / "endpoint.jsonl").open("w") as stream:
                    for arm in a.ARMS:
                        for t in (0, 10, 20, 30):
                            n = 850 + i if arm != "controlled_rollback" else 825 + 2 * i
                            for j, q in enumerate(pools["endpoint"]):
                                stream.write(json.dumps(response(q, h, arm, t, j < n), separators=(",", ":")) + "\n")
            for i, h in enumerate(registry["histories"]):
                hd = run / h["history_id"]; hd.mkdir()
                write(hd / "lineage.json", {**h, "source": "fresh_model_and_new_prefix", "freeze_sha256": freeze_sha,
                                            "runtime": {"device": "cuda", "revision": p.MODEL_REVISION}})
                write(hd / "resume.json", {"completed_stages": list(a.SOURCE_STAGES + a.ARMS if h["split"] == "development" else a.SOURCE_STAGES)})
                (hd / "rollouts.jsonl").write_text(""); (hd / "training_metrics.jsonl").write_text("")
                for stage in a.SOURCE_STAGES + a.ARMS:
                    (hd / stage).mkdir()
                    cp = hd / stage / "final.pt"
                    cp.write_bytes(("synthetic_fixture_only|" + h["history_id"] + stage).encode())
                    write(hd / stage / "final.json", {"sha256": a.sha(cp)})
                with (hd / "diagnostic.jsonl").open("w") as stream:
                    for stage, t, n in (("prefix", 5, 240), ("fault_source", h["exposure_rounds"], 180 + i)):
                        for j, q in enumerate(pools["diagnostic"]):
                            stream.write(json.dumps(response(q, h, stage, t, j < n), separators=(",", ":")) + "\n")
                if h["split"] == "development":
                    write_endpoints(hd, h, i)
            def training_binding(hd, *args):
                return {"scored_training_records_sha256": p.digest(hd.name + "training_fixture"),
                        "checked_training_metrics_sha256": p.digest(hd.name + "metric_fixture")}
            with patch.object(a, "audit_training", side_effect=training_binding):
                dev, dev_outcomes = a.collect_export(prepared, run, "development", True)
                test, _ = a.collect_export(prepared, run, "test")
                model = p.fit(registry, dev, dev_outcomes)
                predictions = p.predict(registry, model, test)
                prediction_path = root / "predictions.json"; write(prediction_path, predictions)
                manifest["prediction_sha256"] = p.digest(predictions); write(run / "manifest.json", manifest)
                for i, h in enumerate(registry["histories"]):
                    if h["split"] == "test":
                        hd = run / h["history_id"]
                        write_endpoints(hd, h, i)
                        write(hd / "resume.json", {"completed_stages": list(a.SOURCE_STAGES + a.ARMS)})
                test_again, test_outcomes = a.collect_export(prepared, run, "test", True, prediction_path)
                self.assertEqual(test, test_again, "Features must remain identical after outcome collection")
                result = p.evaluate(registry, model, test, predictions, test_outcomes)
                self.assertEqual(result["test_histories"], 12)
                self.assertIn("development_selected_threshold", result["policies"])


if __name__ == "__main__":
    unittest.main()
