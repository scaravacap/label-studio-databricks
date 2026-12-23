"""Pruebas aisladas con imágenes sintéticas, sin perfil ni servicios remotos."""

import io
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml
from PIL import Image

import frames
import prelabel
import publish
import review
import review_epp as epp
import review_formatos as formatos
from config import CHECKPOINTS, CONTROLS, Config, checked, endpoint


CAJA = {"type": "rectanglelabels", "from_name": "label", "to_name": "image",
        "value": {"x": 10, "y": 25, "width": 30, "height": 50, "rectanglelabels": ["Casco"]}}


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "images/samples"
        self.exchange = self.base / "exchange/samples"
        for path in (self.root / "batches", self.root / "epp", self.root.parent / "epp", self.exchange / "exports"):
            path.mkdir(parents=True)
        self.config = MagicMock()
        self.config.samples.side_effect = {"images": self.root, "exchange": self.exchange}.__getitem__
        self.config.table.side_effect = lambda name: name
        self.spark, self.mlflow = MagicMock(), MagicMock()
        self.rows = []
        for i in range(1, 6):
            name = f"obra_{i:02d}"
            path = self.root.parent / "epp" / f"{name}.jpg"
            image = np.full((80, 100, 3), i * 40, dtype=np.uint8)
            image[20:60, 10:40] = 255
            self.assertTrue(cv2.imwrite(str(path), image))
            self.rows.append(dict(id=name, group="epp", width=100, height=80, scene=name,
                                  split="eval" if name in CONTROLS else "train", path=str(path)))
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps(self.rows))
        self.batch = self.root / "batches/epp.json"
        self.exports = self.exchange / "exports/epp.json"

    def human_tasks(self):
        tasks = [prelabel.task_for(row) for row in self.rows]
        for task in tasks:
            task["annotations"] = [{"completed_by": 1, "result": [CAJA]}]
        tasks[3]["annotations"] = []
        tasks[3]["predictions"] = [{"model_version": "v1", "result": [CAJA]}]
        return tasks

    def execute(self, train=True):
        return review.ejecutar(self.spark, self.config, self.base, self.mlflow, "test", train, 1)

    def test_parameters_and_names(self):
        cfg = Config("demo-app", "cat-test", "vision")
        self.assertEqual(str(cfg.samples("images")), "/Volumes/cat-test/vision/demo_app_images/samples")
        self.assertEqual(cfg.table("dataset"), "`cat-test`.`vision`.`demo_app_dataset`")
        for invalid in ("../dir", "name'", "x;y"):
            with self.assertRaises(ValueError):
                endpoint(invalid)
            with self.assertRaises(ValueError):
                Config("demo-app", invalid, "schema")
        weights = self.base / CHECKPOINTS["epp"][0]
        weights.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            checked(weights, "epp")

    def test_local_model_check_does_not_deploy(self):
        args = ["publish.py", "sam", "--profile", "test", "--catalog", "cat", "--schema", "vision",
                "--app-name", "demo-app", "--weights-dir", str(self.base)]
        with (patch.dict("os.environ"), patch("sys.argv", args), patch.object(publish, "artifacts_for"),
              patch.object(publish, "smoke") as smoke, patch.object(publish, "publish") as deploy):
            publish.main()
            smoke.assert_called_once()
            deploy.assert_not_called()

    def test_controls_without_endpoint(self):
        existing = prelabel.task_for(self.rows[0])
        existing["predictions"].append({"model_version": "v1", "result": []})
        self.batch.write_text(json.dumps([existing]))
        for _ in range(2):
            prelabel.run(self.spark, self.config, "controls")
        tasks = json.loads(self.batch.read_text())
        self.assertEqual(len(tasks), 4)
        self.assertEqual(tasks[0], existing)
        self.assertEqual({t["data"]["frame_id"] for t in tasks[1:]}, CONTROLS)
        self.assertTrue(all(not t["predictions"] and t["data"]["score"] is None for t in tasks[1:]))
        self.spark.sql.assert_not_called()

    def test_no_controls_or_references_in_queries(self):
        self.rows[0]["expected"] = "ignorar"
        self.rows[3]["split"] = "reference"
        calls = list(prelabel.requests_for(self.root.parent, self.rows, {}))
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(calls[0][3]), {"image_b64"})
        self.spark.sql.return_value.collect.return_value = []
        list(prelabel.sql_infer(self.spark, "test", calls * 7))
        self.assertEqual(self.spark.sql.call_count, 2)
        sql = self.spark.sql.call_args.args[0]
        self.assertIn("ai_query(", sql)
        self.assertNotIn(calls[0][3]["image_b64"], sql)
        with self.assertRaises(ValueError):
            prelabel.read_image(self.root.parent, str(self.root / "../epp/obra_01.jpg"))

    def test_rest_fallback_when_ai_query_disabled(self):
        pending = [(None, "epp", "detector", {"image_b64": "a"}, None),
                   (None, "epp", "detector", {"image_b64": "b"}, None)]
        spark = MagicMock()
        spark.sql.return_value.collect.side_effect = RuntimeError(
            "403 This feature is either not supported or it has been disabled explicitly for ai_query.")
        with patch("databricks.sdk.WorkspaceClient") as client:
            client.return_value.serving_endpoints.query.side_effect = [
                SimpleNamespace(predictions=['{"objects": []}']), RuntimeError("boom")]
            replies = list(prelabel.sql_infer(spark, "test", pending))
        self.assertEqual(replies, [(0, '{"objects": []}', None), (1, None, "boom")])
        spark.sql.return_value.collect.side_effect = RuntimeError("other")
        with self.assertRaisesRegex(RuntimeError, "other"):
            list(prelabel.sql_infer(spark, "test", pending))

    def serving(self):
        serving = MagicMock()
        serving.state.ready.value = "READY"
        serving.state.config_update.value = "NOT_UPDATING"
        serving.config.served_entities = [SimpleNamespace(entity_name="cat.vision.lab_epp", entity_version="1")]
        return serving

    def epp_inputs(self):
        """Filas como las que escribe frames.py y respuestas como las de prelabel.sql."""
        frame = dict(id="nvr_00024", group="epp", scene="obra.mp4", split="train", time_ms=1000,
                     path=str(self.root / "frames/nvr_00024.jpg"), width=100, height=80)
        (self.root / "frames").mkdir()
        (self.root / "frames/frames.json").write_text(json.dumps([frame]))
        rows = [r for r in self.rows if r["id"] not in CONTROLS] + [frame]
        replies = [dict(path=r["path"], frame_id=r["id"], error=None, model_version="test", batch_id="7",
                        pred=json.dumps({"width": 100, "height": 80, "objects": [
                            dict(box=[0, 5, 30, 40], label="Casco", score=round(0.2 * i, 2))]}))
                   for i, r in enumerate(rows)]
        return rows, frame, replies

    def test_prelabels_rows_match_old_batches(self):
        rows, frame, replies = self.epp_inputs()
        version = "cat.vision.lab_epp:v1:detector"
        # Old path: one request per wanted EPP row, in manifest order, answered by the same payloads.
        by_path = {r["path"]: r["pred"] for r in replies}
        old = [(row, version, None, json.loads(by_path[row["path"]]))
               for row in self.rows + [frame] if row["group"] == "epp" and prelabel.wanted(row)]
        new = prelabel.parse_prelabels(replies[::-1], self.rows + [frame], version, "t", "7")
        self.assertEqual(prelabel.make_batches(new), prelabel.make_batches(old))
        epp, = prelabel.make_batches(new).values()
        self.assertEqual([t["data"]["frame_id"] for t in epp], ["obra_01", "obra_04", "nvr_00024"])
        self.assertEqual(epp[0]["predictions"][0]["model_version"], version)
        for broken in ([dict(replies[0], error="boom", pred=None)] + replies[1:], replies[1:],
                       replies + [dict(replies[0], path=self.rows[1]["path"])], replies + replies[:1]):
            with self.assertRaises(RuntimeError):
                prelabel.parse_prelabels(broken, self.rows + [frame], version, "t", "7")

    def test_epp_batch_from_prelabels_table(self):
        _, _, replies = self.epp_inputs()
        self.spark.sql.return_value.collect.return_value = [MagicMock(asDict=lambda r=r: r) for r in replies]
        with patch("databricks.sdk.WorkspaceClient") as client:
            client.return_value.serving_endpoints.get.return_value = self.serving()
            with self.assertRaisesRegex(ValueError, "batch-id"):
                prelabel.run(self.spark, self.config, "epp", epp_endpoint="test")
            prelabel.run(self.spark, self.config, "epp", epp_endpoint="test", batch_id="7")
        query, = self.spark.sql.call_args.args
        self.assertIn("FROM prelabels WHERE batch_id = :batch_id", query)
        self.assertEqual(self.spark.sql.call_args.kwargs, {"args": {"batch_id": "7"}})
        tasks = json.loads(self.batch.read_text())
        self.assertEqual([t["data"]["frame_id"] for t in tasks[:3]], ["obra_01", "obra_04", "nvr_00024"])
        self.assertEqual({t["data"]["frame_id"] for t in tasks[3:]}, CONTROLS)
        self.spark.createDataFrame.assert_not_called()

    def test_inference_failure_preserves_batch(self):
        self.batch.write_text("[]")
        _, _, replies = self.epp_inputs()
        replies[0].update(pred=None, error="Only base64 data is allowed")
        self.spark.sql.return_value.collect.return_value = [MagicMock(asDict=lambda r=r: r) for r in replies]
        with patch("databricks.sdk.WorkspaceClient") as client:
            client.return_value.serving_endpoints.get.return_value = self.serving()
            with self.assertRaisesRegex(RuntimeError, "errores"):
                prelabel.run(self.spark, self.config, "epp", epp_endpoint="test", batch_id="7")
        self.assertEqual(self.batch.read_text(), "[]")

    def test_python_path_history(self):
        pending = [(self.rows[0], "yoloe", "texto", {"image_b64": "a"}, None)]
        with patch("databricks.sdk.WorkspaceClient") as client, \
                patch.object(prelabel, "sql_infer", return_value=[(0, None, "error")]):
            client.return_value.serving_endpoints.get.return_value = self.serving()
            with self.assertRaisesRegex(RuntimeError, "errores"):
                prelabel.infer(self.spark, {"yoloe": "test"}, pending, {}, "predictions")
        writer = self.spark.createDataFrame.return_value.write.format.return_value.mode.return_value
        writer.saveAsTable.assert_called_once_with("predictions")
        history, _ = self.spark.createDataFrame.call_args.args
        self.assertEqual(history[0][5], "cat.vision.lab_epp:v1:texto")

    def test_visual_text_and_crop_prompts(self):
        rows = [dict(self.rows[0], group="bobinas", id="bobinas_03"),
                dict(self.rows[3], group="cunas", id="cunas_03", roi=[10, 20, 50, 50])]
        reference = self.root / "reference.jpg"
        Image.new("RGB", (100, 80), "gray").save(reference)
        refs = {name: {"image": str(reference), "box": [1, 2, 20, 40]}
                for name in ("bobina_acero_v1", "cuna_rueda_v1")}
        calls = list(prelabel.requests_for(self.root.parent, rows, refs))
        self.assertEqual([r[3]["concept_id"] for r in calls],
                         ["steel coil", "bobina_acero_v1", "cuna_rueda_v1", "cuna_rueda_v1"])
        self.assertEqual(calls[0][3]["reference_b64"], "")
        self.assertEqual(calls[-1][-1], [10, 20, 50, 50])
        self.assertNotEqual(calls[-1][3]["image_b64"], calls[-2][3]["image_b64"])

    def test_multiple_predictions_in_one_task(self):
        row = self.rows[0]
        box = {"objects": [dict(box=[0, 5, 30, 40], label="Casco", score=0.7)]}
        task, = prelabel.make_batches([(row, "a", None, {"objects": []}), (row, "b", None, box)])["epp"]
        self.assertEqual(task["data"]["reason"], "Comparar predicciones")
        self.assertEqual(task["predictions"][0]["result"], [])
        self.assertEqual(task["predictions"][1]["result"][0]["value"]["rectanglelabels"], ["Casco"])
        self.assertNotIn("annotations", task)

    def test_frames_train_only(self):
        cap = MagicMock()
        cap.get.return_value = 2
        video = [(True, np.full((80, 100, 3), v, np.uint8)) for v in (0, 0, 0, 50, 100)]
        cap.read.side_effect = [*video, (False, None)]
        with patch.object(cv2, "VideoCapture", return_value=cap):
            frames.run(self.config, "epp")
        rows = json.loads((self.root / "frames/frames.json").read_text())
        self.assertEqual([r["time_ms"] for r in rows], [0, 2000])
        self.batch.write_text(json.dumps([prelabel.task_for(r) for r in rows]))
        inventory = review._manifiesto(self.root)
        for row in rows:
            self.assertEqual(inventory[Path(row["path"])]["split"], "train")
        cap.release.assert_called_once()

    def test_crop_and_rle_round_trip(self):
        image = Image.new("L", (10, 12), 255)
        image.putpixel((5, 6), 0)
        data = io.BytesIO()
        image.save(data, "PNG")
        region = prelabel.geometry({"width": 50, "height": 30},
                                   dict(mask_b64=prelabel.b64(data.getvalue()), label="Bobina", score=0.9),
                                   (5, 7, 15, 19))
        pixels = formatos.mascara_ls(region["value"]["rle"], 50, 30)
        self.assertEqual(pixels.sum(), 119)
        self.assertEqual(pixels[13, 10], 0)
        self.assertEqual(pixels[7, 5], 1)
        coco = {"images": [], "annotations": []}
        _, objects = formatos.exportar(self.base, coco, "sam", "interactive", ["Bobina"],
                                       np.zeros((30, 50, 3), np.uint8), [region])
        np.testing.assert_array_equal(formatos._mascara_coco(objects[0]["segmentation"]), pixels)
        self.assertAlmostEqual(objects[0]["iou_yolo"], 119 / 120)

    def test_only_submitted_adjudicated_human_work(self):
        human = {"completed_by": {"id": 1}, "result": [CAJA]}
        for invalid in ({"result": [CAJA]}, dict(human, completed_by=None), dict(human, is_auto=True),
                        dict(human, was_cancelled=True), dict(human, result=[]), dict(human, is_draft=True),
                        dict(human, model_version="v1"), dict(human, origin="prediction")):
            self.assertIsNone(review.revision({"annotations": [invalid]})[0])
        self.assertIsNone(review.revision({"annotations": [human, human]})[0])
        control = dict(human, ground_truth=True)
        self.assertEqual(review.revision({"annotations": [human, control]}), (control, None))

    def test_leakage_by_scene_clip_or_content(self):
        for key in ("scene", "clip", "path"):
            rows = [row.copy() for row in self.rows]
            if key == "path":
                Path(rows[0]["path"]).write_bytes(Path(rows[1]["path"]).read_bytes())
            else:
                rows[0][key] = rows[1][key] = "shared"
            self.manifest.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "Fuga"):
                review._manifiesto(self.root)

    def test_export_without_weights_or_training(self):
        self.exports.write_text(json.dumps(self.human_tasks()))
        with patch.object(review, "ajustar") as fit:
            result = self.execute(train=False)
            fit.assert_not_called()
        self.assertEqual(result["filas"], 5)
        self.assertEqual(result["controles_faltantes"], [])
        output = Path(result["salida"]) / "dataset/epp"
        self.assertEqual(len(json.loads((output / "coco_eval.json").read_text())["images"]), 3)
        train = json.loads((output / "coco_train.json").read_text())
        self.assertEqual([obj["bbox"][0] for obj in train["annotations"]], [10, 60])
        self.assertEqual((output / "labels/train/00002.txt").read_text().split()[0], "0")
        self.assertEqual(ET.parse(output / "voc/eval/00001.xml").findtext("object/name"), "Casco")
        self.mlflow.register_model.assert_not_called()

    def test_no_training_without_blind_controls(self):
        tasks = self.human_tasks()
        tasks[1]["predictions"] = [{"model_version": "v1", "result": [CAJA]}]
        tasks[2]["annotations"] = []
        self.exports.write_text(json.dumps(tasks))
        with patch.object(review, "ajustar") as fit:
            result = self.execute()
            fit.assert_not_called()
        self.assertEqual(result["controles_faltantes"], ["obra_02", "obra_03"])

    def test_no_training_from_predictions(self):
        tasks = self.human_tasks()
        self.exports.write_text(json.dumps(tasks[1:]))
        with patch.object(review, "ajustar") as fit:
            result = self.execute()
            fit.assert_not_called()
        self.assertIn("Sin ajuste", result["estado"])
        self.assertEqual(result["filas"], 3)

    def test_training_split_and_matching(self):
        self.exports.write_text(json.dumps(self.human_tasks()))
        with patch.object(review, "ajustar", return_value={"estado": "ok"}) as fit:
            self.execute()
        self.assertEqual(len(fit.call_args.args[4]), 3)
        self.assertEqual([row["id"] for row in fit.call_args.args[5]], ["obra_04"])
        detector = MagicMock(names=["hat", "nohat", "novest", "person", "vest"])
        detector.trainer.last = self.base / "last.pt"
        epp.entrenar(detector, self.base, 1)
        config = yaml.safe_load((self.base / "ajuste.yaml").read_text())
        self.assertEqual(config["train"], "images/train")
        self.assertEqual(config["val"], "images/train")
        box = {"category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.6}
        self.assertEqual(epp._contar([box], [box, box], 1), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
