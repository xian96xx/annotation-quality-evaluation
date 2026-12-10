"""Workbench HTTP API: review queue filter, verdict write-back, export, path traversal guard."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from v5_test_helpers import build_dataset, stage_answer

from aqe_pipeline import providers as pv
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig
from aqe_pipeline.workbench import make_handler


class Scripted(pv.BaseProvider):
    name = "scripted"

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        return pv.ProviderResult(text=json.dumps(stage_answer(prompt)))


class TestWorkbench(unittest.TestCase):
    def test_review_queue_verdict_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0))
            pipe = Pipeline(cfg, Scripted("s"), log=lambda *a: None)
            pipe.ingest()
            pipe.advance()
            pipe.finalize()
            pipe.conn.close()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg.db_path, cfg.workdir))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                def get(path):
                    with urllib.request.urlopen(base + path, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                def post(path, obj=None):
                    req = urllib.request.Request(base + path, data=json.dumps(obj or {}).encode("utf-8"),
                                                 headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                review = get("/api/items?filter=review")["items"]
                self.assertEqual(sorted(i["image"] for i in review), ["c_invalid.jpg", "d_oob.jpg"])
                self.assertTrue(all(i["reason_text"] for i in review))
                self.assertEqual(len(get("/api/items?filter=all")["items"]), 5)  # protected keyframe hidden
                d = next(i for i in review if i["image"] == "d_oob.jpg")
                self.assertTrue(post("/api/verdict", {"box_id": d["box_id"], "verdict": "不采纳", "note": "t"})["ok"])
                with self.assertRaises(urllib.error.HTTPError):
                    post("/api/verdict", {"box_id": d["box_id"], "verdict": "maybe"})
                self.assertEqual(get("/api/stats")["human_reviewed"], 1)

                ex = post("/api/export")
                self.assertEqual(ex["json_files"], 5)
                doc = json.loads((cfg.workdir / "export" / "d_oob.json").read_text(encoding="utf-8"))
                self.assertIn("aqe:human_rejected_original_kept", doc["shapes"][0]["description"])
                self.assertEqual(doc["shapes"][0]["points"][0], [560.0, 290.0])  # original geometry kept

                with urllib.request.urlopen(base + "/files/" + d["compare_path"], timeout=5) as r:
                    self.assertEqual(r.read(2), b"\xff\xd8")
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(base + "/files/../../tasks.csv", timeout=5)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
