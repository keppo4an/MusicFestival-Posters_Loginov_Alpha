"""Автоматические проверки поиска и базовой готовности интерфейса."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import ENGINE, normalize_query, save_feedback, ui_details, ui_search


class SearchEngineTests(unittest.TestCase):
    def test_catalog_contains_ten_posters(self):
        self.assertEqual(len(ENGINE.posters), 10)
        self.assertEqual(len(ENGINE.searchable_posters), 10)

    def test_all_poster_images_exist(self):
        from PIL import Image

        for poster in ENGINE.searchable_posters:
            with self.subTest(poster=poster["id"]):
                image_path = Path(poster["image_path"])
                self.assertTrue(image_path.is_file())
                with Image.open(image_path) as image:
                    image.verify()

    def test_synonym_search_finds_jazz_poster(self):
        result = ENGINE.search("джазовая афиша с саксофоном и золотой палитрой", 3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["results"][0]["id"], "F002")

    def test_neon_search_finds_electronic_poster(self):
        result = ENGINE.search("неоновая электронная афиша в синем и розовом", 3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["results"][0]["id"], "F001")

    def test_top_k_is_limited_to_three(self):
        result = ENGINE.search("музыкальный фестиваль", 10)
        self.assertLessEqual(len(result["results"]), 3)

    def test_empty_query(self):
        result = ENGINE.search("   ", 3)
        self.assertEqual(result["status"], "empty_query")
        self.assertEqual(result["results"], [])

    def test_unrelated_query_returns_no_matches(self):
        result = ENGINE.search("барочная опера на марсе в стиле стимпанк", 3)
        self.assertEqual(result["status"], "no_matches")
        self.assertEqual(result["results"], [])

    def test_synonym_normalization(self):
        self.assertIn("saxophone", normalize_query("саксофоном"))
        self.assertIn("gold", normalize_query("золотая палитра"))

    def test_feedback_is_saved_without_model_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            feedback_path = Path(tmp) / "feedback.jsonl"
            with patch("app.FEEDBACK_PATH", feedback_path):
                message = save_feedback(
                    "джазовая афиша", "F002", "Подходит по палитре"
                )
            self.assertIn("pending_review", message)
            record = json.loads(feedback_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["poster_id"], "F002")
            self.assertEqual(record["review_status"], "pending_review")
            self.assertFalse(record["model_updated"])

    def test_gradio_search_callback_returns_a_result(self):
        gallery, status, dropdown, feedback = ui_search(
            "джазовая афиша с саксофоном и золотой палитрой", 3
        )
        self.assertGreaterEqual(len(gallery), 1)
        self.assertIn("Найдено", status)
        self.assertIsNotNone(dropdown)
        self.assertEqual(feedback, "")
        self.assertIn("GOLDEN HOUR JAZZ", ui_details("F002"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
