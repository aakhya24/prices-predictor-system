import math
import unittest

from app import FORM_FIELDS, FORM_SECTIONS, app


class PredictionAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_page_renders_every_model_input(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        for field in FORM_FIELDS:
            self.assertIn(f'name="{field["name"]}"', html)
        self.assertIn("fetch(form.action", html)
        self.assertIn("Math.expm1", html)
        self.assertIn("Estimated sale price - USD", html)
        self.assertIn("Year garage was built", html)
        self.assertIn('placeholder="e.g.', html)

    def test_form_groups_fields_into_the_requested_steps(self):
        expected_sections = [
            "Basic details",
            "Size",
            "Rooms",
            "Basement",
            "Garage",
            "Outdoor",
            "Sale info",
        ]

        self.assertEqual([section["name"] for section in FORM_SECTIONS], expected_sections)
        self.assertEqual(
            {field["section"] for field in FORM_FIELDS},
            set(expected_sections),
        )

    def test_health_endpoint_stays_available(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_predict_endpoint_still_accepts_json_records(self):
        response = self.client.post(
            "/predict",
            json={"Gr Liv Area": 1710, "Overall Qual": 7, "Year Built": 2003},
        )

        self.assertEqual(response.status_code, 200)
        predictions = response.get_json()["predictions"]
        self.assertEqual(len(predictions), 1)
        self.assertTrue(math.isfinite(predictions[0]))


if __name__ == "__main__":
    unittest.main()
