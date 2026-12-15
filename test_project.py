"""Tests for PulseGuard IoT Anomaly Detection."""

import unittest

from ml_engine import SensorStreamDetector, batch_simulate, generate_reading


class TestPulseGuard(unittest.TestCase):
    def test_normal_vs_fault_detection(self) -> None:
        detector = SensorStreamDetector()
        normal = detector.score_reading(generate_reading("normal"))
        self.assertFalse(normal["is_anomaly"])

        fault = detector.score_reading(generate_reading("bearing_wear"))
        self.assertTrue(fault["is_anomaly"])
        self.assertGreater(fault["anomaly_score"], 0.5)

    def test_batch_simulation_detects_injected_fault(self) -> None:
        results = batch_simulate(steps=25, fault_at=15, fault_mode="overheat")
        self.assertEqual(len(results), 25)
        pre_fault = [r for r in results[:15] if r["is_anomaly"]]
        post_fault = [r for r in results[15:] if r["is_anomaly"]]
        self.assertLessEqual(len(pre_fault), 2)
        self.assertGreaterEqual(len(post_fault), 8)


if __name__ == "__main__":
    unittest.main()
