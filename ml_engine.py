"""PulseGuard IoT Anomaly Detection Engine.

Implements streaming EWMA (Exponentially Weighted Moving Average),
rolling Z-score drift detection, and Mahalanobis-like diagonal
multivariate anomaly scoring over multi-sensor industrial telemetry.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List


SENSOR_BASELINES = {
    "temperature_c": (68.0, 2.2),
    "vibration_mm_s": (2.4, 0.35),
    "rpm": (1450.0, 22.0),
    "voltage_v": (230.0, 2.5),
}


@dataclass
class SensorStreamDetector:
    """Online multivariate anomaly detector for industrial sensor streams."""

    alpha: float = 0.2
    z_threshold: float = 2.8
    ewma_mean: Dict[str, float] = field(default_factory=dict)
    ewma_var: Dict[str, float] = field(default_factory=dict)
    samples_seen: int = 0

    def __post_init__(self) -> None:
        if not self.ewma_mean:
            for key, (mean, std) in SENSOR_BASELINES.items():
                self.ewma_mean[key] = mean
                self.ewma_var[key] = std ** 2

    def score_reading(self, reading: Dict[str, float]) -> Dict[str, object]:
        """Score a single sensor reading and update online statistics if healthy."""
        z_scores: Dict[str, float] = {}
        sq_sum = 0.0

        for key in SENSOR_BASELINES:
            val = float(reading.get(key, SENSOR_BASELINES[key][0]))
            mean = self.ewma_mean[key]
            std = max(math.sqrt(self.ewma_var[key]), 1e-3)
            z = (val - mean) / std
            z_scores[key] = round(z, 3)
            sq_sum += z * z

        # Root-mean-square Mahalanobis-style distance across sensors
        rms_z = math.sqrt(sq_sum / len(SENSOR_BASELINES))
        anomaly_prob = 1.0 / (1.0 + math.exp(-1.6 * (rms_z - self.z_threshold)))
        is_anomaly = rms_z >= self.z_threshold or any(abs(z) >= 3.4 for z in z_scores.values())

        # Only adapt baseline on non-anomalous readings to prevent poisoning
        if not is_anomaly:
            for key in SENSOR_BASELINES:
                val = float(reading.get(key, self.ewma_mean[key]))
                prev_mean = self.ewma_mean[key]
                new_mean = self.alpha * val + (1.0 - self.alpha) * prev_mean
                diff = val - new_mean
                new_var = self.alpha * (diff * diff) + (1.0 - self.alpha) * self.ewma_var[key]
                self.ewma_mean[key] = new_mean
                self.ewma_var[key] = max(new_var, 1e-4)

        self.samples_seen += 1
        top_sensor = max(z_scores.items(), key=lambda item: abs(item[1]))

        return {
            "reading": {k: round(float(reading[k]), 3) for k in SENSOR_BASELINES},
            "z_scores": z_scores,
            "rms_z": round(rms_z, 3),
            "anomaly_score": round(anomaly_prob, 4),
            "is_anomaly": is_anomaly,
            "primary_driver": top_sensor[0],
            "severity": (
                "CRITICAL" if rms_z >= 4.0 else "WARNING" if is_anomaly else "NORMAL"
            ),
            "samples_seen": self.samples_seen,
        }


def generate_reading(fault_mode: str = "normal", rng: random.Random | None = None) -> Dict[str, float]:
    """Generate a realistic synthetic telemetry sample, optionally with a fault."""
    r = rng or random
    sample = {
        k: r.gauss(mean, std * 0.7) for k, (mean, std) in SENSOR_BASELINES.items()
    }
    if fault_mode == "overheat":
        sample["temperature_c"] += r.uniform(11.0, 18.0)
        sample["rpm"] -= r.uniform(35.0, 75.0)
    elif fault_mode == "bearing_wear":
        sample["vibration_mm_s"] += r.uniform(1.8, 3.2)
        sample["temperature_c"] += r.uniform(4.0, 8.0)
    elif fault_mode == "voltage_sag":
        sample["voltage_v"] -= r.uniform(14.0, 24.0)
        sample["rpm"] -= r.uniform(80.0, 140.0)
    return sample


def batch_simulate(steps: int = 30, fault_at: int = 20, fault_mode: str = "bearing_wear") -> List[Dict[str, object]]:
    """Run a full simulation sequence for testing or demo seeding."""
    detector = SensorStreamDetector()
    rng = random.Random(42)
    results = []
    for idx in range(steps):
        mode = fault_mode if idx >= fault_at else "normal"
        reading = generate_reading(mode, rng=rng)
        scored = detector.score_reading(reading)
        scored["step"] = idx + 1
        results.append(scored)
    return results
