# 01 — PulseGuard: Streaming IoT Predictive Maintenance

## Preview

![01-pulseguard-anomaly-iot preview](assets/preview.png)


**Domain:** Industrial IoT & Predictive Maintenance  
**ML Approach:** Online EWMA (Exponentially Weighted Moving Average) + Multivariate RMS Z-Score Drift Detection (with anomaly-gated baseline updates to prevent model poisoning).

## Quickstart
```bash
python3 test_project.py
python3 server.py
```
Open `http://127.0.0.1:8001` in your browser.

## Hackathon Demo Flow
1. Start the live stream on **Healthy Operation** to show baseline adaptation.
2. Switch to **Inject: Bearing Vibration** or **Thermal Overheat** and watch the RMS-Z spike above the red threshold and identify the primary sensor driver.
