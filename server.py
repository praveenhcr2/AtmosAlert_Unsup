"""
AtmosAlert SIH26083 — India Heat Stress Regime Atlas Server
Serves the interactive dashboard, live regime classifier, and 7-day forecast API.
"""

import json
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
OUT_DIR = BASE_DIR / "outputs"

ARTIFACTS = joblib.load(OUT_DIR / "model_artifacts.joblib")
SCALER = ARTIFACTS["scaler"]
KMEANS = ARTIFACTS["kmeans"]
FEATURES = ARTIFACTS["features"]
PROFILES = ARTIFACTS["profiles"]

DASHBOARD_JSON_BYTES = (OUT_DIR / "dashboard_data.json").read_bytes()
DASHBOARD_DICT = json.loads(DASHBOARD_JSON_BYTES.decode("utf-8"))
STATE_COORDS = {
    sp["state_ut"]: {
        "location": sp["location"],
        "latitude": sp["latitude"],
        "longitude": sp["longitude"],
    }
    for sp in DASHBOARD_DICT["state_profiles"]
}
STATE_YEAR_CSV_BYTES = (OUT_DIR / "state_year_regimes.csv").read_bytes()


def classify_weather_vector(vals_dict: dict) -> dict:
    vals = np.array([[float(vals_dict[f]) for f in FEATURES]], dtype=float)
    scaled = SCALER.transform(vals)
    cid = int(KMEANS.predict(scaled)[0])
    dists = np.linalg.norm(KMEANS.cluster_centers_ - scaled[0], axis=1)
    inv = 1.0 / (dists + 1e-6)
    probs = inv / inv.sum()

    prof = PROFILES[cid]
    tmax = float(vals_dict["temperature_2m_max"])
    baseline_alert = tmax >= 40.0

    z_scores = {f: round(float(scaled[0][i]), 2) for i, f in enumerate(FEATURES)}
    regime_probs = sorted(
        [
            {
                "regime_id": int(i),
                "name": PROFILES[int(i)]["name"],
                "color": PROFILES[int(i)]["color"],
                "severity": PROFILES[int(i)]["severity"],
                "probability": round(float(probs[i] * 100), 1),
            }
            for i in range(len(PROFILES))
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )

    return {
        "predicted_regime": prof,
        "confidence_pct": round(float(probs[cid] * 100), 1),
        "baseline_40c_triggered": baseline_alert,
        "baseline_gap_note": (
            "Fixed 40°C baseline would NOT trigger a warning, even though multi-variate heat stress is elevated."
            if (not baseline_alert and prof["severity"] in ("Critical", "High"))
            else (
                "Both fixed 40°C baseline and Regime model trigger a warning."
                if baseline_alert
                else "Below both 40°C baseline and high-stress regime thresholds."
            )
        ),
        "z_scores": z_scores,
        "regime_probabilities": regime_probs,
    }


class AtmosAlertHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/sat_tiles/"):
            rel = path.lstrip("/")
            local_tile = WEB_DIR / rel
            if local_tile.exists():
                data = local_tile.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return
            # Fallback proxy to Esri World Imagery for zoom >= 7
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                _, z, x, y_ext = parts
                y = y_ext.split(".")[0]
                try:
                    esri = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                    req = urllib.request.Request(esri, headers={"User-Agent": "AtmosAlert-SIH26083/1.0"})
                    data = urllib.request.urlopen(req, timeout=8).read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except Exception:
                    pass
            self.send_error(404)
            return

        if path == "/api/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(DASHBOARD_JSON_BYTES)))
            self.end_headers()
            self.wfile.write(DASHBOARD_JSON_BYTES)
            return

        if path == "/api/forecast":
            qs = urllib.parse.parse_qs(parsed.query)
            state_ut = qs.get("state", ["West Bengal"])[0]
            info = STATE_COORDS.get(state_ut)
            if not info:
                self._send_json({"error": f"Unknown state_ut: {state_ut}"}, status=400)
                return
            try:
                api_url = (
                    "https://api.open-meteo.com/v1/forecast"
                    f"?latitude={info['latitude']}&longitude={info['longitude']}"
                    "&daily=temperature_2m_mean,temperature_2m_max,apparent_temperature_max,"
                    "relative_humidity_2m_mean,wind_speed_10m_mean,wet_bulb_temperature_2m_mean"
                    "&timezone=Asia%2FKolkata&forecast_days=7"
                )
                req = urllib.request.Request(api_url, headers={"User-Agent": "AtmosAlert-SIH26083/1.0"})
                raw = urllib.request.urlopen(req, timeout=12).read().decode("utf-8")
                daily = json.loads(raw)["daily"]

                days_out = []
                for i, dt in enumerate(daily["time"]):
                    row_vals = {f: daily[f][i] for f in FEATURES}
                    cls = classify_weather_vector(row_vals)
                    days_out.append({
                        "date": dt,
                        **{f: round(float(row_vals[f]), 2) for f in FEATURES},
                        "regime_name": cls["predicted_regime"]["name"],
                        "severity": cls["predicted_regime"]["severity"],
                        "color": cls["predicted_regime"]["color"],
                        "advisory": cls["predicted_regime"]["advisory"],
                        "confidence_pct": cls["confidence_pct"],
                        "baseline_40c_triggered": cls["baseline_40c_triggered"],
                    })

                self._send_json({
                    "state_ut": state_ut,
                    "location": info["location"],
                    "latitude": info["latitude"],
                    "longitude": info["longitude"],
                    "source": "Open-Meteo 7-Day Forecast (No GPS/API Key Required)",
                    "days": days_out,
                })
            except Exception as exc:
                self._send_json({"error": f"Forecast fetch failed: {exc}"}, status=502)
            return

        if path == "/api/export/csv":
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="sih26083_state_year_regimes.csv"')
            self.send_header("Content-Length", str(len(STATE_YEAR_CSV_BYTES)))
            self.end_headers()
            self.wfile.write(STATE_YEAR_CSV_BYTES)
            return

        if path == "/api/health":
            self._send_json({"status": "ok", "model_k": int(KMEANS.n_clusters)})
            return

        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/classify":
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                self._send_json(classify_weather_vector(data))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        self._send_json({"error": "Not found"}, status=404)


def run_server(port: int = 8083):
    server = ThreadingHTTPServer(("127.0.0.1", port), AtmosAlertHandler)
    print(f"AtmosAlert SIH26083 server running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server(8083)
