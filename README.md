# Microservizio: `mar-vision-service`

**Stereo depth (SGBM)**, inferenza **YOLO** on-edge, hazard a terra e streaming **MJPEG**.

Documentazione dettagliata in `docs/`. Specifica di sistema: [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §5.4 §7 §8.

---

## Ruolo

1. Acquisizione sincronizzata stereocamera Global Shutter USB.
2. Rettifica e mappa di disparità / profondità (SGBM).
3. Detection YOLO in thread dedicato (`MAR_YOLO_ENABLE=0` per disattivare).
4. Griglia spaziale 3×3 (`Alto|Centro|Basso` × `SX|Centro|DX`) e ground hazard.
5. Pubblicazione detection/hazard/status su MQTT per il decision-engine.
6. Server HTTP multi-stream per dashboard/mobile.

Il servizio **non** comanda i motori: l’attuazione passa da decision-engine → serial-bridge → firmware.

---

## Porta HTTP

| Sorgente | Porta |
| :--- | ---: |
| Default codice (`config.py`, Dockerfile, K8s container) | **8443** |
| NodePort K8s | **30080** → 8443 |
| Compose root attuale | mappa `8080:8080` (**incoerente** col listener 8443; usare `8080:8443` o `8443:8443`) |

Nota: `STREAM_PORT=8080` nel ConfigMap K8s **non** è letto da `main.py` (usa 8443).

---

## Endpoint HTTP

| Path | Contenuto |
| :--- | :--- |
| `GET /stream` | Frame compositio |
| `GET /stream_left.mjpg` | Sinistra (annotata) |
| `GET /stream_right.mjpg` | Destra |
| `GET /stream_raw_left.mjpg` / `stream_raw_right.mjpg` | Raw |
| `GET /stream_depth.mjpg` | Depth / disparità |
| `GET /stream_map.mjpg` | Mappa navigazione 2D |
| `GET /snapshot_left.jpg` / `snapshot_right.jpg` | Snapshot JPEG |
| `GET /api/status` | JSON FPS, modello, ostacoli |
| `GET /` | Pagina di monitoraggio nativa |

La dashboard usa tipicamente il proxy autenticato `/api/video/{left|right}`.

Dettaglio: [`docs/API_AND_ENDPOINTS.md`](docs/API_AND_ENDPOINTS.md).

---

## Topic MQTT

| Topic | Dir | Contenuto tipico |
| :--- | :--- | :--- |
| `mar/vision/detections` | pub | griglia 3D, objects YOLO, risk, z_*_cm, ground_hazard |
| `mar/vision/command` | pub | command/reason/risk/safety flags (etichette vision) |
| `mar/vision/motion` | pub | stima moto se disponibile |
| `mar/vision/ground_hazard` | pub | quando `z_basso` critico |
| `mar/vision/status` | pub | FPS camera/depth/stream/yolo |

Safety bands allineate a decision-engine: **40 / 70 / 80 cm**. Ground hazard tipico: `z_basso < 40 cm`.

Esempi JSON: [`../ARCHITECTURE.md` §7](../ARCHITECTURE.md).

---

## Env principali

| Env | Tipico K8s / default |
| :--- | :--- |
| `MAR_YOLO_ENABLE` | 1 |
| `MAR_YOLO_PERIOD_S` | 0.5 |
| `MAR_YOLO_IMGSZ` | 256 |
| `MAR_YOLO_MODEL` | yolov8n.pt |
| `MAR_YOLO_OBJ_TTL_S` | 1.5 |
| `MAR_SGBM_DIV` / `MAR_RECT_DIV` | 4 / 2 |
| `MAR_STREAM_MAX_W` | 1280 |
| `MAR_TARGET_STREAM_FPS` | 15 (K8s) / config può differire |
| `MAR_RISK_*` / `MAR_FOV_*` | stabilizzatore / FOV frames |
| `MQTT_BROKER` | mar-mosquitto |

---

## Struttura

```text
mar-vision-service/
├── main.py
├── config.py
├── camera/
├── detector/
├── server/mjpeg_server.py
├── models/yolov8n.pt
├── safety_bands.py
├── scripts/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── API_AND_ENDPOINTS.md
│   ├── CALIBRATION.md
│   ├── TROUBLESHOOTING.md
│   └── ARDUINO_SETUP.md      # punta a mar-firmware
├── requirements.txt
├── requirements-raspberrypi.txt
├── Dockerfile
└── README.md
```

---

## Avvio

```bash
pip install -r requirements.txt   # su RPi: requirements-raspberrypi.txt
python main.py --headless --depth
```

### Verifica

```bash
curl -s http://127.0.0.1:8443/api/status
open http://127.0.0.1:8443/
mosquitto_sub -t 'mar/vision/detections' -v
```

Calibrazione: [`docs/CALIBRATION.md`](docs/CALIBRATION.md).  
Troubleshooting: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
