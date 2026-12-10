# Architettura di `mar-vision-service`

Modulo di **percezione visiva 3D** del rover M.A.R.: acquisizione stereo, profondità, YOLO, hazard a terra, streaming MJPEG e pubblicazione MQTT.

La topologia di sistema è in [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md).

---

## Pipeline

```mermaid
flowchart LR
  CAM[Stereo USB] --> CAP[camera capture]
  CAP --> RECT[Rettifica]
  RECT --> SGBM[StereoSGBM / depth]
  RECT --> YOLO[YOLO thread]
  SGBM --> HAZ[Ground hazard / griglia]
  YOLO --> DET[detections]
  HAZ --> MQTT[(MQTT mar/vision/*)]
  DET --> MQTT
  RECT --> MJPEG[MultiStreamServer :8443]
  SGBM --> MJPEG
  YOLO --> MJPEG
```

Componenti principali:

| Path | Funzione |
| :--- | :--- |
| `main.py` | Orchestrazione loop, MQTT, avvio server |
| `config.py` | Parametri camera, SGBM, YOLO, stream (porta default **8443**) |
| `camera/` | Acquisizione e depth |
| `detector/` | Wrapper YOLO |
| `server/mjpeg_server.py` | HTTP MJPEG + pagina status + `/api/status` |

YOLO gira in thread separato per non bloccare depth/stream. Disattivazione: `MAR_YOLO_ENABLE=0`.

---

## Contratto verso il resto del sistema

- **Decision engine** consuma `mar/vision/detections` e `mar/vision/ground_hazard` insieme a LiDAR/US/IMU.
- **Dashboard / mobile** consumano gli stream HTTP (diretti o via proxy `/api/video/*`) e lo status.
- **Soglie distanza** allineate a `mar-decision-engine/safety_bands.py` (40 / 70 / 120 cm).

Il servizio **non** comanda i motori: l’attuazione passa da decision-engine → serial-bridge → `mar-firmware`.
