# API e endpoint HTTP — `mar-vision-service`

Il server MJPEG (`server/mjpeg_server.py`) espone stream e status usati da `mar-dashboard`, `mar-mobile` e da qualsiasi client HTTP.

**Porta predefinita: `8443`** (`config.py`, override CLI `--port`).  
In K8s: Service porta 8443, NodePort **30080**.

---

## Stream MJPEG

| Path | Contenuto |
| :--- | :--- |
| `GET /stream` | Frame compositio (alias principale) |
| `GET /stream_left.mjpg` | Occhio sinistro (spesso con overlay) |
| `GET /stream_right.mjpg` | Occhio destro |
| `GET /stream_raw_left.mjpg` | Raw sinistra |
| `GET /stream_raw_right.mjpg` | Raw destra |
| `GET /stream_depth.mjpg` | Depth / disparità a falsi colori |
| `GET /stream_map.mjpg` | Mappa navigazione top-down |

Esempi:

```bash
curl -N http://127.0.0.1:8443/stream_left.mjpg --output /tmp/left.mjpg
open http://127.0.0.1:8443/
```

Via Tailscale/NodePort:

```text
http://<rpi>:30080/stream_left.mjpg
```

La dashboard non punta di norma direttamente all’hostname vision in browser: usa il proxy autenticato `GET /api/video/{left|right}` che inoltra a `mar-vision-service:8443` o `:30080`.

---

## Status JSON

`GET /api/status` (alias legacy `/stato`)

Restituisce telemetria di runtime (FPS stream/depth/YOLO, modello, conteggi, flag abilitazione). Schema esatto: campi popolati in `main.py` via `stream_server.update_status(...)`.

---

## UI nativa

`GET /` serve una pagina HTML di monitoraggio con i principali stream. Utile per debug senza dashboard.

---

## MQTT correlato

Gli endpoint HTTP non sostituiscono i topic:

- `mar/vision/detections`
- `mar/vision/ground_hazard`
- `mar/vision/status`

Il bridge verso la UI live passa da `mar-gateway` (WebSocket), non da questi path HTTP.
