# Troubleshooting — `mar-vision-service`

---

## Nessuno stream / connessione rifiutata

1. Verificare che il processo sia in ascolto su **8443**:
   ```bash
   curl -sI http://127.0.0.1:8443/api/status
   ```
2. In Docker Compose, se hai mappato `8080:8080` ma il container espone 8443, la pubblicazione host è sbagliata. Usare `8080:8443` oppure `8443:8443`.
3. In K8s usare NodePort **30080** (target 8443), non 8080/30843.
4. Controllare privilegi `/dev` e che la stereocamera risulti in `lsusb` / `/dev/video*`.

---

## FPS bassi su Raspberry Pi 5

- Ridurre carico: `MAR_YOLO_IMGSZ=256`, `MAR_YOLO_PERIOD_S=0.5`, `MAR_SGBM_DIV=4`, `MAR_RECT_DIV=2`, `MAR_STREAM_MAX_W=1280`, `MAR_TARGET_STREAM_FPS=15` (valori già tipici nei manifest K8s).
- Disattivare YOLO per isolare: `MAR_YOLO_ENABLE=0`.
- Evitare client MJPEG multipli contemporanei ad alta risoluzione.

---

## Video assenti in `mar-dashboard`

1. Aprire direttamente `http://<host>:8443/` (o `:30080`) e verificare gli stream.
2. Controllare le settings dashboard (`leftStreamUrl` / `rightStreamUrl` o proxy `/api/video/...`).
3. Se si passa da Authelia/Cloudflare, verificare che la sessione SSO sia valida e che Caddy instradi `mar-vision` verso `mar-vision-service:8443`.

---

## Detection assenti / MQTT vuoto

1. `MAR_YOLO_ENABLE` deve essere `1` e il peso `models/yolov8n.pt` presente.
2. Verificare publish: sottoscriversi a `mar/vision/detections` su Mosquitto.
3. Controllare log del container per errori Torch/NCNN/OpenCV.

---

## Depth instabile / hazard spurious

1. Rieseguire calibrazione stereo ([`CALIBRATION.md`](CALIBRATION.md)).
2. Controllare allineamento meccanico e sync USB 3.0 (cavo/porta).
3. Verificare soglie condivise con decision-engine (`safety_bands` 40/70/120 cm) e env `MAR_RISK_*` / `MAR_FOV_*`.

---

## Conflitto porta con altri servizi

8443 è la porta del **solo** vision-service. Il gateway usa 8765; la dashboard 3000. Non confondere con NodePort esterni (30080/30765/30000).
