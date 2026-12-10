# Arduino / attuazione — dove trovare la documentazione

`mar-vision-service` **non** gestisce il firmware motori. La catena corretta è:

```text
vision / lidar / … → MQTT → mar-decision-engine → mar/control/motion
  → mar-serial-bridge → USB 115200 → mar-firmware (Arduino)
```

| Documento | Contenuto |
| :--- | :--- |
| [`../../mar-firmware/README.md`](../../mar-firmware/README.md) | Protocollo `CMD:` / `TLM:`, watchdog, struttura PlatformIO |
| [`../../mar-firmware/ARDUINO_SETUP.md`](../../mar-firmware/ARDUINO_SETUP.md) | Cablaggio pin, upload sketch |
| [`../../mar-serial-bridge/README.md`](../../mar-serial-bridge/README.md) | Heartbeat, dual Arduino, IMU |

Sketch canonico:

```text
mar-firmware/mar_stereovision_controller/mar_stereovision_controller.ino
```

Baud operativo con il bridge: **115200**.
