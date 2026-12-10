# Calibrazione stereoscopica e mappa di profondità

La stima della distanza 3D si basa sulla triangolazione epipolare tra i due sensori della stereocamera Global Shutter.

Implementazione: moduli in `mar-vision-service/camera/` (algoritmo **StereoSGBM** / varianti configurabili via env).

---

## Principio

Due ottiche parallele separate dalla baseline $B$. Un punto $P$ si proietta a $x_L$ e $x_R$:

$$d = x_L - x_R \qquad Z = \frac{f \cdot B}{d}$$

| Simbolo | Significato |
| :--- | :--- |
| $Z$ | Distanza lungo l’asse ottico |
| $f$ | Focale effettiva in pixel |
| $B$ | Baseline (tipicamente ~6.0 cm sulla camera in uso) |
| $d$ | Disparità in pixel |

---

## Parametri StereoSGBM tipici

| Parametro | Valore di partenza | Note |
| :--- | :--- | :--- |
| `minDisparity` | `0` | |
| `numDisparities` | `64` (multiplo di 16) | Aumentare per oggetti molto vicini |
| `blockSize` | `9` (dispari) | Valori più alti → mappa più liscia |
| `P1` / `P2` | $8\cdot3\cdot b^2$ / $32\cdot3\cdot b^2$ | Smoothness |
| `disp12MaxDiff` | `1` | Consistenza L↔R |
| `uniquenessRatio` | `10` | |

Su RPi i divisor di carico `MAR_SGBM_DIV` / `MAR_RECT_DIV` riducono risoluzione di lavoro senza ritoccare questi coefficienti a mano.

---

## Distanza sugli oggetti YOLO

Per ogni bounding box:

1. Si prende il ROI centrale (~50% della box) per ridurre lo sfondo.
2. Si calcola la **mediana** delle disparità valide ($d > 1$).
3. Si applica $Z = f B / d_{\text{med}}$.
4. Il valore annotato sul frame viene pubblicato nelle detection MQTT verso `mar-decision-engine`.

---

## Procedura pratica

1. Montare la camera fissa, illuminazione stabile, target a scacchiera o piano testurizzato.
2. Verificare allineamento epipolare (linee orizzontali corrispondono tra left/right).
3. Confrontare distanze note (metro) vs mediana depth su ROI a 0.5 / 1 / 2 m.
4. Se il bias è sistematico, ricalibrare intrinseci/estrinseci e rieseguire il servizio.
5. Validare anche il canale `ground_hazard` su soglie 40/70/120 cm allineate a `safety_bands`.
