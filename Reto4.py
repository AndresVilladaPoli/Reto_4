import cv2
import numpy as np
from collections import deque

# Configuración

RANGOS_HSV = {
    "ROJO_1": ((0, 120, 70), (10, 255, 255)),
    "ROJO_2": ((170, 120, 70), (180, 255, 255)),
    "VERDE":  ((36,  70, 70), (89,  255, 255)),
    "AZUL":   ((90,  70, 70), (130, 255, 255)),
}

COLOR_BGR_TEXTO = {
    "ROJO":  (0, 0, 255),
    "VERDE": (0, 255, 0),
    "AZUL":  (255, 0, 0),
}

# Parámetros de limpieza de máscara
KERNEL = np.ones((5, 5), np.uint8)
AREA_MIN = 1000   # ignora ruidos pequeños
HISTORIA_MAX = 32 # para trazar trayectoria


def mascara_color(hsv):
    masks = {}

    # Rojo
    low1, high1 = RANGOS_HSV["ROJO_1"]
    low2, high2 = RANGOS_HSV["ROJO_2"]
    mask_red = cv2.inRange(hsv, np.array(low1), np.array(high1)) | \
               cv2.inRange(hsv, np.array(low2), np.array(high2))
    masks["ROJO"] = mask_red

    # Verde
    lowg, highg = RANGOS_HSV["VERDE"]
    masks["VERDE"] = cv2.inRange(hsv, np.array(lowg), np.array(highg))

    # Azul
    lowb, highb = RANGOS_HSV["AZUL"]
    masks["AZUL"] = cv2.inRange(hsv, np.array(lowb), np.array(highb))

    # Limpieza morfológica
    for k in list(masks.keys()):
        m = masks[k]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_DILATE, KERNEL, iterations=1)
        masks[k] = m
    return masks


def detectar_objeto(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < AREA_MIN:
        return None
    x, y, w, h = cv2.boundingRect(c)
    M = cv2.moments(c)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else x + w // 2
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else y + h // 2
    return (x, y, w, h, area, (cx, cy))


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No se pudo acceder a la cámara.")

trayectorias = {
    "ROJO":  deque(maxlen=HISTORIA_MAX),
    "VERDE": deque(maxlen=HISTORIA_MAX),
    "AZUL":  deque(maxlen=HISTORIA_MAX),
}

print("Controles: 'q' salir, 's' guardar frame, '+' / '-' ajustar AREA_MIN en vivo.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Preprocesado suave para reducir ruido
    frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)

    # Conversión a HSV
    hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)

    # Segmentación por color
    masks = mascara_color(hsv)

    
    # debug_mask = cv2.merge([masks["AZUL"], masks["VERDE"], masks["ROJO"]])

    # Detección por color
    detecciones = []
    for nombre_color, mask in masks.items():
        info = detectar_objeto(mask)
        if info is not None:
            x, y, w, h, area, (cx, cy) = info
            detecciones.append((nombre_color, x, y, w, h, area, (cx, cy)))

    # Si hay varias detecciones (por reflejos), quedarnos con la de mayor área
    deteccion_final = None
    if detecciones:
        deteccion_final = max(detecciones, key=lambda d: d[5])  # por área

    # Dibujar resultados
    out = frame.copy()

    if deteccion_final is not None:
        color, x, y, w, h, area, (cx, cy) = deteccion_final
        cv2.rectangle(out, (x, y), (x+w, y+h), COLOR_BGR_TEXTO[color], 2)
        etiqueta = f"{color} | area={int(area)}"
        cv2.putText(out, etiqueta, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_BGR_TEXTO[color], 2)
        trayectorias[color].appendleft((cx, cy))
    else:
        # Si no hay detección, no se puntos a la trayectoria
        pass

    # Dibujar trayectorias (líneas)
    for color, pts in trayectorias.items():
        for i in range(1, len(pts)):
            if pts[i] is None or pts[i-1] is None:
                continue
            cv2.line(out, pts[i-1], pts[i], COLOR_BGR_TEXTO[color], 2)

    # Mostrar
    cv2.imshow("Seguimiento de figura por color", out)
    # cv2.imshow("Masks debug (B=AZUL, G=VERDE, R=ROJO)", debug_mask)

    # Controles de teclado
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite("frame_capturado.png", out)
        print("Frame guardado: frame_capturado.png")
    elif key == ord('+'):
        AREA_MIN += 200
        print("AREA_MIN:", AREA_MIN)
    elif key == ord('-'):
        AREA_MIN = max(0, AREA_MIN - 200)
        print("AREA_MIN:", AREA_MIN)

cap.release()
cv2.destroyAllWindows()
