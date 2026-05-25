# Dataset Description

## Descripción general

El dataset fue construido de manera colaborativa por los integrantes del grupo para el Proyecto 1 del curso IE0435.

Cada compañero aportó imágenes positivas y negativas relacionadas con la detección de contaminaciones en una línea de producción simulada.

Las contaminaciones corresponden a granos de arroz sobre una superficie blanca.

---

## Clases

### Clase positiva
Imágenes con presencia de granos de arroz.

### Clase negativa
Imágenes sin presencia de arroz, aunque pueden contener otros objetos como clips, aros u otros elementos.

---

## Recolección de imágenes

Las imágenes fueron capturadas utilizando teléfonos móviles bajo condiciones relativamente controladas:

- fondo blanco
- iluminación uniforme
- diferentes posiciones y cantidades de objetos

Estas se utilizaron para entrenar el modelo, el cual posteriormente se puso a prueba utilizando las imágenes tomadas por otros compañeros. 

---

## Preprocesamiento

Las imágenes fueron:

1. Convertidas a escala de grises
2. Redimensionadas a 128×128 píxeles
3. Binarizadas:
   - 1 = fondo blanco
   - 0 = objeto presente

Posteriormente, cada imagen fue convertida en un vector fila para construir el dataset tabular.

---

## Dataset final

El dataset grupal final contiene:

- 118 muestras
- 16384 características
- 1 etiqueta de clase

Archivo principal:

dataset_grupo.csv

---

## Limitaciones

El dataset presenta algunas limitaciones:

- Variaciones de iluminación
- Cantidad limitada de muestras
- Posibles diferencias de calidad entre imágenes
- Objetos parcialmente similares visualmente al arroz

Estas limitaciones pueden afectar la capacidad de generalización de los modelos.