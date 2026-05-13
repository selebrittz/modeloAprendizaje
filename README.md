# Modelo Toxicidad + Alerta Camión

Ejemplo en Javascript para usar el modelo de toxicidad de TensorFlow.js y un modelo de alerta de camión.

## Archivos

- `index.html`: Interfaz simple para ingresar texto y cargar una imagen.
- `main.js`: Lógica para cargar el modelo de toxicidad y el modelo de alerta de camión.

## Uso

1. Abrir `index.html` en el navegador.
2. Escribir un texto y presionar "Analizar Toxicidad".
3. Seleccionar una imagen y presionar "Ejecutar alerta de camión".

## Notas

- El modelo de toxicidad se carga desde `https://cdn.jsdelivr.net`.
- El modelo de alerta de camión debe estar disponible en `./truck-alert/model.json`.
- Si tu modelo de camión tiene otra entrada/salida, ajusta `preprocessTruckImage` y la lectura de la predicción.

## Personalización

- Cambia `TOXICITY_THRESHOLD` en `main.js` para controlar la sensibilidad del detector de toxicidad.
- Modifica `TRUCK_MODEL_URL` si tu modelo está alojado en otra ruta.
