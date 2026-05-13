import * as tf from "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.14.0/dist/tf.min.js";
import * as toxicity from "https://cdn.jsdelivr.net/npm/@tensorflow-models/toxicity@1.2.2/dist/toxicity.min.js";

const TOXICITY_THRESHOLD = 0.85;
const TRUCK_MODEL_URL = "./truck-alert/model.json";

const textInput = document.getElementById("text-input");
const toxicityResult = document.getElementById("toxicity-result");
const runToxicityButton = document.getElementById("run-toxicity");

const imageInput = document.getElementById("image-input");
const imagePreview = document.getElementById("image-preview");
const runTruckButton = document.getElementById("run-truck-alert");
const truckResult = document.getElementById("truck-result");

let toxicityModel = null;
let truckModel = null;
let loadedImage = null;

async function loadToxicityModel() {
  toxicityResult.textContent = "Cargando modelo de toxicidad...";
  toxicityModel = await toxicity.load(TOXICITY_THRESHOLD);
  toxicityResult.textContent =
    "Modelo de toxicidad cargado. Escribe algo y presiona Analizar Toxicidad.";
}

async function loadTruckModel() {
  truckResult.textContent = "Cargando modelo de alerta camión...";
  try {
    truckModel = await tf.loadGraphModel(TRUCK_MODEL_URL);
    truckResult.textContent =
      "Modelo de alerta camión cargado. Selecciona una imagen y presiona Ejecutar alerta de camión.";
  } catch (error) {
    truckResult.textContent =
      "No se pudo cargar el modelo de alerta camión. Revisa la ruta o la disponibilidad del archivo model.json.";
    console.error("Error cargando truck model:", error);
  }
}

function renderImagePreview(file) {
  imagePreview.innerHTML = "";
  if (!file) {
    return;
  }

  const img = document.createElement("img");
  img.alt = "Vista previa de imagen";
  img.src = URL.createObjectURL(file);
  img.onload = () => {
    URL.revokeObjectURL(img.src);
    loadedImage = img;
  };
  imagePreview.appendChild(img);
}

async function analyzeToxicity() {
  if (!toxicityModel) {
    toxicityResult.textContent = "El modelo de toxicidad aún no está cargado.";
    return;
  }

  const text = textInput.value.trim();
  if (!text) {
    toxicityResult.textContent = "Introduce un texto para analizar.";
    return;
  }

  const predictions = await toxicityModel.classify([text]);
  const results = predictions.map((pred) => {
    const match = pred.results[0].match;
    return `${pred.label}: ${match ? "SÍ" : "NO"} (${(pred.results[0].probabilities[1] * 100).toFixed(1)}%)`;
  });

  toxicityResult.textContent = `Texto analizado:\n${text}\n\n${results.join("\n")}`;
}

function preprocessTruckImage(img) {
  const tensor = tf.browser.fromPixels(img).toFloat();
  const resized = tf.image.resizeBilinear(tensor, [224, 224]);
  const normalized = resized.div(255.0);
  const batched = normalized.expandDims(0);
  return batched;
}

async function analyzeTruckAlert() {
  if (!truckModel) {
    truckResult.textContent =
      "El modelo de alerta camión no está cargado o no está disponible.";
    return;
  }
  if (!loadedImage) {
    truckResult.textContent = "Selecciona una imagen para analizar.";
    return;
  }

  const input = preprocessTruckImage(loadedImage);
  const prediction = await truckModel.predict(input);
  let score = null;

  if (prediction instanceof tf.Tensor) {
    score = prediction.dataSync()[0];
  } else if (
    Array.isArray(prediction) &&
    prediction.length > 0 &&
    prediction[0] instanceof tf.Tensor
  ) {
    score = prediction[0].dataSync()[0];
  }

  if (score === null) {
    truckResult.textContent =
      "El modelo devolvió una salida inesperada. Revisa el formato de salida del modelo.";
    input.dispose();
    return;
  }

  input.dispose();

  const probability = (score * 100).toFixed(1);
  const isTruck = score >= 0.5;
  truckResult.textContent = `Probabilidad de camión: ${probability}%\nAlerta de camión: ${isTruck ? "SÍ" : "NO"}`;
}

runToxicityButton.addEventListener("click", analyzeToxicity);
runTruckButton.addEventListener("click", analyzeTruckAlert);
imageInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  renderImagePreview(file);
});

loadToxicityModel();
loadTruckModel();
