// Browser-side inference for custom GST CAPTCHA solver
// Runs entirely in the browser using TensorFlow.js

let model = null;
const IMG_SIZE = 28;
const DIGIT_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

async function loadModel() {
  if (model) return model;
  model = await tf.loadLayersModel('./model/model.json');
  console.log('Model loaded');
  return model;
}

// Preprocess CAPTCHA image: remove red line, binarize
function preprocessCaptcha(imgElement) {
  const canvas = document.createElement('canvas');
  canvas.width = imgElement.width;
  canvas.height = imgElement.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imgElement, 0, 0);

  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imageData.data;

  // Remove red skew line, keep dark digits, white background
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];

    const isRed = r > 150 && g < 100 && b < 100;
    const isDark = r < 100 && g < 100 && b < 100;

    if (isRed) {
      data[i] = 255; data[i + 1] = 255; data[i + 2] = 255;
    } else if (isDark) {
      data[i] = 0; data[i + 1] = 0; data[i + 2] = 0;
    } else {
      data[i] = 255; data[i + 1] = 255; data[i + 2] = 255;
    }
    data[i + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

// Segment digits from preprocessed canvas
function segmentDigits(canvas) {
  const ctx = canvas.getContext('2d');
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imgData.data;
  const w = canvas.width;
  const h = canvas.height;

  const colHasDark = new Array(w).fill(false);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      if (data[idx] < 128) colHasDark[x] = true;
    }
  }

  const regions = [];
  let inRegion = false;
  let start = 0;
  for (let x = 0; x < w; x++) {
    if (colHasDark[x] && !inRegion) {
      inRegion = true;
      start = x;
    } else if (!colHasDark[x] && inRegion) {
      inRegion = false;
      regions.push([start, x - 1]);
    }
  }
  if (inRegion) regions.push([start, w - 1]);

  return regions;
}

// Extract digit image from region and resize to 28x28
function extractDigit(canvas, x0, x1) {
  const ctx = canvas.getContext('2d');
  const digitW = x1 - x0 + 1;
  const h = canvas.height;

  const digitCanvas = document.createElement('canvas');
  digitCanvas.width = digitW;
  digitCanvas.height = h;
  const digitCtx = digitCanvas.getContext('2d');
  digitCtx.drawImage(canvas, x0, 0, digitW, h, 0, 0, digitW, h);

  // Resize to 28x28
  const outCanvas = document.createElement('canvas');
  outCanvas.width = 28;
  outCanvas.height = 28;
  const outCtx = outCanvas.getContext('2d');
  outCtx.fillStyle = 'white';
  outCtx.fillRect(0, 0, 28, 28);
  outCtx.drawImage(digitCanvas, 0, 0, 28, 28);

  return outCanvas;
}

// Convert canvas to tensor for model input
function canvasToTensor(canvas) {
  const ctx = canvas.getContext('2d');
  const imgData = ctx.getImageData(0, 0, 28, 28);
  const data = imgData.data;

  const values = new Float32Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) {
    const gray = (data[i * 4] + data[i * 4 + 1] + data[i * 4 + 2]) / 3;
    values[i] = gray < 128 ? 1 : 0;
  }

  return tf.tensor4d(values, [1, 28, 28, 1]);
}

// Solve CAPTCHA from image element
async function solveCaptcha(imgElement) {
  await loadModel();

  // Preprocess
  const preprocessed = preprocessCaptcha(imgElement);

  // Segment digits
  const regions = segmentDigits(preprocessed);

  // Classify each digit
  const results = [];
  for (const [x0, x1] of regions) {
    const digitCanvas = extractDigit(preprocessed, x0, x1);
    const tensor = canvasToTensor(digitCanvas);

    const prediction = model.predict(tensor);
    const probs = await prediction.array();
    const digitIndex = probs[0].indexOf(Math.max(...probs[0]));
    const confidence = Math.max(...probs[0]);

    results.push({
      digit: DIGIT_CLASSES[digitIndex],
      confidence: confidence,
      x0: x0,
      x1: x1
    });

    tensor.dispose();
    digitCanvas.remove();
  }

  const captchaText = results.map(r => r.digit).join('');
  const avgConfidence = results.reduce((sum, r) => sum + r.confidence, 0) / results.length;

  preprocessed.remove();

  return {
    text: captchaText,
    confidence: avgConfidence,
    digits: results
  };
}

// Export for use in HTML
window.GSTCaptchaSolver = {
  loadModel,
  solveCaptcha,
  preprocessCaptcha,
  segmentDigits,
  extractDigit,
  canvasToTensor
};
