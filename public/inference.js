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

// Preprocess CAPTCHA image, matching src/train.js preprocessInk().
// The CAPTCHA has a wavy 1px grid + gray gradient background + red line over pure-black
// digits. Keep only near-black pixels, then 2x2 morphological opening removes the thin
// grid lines while keeping the thicker digit strokes.
function preprocessCaptcha(imgElement) {
  const w = imgElement.naturalWidth || imgElement.width;
  const h = imgElement.naturalHeight || imgElement.height;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imgElement, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;

  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      ink[y * w + x] = (x >= 3 && x <= w - 4 && y >= 3 && y <= h - 4 && r < 40 && g < 40 && b < 40) ? 1 : 0;
    }
  }
  const er = new Uint8Array(w * h);
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      if (ink[y * w + x] && ink[y * w + x + 1] && ink[(y + 1) * w + x] && ink[(y + 1) * w + x + 1]) {
        er[y * w + x] = 1;
      }
    }
  }
  const op = new Uint8Array(w * h);
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      if (er[y * w + x]) {
        op[y * w + x] = 1;
        op[y * w + x + 1] = 1;
        op[(y + 1) * w + x] = 1;
        op[(y + 1) * w + x + 1] = 1;
      }
    }
  }
  return { width: w, height: h, op };
}

// Segment digits from preprocessed ink map.
// CAPTCHA digits touch horizontally, so split the digit bounding box into 6 equal slots.
function segmentDigits(pre) {
  const w = pre.width;
  const h = pre.height;
  const op = pre.op;
  let minx = w, maxx = -1, miny = h, maxy = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (op[y * w + x]) {
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
      }
    }
  }
  if (maxx < minx) {
    minx = 3; maxx = w - 4; miny = 3; maxy = h - 4;
  }

  const numDigits = 6;
  const bw = maxx - minx + 1;
  const regions = [];
  for (let i = 0; i < numDigits; i++) {
    const x0 = minx + Math.floor(i * bw / numDigits);
    const x1 = minx + Math.floor((i + 1) * bw / numDigits);
    regions.push([x0, x1, miny, maxy]);
  }
  return regions;
}

// Extract digit image from region and resize to 28x28
function extractDigit(pre, x0, x1, y0, y1) {
  const sw = Math.max(1, x1 - x0);
  const sh = Math.max(1, y1 - y0 + 1);

  const slot = document.createElement('canvas');
  slot.width = sw;
  slot.height = sh;
  const sctx = slot.getContext('2d', { willReadFrequently: true });
  const slotData = sctx.createImageData(sw, sh);
  const sd = slotData.data;
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const inkOn = pre.op[(y0 + y) * pre.width + (x0 + x)];
      const i = (y * sw + x) * 4;
      const v = inkOn ? 0 : 255;
      sd[i] = v; sd[i + 1] = v; sd[i + 2] = v; sd[i + 3] = 255;
    }
  }
  sctx.putImageData(slotData, 0, 0);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = 28;
  outCanvas.height = 28;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  outCtx.fillStyle = 'white';
  outCtx.fillRect(0, 0, 28, 28);
  outCtx.imageSmoothingEnabled = true;
  outCtx.drawImage(slot, 0, 0, sw, sh, 0, 0, 28, 28);

  return outCanvas;
}

// Convert canvas to tensor for model input
function canvasToTensor(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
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
  for (const [x0, x1, y0, y1] of regions) {
    const digitCanvas = extractDigit(preprocessed, x0, x1, y0, y1);
    const tensor = canvasToTensor(digitCanvas);

    const prediction = model.predict(tensor);
    const probs = await prediction.data();
    prediction.dispose();
    let digitIndex = 0;
    for (let k = 1; k < DIGIT_CLASSES.length; k++) {
      if (probs[k] > probs[digitIndex]) digitIndex = k;
    }
    const confidence = probs[digitIndex];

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
