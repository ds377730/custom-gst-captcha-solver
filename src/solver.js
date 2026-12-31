// Node-side inference for the trained GST CAPTCHA model.
// Shared by the MCP server and local evaluation scripts.

const path = require('path');
const fs = require('fs');
const os = require('os');

// Make TensorFlow's native DLL and CUDA 11/cuDNN 8 runtime discoverable on Windows.
// CUDA libraries come from the pip wheels unpacked to tools\cuda11-py (no system CUDA needed).
const projectRoot = path.join(__dirname, '..');
const cudaBase = process.env.CUDA11_HOME || path.join(os.homedir(), 'tools', 'cuda11-py', 'nvidia');
const cudaDirs = ['cublas', 'cuda_nvcc', 'cuda_nvrtc', 'cuda_runtime', 'cudnn', 'cufft', 'curand', 'cusolver', 'cusparse']
  .map((name) => path.join(cudaBase, name, 'bin'))
  .filter((dir) => fs.existsSync(dir));
const nativeDirs = [
  ...cudaDirs,
  path.join(projectRoot, 'node_modules', '@tensorflow', 'tfjs-node-gpu', 'deps', 'lib'),
].filter((dir) => fs.existsSync(dir));
process.env.PATH = nativeDirs.join(path.delimiter) + path.delimiter + process.env.PATH;
if (!process.env.TF_CPP_MIN_LOG_LEVEL) process.env.TF_CPP_MIN_LOG_LEVEL = '2';

const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-node-gpu');
const Jimp = require('jimp');

const MODEL_PATH = path.join(projectRoot, 'public', 'model', 'model.json');
let modelPromise = null;

function loadModel(modelPath = MODEL_PATH) {
  if (!modelPromise) {
    modelPromise = tf.loadLayersModel('file://' + modelPath).catch((err) => {
      modelPromise = null;
      throw err;
    });
  }
  return modelPromise;
}

// Must stay in sync with src/train.js preprocessInk() and public/inference.js preprocessCaptcha().
function preprocessInk(img) {
  const w = img.bitmap.width;
  const h = img.bitmap.height;
  const d = img.bitmap.data;
  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = d[i], g = d[i + 1], b = d[i + 2];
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
  return { w, h, op };
}

async function solveJimpImage(img, model) {
  const { w, h, op } = preprocessInk(img);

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

  const bw = maxx - minx + 1;
  const bh = maxy - miny + 1;
  const digits = [];
  for (let i = 0; i < 6; i++) {
    const x0 = minx + Math.floor(i * bw / 6);
    const x1 = minx + Math.floor((i + 1) * bw / 6);
    const sw = Math.max(1, x1 - x0);

    const slot = new Jimp.Jimp({ width: sw, height: bh, color: 0xFFFFFFFF });
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < sw; x++) {
        if (op[(miny + y) * w + (x0 + x)]) {
          const idx = (y * sw + x) * 4;
          slot.bitmap.data[idx] = 0;
          slot.bitmap.data[idx + 1] = 0;
          slot.bitmap.data[idx + 2] = 0;
        }
      }
    }
    slot.resize({ w: 28, h: 28 });

    const values = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const idx = (y * 28 + x) * 4;
        const gray = (slot.bitmap.data[idx] + slot.bitmap.data[idx + 1] + slot.bitmap.data[idx + 2]) / 3;
        values[y * 28 + x] = gray < 128 ? 1 : 0;
      }
    }

    const tensor = tf.tensor4d(values, [1, 28, 28, 1]);
    const prediction = model.predict(tensor);
    const probs = await prediction.data();
    prediction.dispose();
    tensor.dispose();

    let best = 0;
    for (let k = 1; k < 10; k++) {
      if (probs[k] > probs[best]) best = k;
    }
    digits.push({ digit: String(best), confidence: probs[best] });
  }

  const text = digits.map((d) => d.digit).join('');
  const confidence = digits.reduce((sum, d) => sum + d.confidence, 0) / digits.length;
  return { text, confidence, digits };
}

async function solveImageFile(filePath) {
  const resolved = path.resolve(filePath);
  if (!fs.existsSync(resolved)) {
    throw new Error('Image file not found: ' + resolved);
  }
  const [model, img] = await Promise.all([loadModel(), Jimp.Jimp.read(resolved)]);
  const result = await solveJimpImage(img, model);
  return { ...result, source: resolved };
}

async function solveImageBase64(base64) {
  const cleaned = String(base64).replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '').trim();
  if (!cleaned) throw new Error('image_base64 is empty');
  const buffer = Buffer.from(cleaned, 'base64');
  if (!buffer.length) throw new Error('image_base64 did not decode to any bytes');
  const [model, img] = await Promise.all([loadModel(), Jimp.Jimp.fromBuffer(buffer)]);
  const result = await solveJimpImage(img, model);
  return { ...result, source: 'base64' };
}

module.exports = {
  MODEL_PATH,
  loadModel,
  solveImageFile,
  solveImageBase64,
  solveJimpImage,
};
