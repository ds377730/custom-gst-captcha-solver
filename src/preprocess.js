// Image preprocessing for GST CAPTCHA using Jimp (pure JS, no native compilation)
// Removes red skew line, binarizes digits, centers and normalizes

const Jimp = require('jimp');
const fs = require('fs');
const path = require('path');

const INPUT_DIR = process.argv[2] || './training-images';
const OUTPUT_DIR = process.argv[3] || './public/processed';

async function preprocessImage(inputPath, outputPath) {
  try {
    const img = await Jimp.read(inputPath);
    const width = img.getWidth();
    const height = img.getHeight();

    // Step 1: Remove red skew line, binarize digits
    img.scan(0, 0, width, height, (x, y, idx) => {
      const r = img.bitmap.data[idx + 0];
      const g = img.bitmap.data[idx + 1];
      const b = img.bitmap.data[idx + 2];

      const isRed = r > 150 && g < 100 && b < 100;
      const isDark = r < 100 && g < 100 && b < 100;

      if (isRed) {
        // Remove red line -> white
        img.bitmap.data[idx + 0] = 255;
        img.bitmap.data[idx + 1] = 255;
        img.bitmap.data[idx + 2] = 255;
      } else if (isDark) {
        // Keep digit -> black
        img.bitmap.data[idx + 0] = 0;
        img.bitmap.data[idx + 1] = 0;
        img.bitmap.data[idx + 2] = 0;
      } else {
        // Background -> white
        img.bitmap.data[idx + 0] = 255;
        img.bitmap.data[idx + 1] = 255;
        img.bitmap.data[idx + 2] = 255;
      }
      img.bitmap.data[idx + 3] = 255;
    });

    // Step 2: Find bounding box of dark pixels
    let minX = width, minY = height, maxX = 0, maxY = 0;
    img.scan(0, 0, width, height, (x, y, idx) => {
      if (img.bitmap.data[idx] < 128) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    });

    // Add padding
    const pad = 10;
    const cropX = Math.max(0, minX - pad);
    const cropY = Math.max(0, minY - pad);
    const cropW = Math.min(width - cropX, maxX - minX + 2 * pad);
    const cropH = Math.min(height - cropY, maxY - minY + 2 * pad);

    const cropped = img.crop(cropX, cropY, cropW, cropH);

    // Step 3: Resize to 64x64
    const resized = cropped.resize(64, 64);

    // Save
    fs.mkdirSync(path.dirname(outputPath), { recursive: true });
    await resized.writeAsync(outputPath);

    return outputPath;
  } catch (err) {
    throw err;
  }
}

async function main() {
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  const files = fs.readdirSync(INPUT_DIR)
    .filter(f => /\.(png|jpg|jpeg)$/i.test(f))
    .sort();

  for (const f of files) {
    await preprocessImage(path.join(INPUT_DIR, f), path.join(OUTPUT_DIR, f));
    console.log(`Processed: ${f}`);
  }
  console.log(`Done. Processed ${files.length} images to ${OUTPUT_DIR}`);
}

main().catch(console.error);
