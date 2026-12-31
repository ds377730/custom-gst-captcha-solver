#!/usr/bin/env node
// MCP stdio server exposing the trained GST CAPTCHA model as solve_captcha.
// Run with Node 20 + @tensorflow/tfjs-node-gpu (see src/solver.js for CUDA paths).

const { McpServer } = require('@modelcontextprotocol/sdk/server/mcp.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const { z } = require('zod');
const pkg = require('../package.json');
const { solveImageFile, solveImageBase64 } = require('../src/solver.js');

const server = new McpServer({
  name: 'gst-captcha-solver',
  version: pkg.version,
});

function formatResult(result) {
  const pct = (v) => Math.round(v * 1000) / 10;
  return {
    text: result.text,
    confidence: Number(result.confidence.toFixed(4)),
    confidence_percent: pct(result.confidence),
    digits: result.digits.map((d) => ({
      digit: d.digit,
      confidence: Number(d.confidence.toFixed(4)),
      confidence_percent: pct(d.confidence),
    })),
    source: result.source,
  };
}

server.registerTool(
  'solve_captcha',
  {
    title: 'Solve GST CAPTCHA',
    description:
      'Solve the 6-digit GST CAPTCHA from a local image file or base64 image using the trained custom CNN. ' +
      'Provide exactly one of image_path or image_base64. Returns JSON with the 6-digit text, average confidence, and per-digit confidence.',
    inputSchema: {
      image_path: z.string().optional().describe('Absolute or relative path to a local CAPTCHA image file (png/jpg/jpeg/webp/bmp/gif).'),
      image_base64: z.string().optional().describe('Base64-encoded CAPTCHA image bytes; data:image/...;base64, prefix is accepted.'),
    },
    annotations: {
      readOnlyHint: true,
      openWorldHint: false,
    },
  },
  async ({ image_path, image_base64 }) => {
    try {
      const hasPath = typeof image_path === 'string' && image_path.trim().length > 0;
      const hasBase64 = typeof image_base64 === 'string' && image_base64.trim().length > 0;
      if (hasPath === hasBase64) {
        throw new Error('Provide exactly one of image_path or image_base64.');
      }

      const result = hasPath
        ? await solveImageFile(image_path.trim())
        : await solveImageBase64(image_base64);
      const payload = formatResult(result);

      return {
        content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }],
        structuredContent: payload,
      };
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      return {
        isError: true,
        content: [{ type: 'text', text: JSON.stringify({ error: message }) }],
      };
    }
  }
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  process.stderr.write('[gst-captcha-mcp] ready\n');
}

main().catch((err) => {
  process.stderr.write('[gst-captcha-mcp] fatal: ' + (err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
