import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  // Tauri expects a fixed port
  server: {
    host: true,
    port: 9001,
    strictPort: true,
    allowedHosts: ['tachikoma', 'localhost', '127.0.0.1'],
    cors: true
  },
  // Tauri production build configuration
  build: {
    // Tauri uses Chromium on Windows and WebKit on macOS and Linux
    target: process.env.TAURI_PLATFORM === 'windows' ? 'chrome105' : 'safari13',
    // Don't minify for debug builds (Vite 8 minifies with Oxc by default)
    minify: !process.env.TAURI_DEBUG,
    // Produce sourcemaps for debug builds
    sourcemap: !!process.env.TAURI_DEBUG,
  },
  // Environment variables prefix for Tauri
  envPrefix: ['VITE_', 'TAURI_'],
});
