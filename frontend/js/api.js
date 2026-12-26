/**
 * RoomAlign AI — Backend API Client
 * Uses fetch() with FormData for file uploads and JSON for configuration/optimization.
 * Prevents duplicate concurrent requests for the same key.
 */

const DEFAULT_API_BASE = window.ROOMALIGN_API_BASE || "http://localhost:8000";

const inFlightKeys = new Set();

export function getApiBase() {
  return DEFAULT_API_BASE;
}

async function parseResponse(res) {
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  if (!res.ok) {
    const detail = payload?.detail || payload?.message || `HTTP ${res.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

async function withLock(key, fn) {
  if (inFlightKeys.has(key)) {
    throw new Error("A request is already running. Please wait.");
  }
  inFlightKeys.add(key);
  try {
    return await fn();
  } finally {
    inFlightKeys.delete(key);
  }
}

export async function apiGet(path) {
  const res = await fetch(`${DEFAULT_API_BASE}${path}`);
  return parseResponse(res);
}

export async function apiPostJson(path, body, lockKey = path) {
  return withLock(lockKey, async () => {
    const res = await fetch(`${DEFAULT_API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return parseResponse(res);
  });
}

export async function apiPostForm(path, formData, lockKey = path) {
  return withLock(lockKey, async () => {
    const res = await fetch(`${DEFAULT_API_BASE}${path}`, {
      method: "POST",
      body: formData,
    });
    return parseResponse(res);
  });
}
