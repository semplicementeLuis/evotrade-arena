export function safeNum(value: unknown, fallback = 0): number {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return fallback;
  }
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function formatFixed(value: unknown, digits: number, fallback = 0): string {
  return safeNum(value, fallback).toFixed(digits);
}

export function formatPct(value: unknown, digits = 2, fallback = 0): string {
  return `${(safeNum(value, fallback) * 100).toFixed(digits)}%`;
}
