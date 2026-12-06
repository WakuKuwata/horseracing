import { useEffect, useState } from "react";

const MAX_TIMEOUT_MS = 2_147_483_647;

export function useBeforePurchaseCutoff(expiresAt: string | null | undefined): boolean {
  const cutoff = Date.parse(expiresAt ?? "");
  const [elapsed, setElapsed] = useState<number>();
  useEffect(() => {
    const remaining = cutoff - Date.now();
    if (!(remaining > 0 && remaining <= MAX_TIMEOUT_MS)) return;
    const timer = window.setTimeout(() => setElapsed(cutoff), remaining);
    return () => window.clearTimeout(timer);
  }, [cutoff]);
  return cutoff > Date.now() && elapsed !== cutoff;
}
