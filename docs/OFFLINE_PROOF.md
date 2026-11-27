# Offline proof

SafeDocAI claims to work without the internet. This page explains how that claim is
checked automatically, what the automated check does **not** cover, and the manual
checks the owner has to run to close the claim.

Status: **the automated check passes; no manual run has been recorded yet.** The UI
text "No live egress audit has been run" must stay exactly as it is until the owner
fills in the results table below with real measurements. Do not edit that text
before then.

## 1. Automated check

```bash
npm run build      # the verifier reads dist/ when it exists
npm run verify:offline
```

It writes `reports/offline-proof-<UTC timestamp>.json` and prints a summary. It exits
non-zero if the canary was not caught, if any step failed, or if **any** non-loopback
connection or DNS lookup was attempted.

### How it works

- `scripts/lib/net-guard.mjs` is preloaded with `node --import` into the server, so it
  also runs inside worker threads (tesseract.js runs OCR in a worker). It patches
  `net.Socket.prototype.connect`, `tls.connect`, `dns.lookup`, `dns.promises.lookup`
  and the `dns.resolve*` family — the floor under `fetch`/undici, `http` and `https`.
- Policy: loopback only (`127.0.0.0/8`, `::1`, `localhost`, unix sockets). Everything
  else is appended to `SAFEDOC_NET_LOG` as JSON lines (`time`, `thread`, `api`, `host`,
  `port`) and fails with an `ENETUNREACH`-style error, so a hidden dependency shows up
  as a visible failure instead of silently leaving the machine.
- A canary (`net.connect` to `93.184.216.34:80` plus `dns.lookup("example.com")`)
  runs **first**, from the main thread and from a worker. If it is not blocked *and*
  recorded, the verifier aborts: a guard that does not catch it proves nothing.
- The workflow then runs twice — once with `OLLAMA_SYNTHESIS=0`, once against a fake
  Ollama on `127.0.0.1` (loopback is allowed) — each with its own isolated
  `SAFEDOC_DATA_DIR` and synthetic documents only: health, the app shell and every
  asset URL referenced by it, a text PDF, a PNG with text, a two-page scanned-style
  PDF (both OCR paths), stored-original access, reprocess, delete, and exact,
  structured, cross-document and unrelated questions.

### What it proves

- The server process, its OCR worker and its wording/serving paths make no attempt to
  reach anything outside loopback during the whole workflow.
- Login-free local behaviour keeps working when no model is running.
- Every asset the served shell needs is local.

### What it does NOT prove

- It runs in Node only. It does not exercise the browser, so a browser-side request
  (extension, favicon service, devtools) would not appear here.
- It says nothing about Ollama's own daemon: the model in run 2 is a fake loopback
  server, so Ollama's telemetry or model pulling behaviour is not covered.
- It does not cover `npm install`, `npm run build` resolving anything, model downloads
  or traineddata downloads.
- A clean run is evidence about this machine, this Node version and this date — not a
  permanent property. Re-run it after dependency or version changes.

## 2. Manual checklist (Windows)

Run each scenario in order and keep the evidence file for every step.

1. **Disconnect.** Turn Wi-Fi off and unplug Ethernet, then use the full workflow in the
   browser: idle, upload, OCR a scan, ask, open an original, delete.
2. **Firewall.** Add Windows Defender Firewall **outbound block** rules for `node.exe`
   and for Ollama, then repeat step 1 with the network cable/Wi-Fi back on. The app
   must behave exactly as before.
3. **Observe.** While using the app, record `netstat -ano` and Resource Monitor →
   Network, or capture with Wireshark using a filter that excludes loopback, e.g.
   `not (ip.addr == 127.0.0.1 or ipv6.addr == ::1)`.
4. **Repeat the four moments** — idle, upload, OCR, ask, view, delete — in each setup
   and note what the capture shows.

## 3. Results (to be filled by the owner)

Leave empty until measured. One row per run.

| Date | OS | Node | Ollama version | Scenario | Result | Evidence file |
| ---- | -- | ---- | -------------- | -------- | ------ | ------------- |
|      |    |      |                |          |        |               |
