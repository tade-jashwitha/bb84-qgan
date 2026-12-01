# Frontend visual validation

## Phase 16 result

No actual browser automation or screenshot capture tool was available in this environment. Therefore desktop, laptop, tablet and mobile visual acceptance remains **not performed**. Streamlit AppTest previously exercised app startup, page navigation/rendering, and selected interactions, and the local server health/root endpoints returned HTTP 200; neither is visual QA. No screenshots are included or implied.

The frontend has 11 pages (inventory and data boundaries: [Phase 15 report](../research_v2/PHASE_15_REPORT.md)). The UI uses Streamlit responsive primitives and Matplotlib for the Bloch sphere. Their rendered appearance still needs human review at actual viewport widths.

## Manual browser checklist

Before a faculty presentation, run `python -m pip install -r frontend/requirements.txt`, then from `frontend/` launch `python -m streamlit run app.py --server.address 127.0.0.1`. Use a current desktop browser; capture the browser name/version and viewport dimensions. Inspect all 11 navigation entries.

- Desktop 1440×900, laptop 1366×768, tablet 768×1024, mobile 390×844 (or record actual tested dimensions).
- Check no horizontal overflow, clipped code/math, overlapping columns, cropped charts, unreadable legends, and scroll traps.
- Verify headings/body/axis/tick/footer contrast in light/dark OS/browser settings and 100%, 125%, 200% zoom.
- Inspect gates/states complex numbers and Bloch sphere; noise/BB84 chart; statistics plots; GAN architecture diagram; training gradient chart; Phase 11 partition/baseline charts; assessment validation/errors; finite-key equations and permanent uncertified notice; validation hashes and caveats.
- Exercise valid and invalid numeric controls, zero/negative/out-of-range counts, submit/clear states, missing-result display where possible, and error/empty states.
- Confirm all security limitation text remains visible and no UI suggests key generation, certification, attack optimization, or hardware connection.
- Save screenshots for overview, one math page, benchmark, assessment and finite-key page; record date, browser, viewport and pass/fail notes.

Until this checklist is performed, do not describe the interface as visually validated or presentation-ready.
