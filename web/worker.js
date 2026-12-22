/* Runs the CPT processing (inverse filter, Qtn, Ic) off the main thread. */
importScripts("model.js");
self.onmessage = (e) => {
  const { id, cpt, gwt, inverse } = e.data;
  try {
    const p = CPTVS.processCPT(cpt, gwt, {
      inverse,
      onProgress: (j, err) => self.postMessage({ id, progress: j, err }),
    });
    self.postMessage({ id, result: p });
  } catch (err) {
    self.postMessage({ id, error: String(err && err.message || err) });
  }
};
