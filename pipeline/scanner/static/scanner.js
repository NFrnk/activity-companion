// Card scanner: capture a photo, let the server recognise it, review and confirm the terms.
const UNSURE_CONFIDENCE = 80; // highlight OCR results below this tesseract confidence

const $ = (id) => document.getElementById(id);
const video = $("preview");
const review = $("review");
const termInputs = [...review.querySelectorAll("input[name=term]")];
let stream = null;
let scan = null; // scan id under review
let busy = false;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function showCamera() {
  scan = null;
  review.hidden = true;
  $("camera-view").hidden = false;
}

async function startCamera(deviceId) {
  stream?.getTracks().forEach((t) => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      width: { ideal: 3840 },
      height: { ideal: 2160 },
    },
  });
  video.srcObject = stream;
  const settings = stream.getVideoTracks()[0].getSettings();
  $("resolution").textContent = `${settings.width}×${settings.height}`;
  localStorage.setItem("cameraId", settings.deviceId);
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  $("camera").replaceChildren(
    ...cams.map((d, i) => new Option(d.label || `Kamera ${i + 1}`, d.deviceId, false, d.deviceId === settings.deviceId)),
  );
}

function grabFrame() {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
}

async function api(method, url, body) {
  const res = await fetch(url, {
    method,
    body: body instanceof FormData ? body : body && JSON.stringify(body),
    headers: body instanceof FormData || !body ? {} : { "Content-Type": "application/json" },
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

async function capture(retakeScan = null) {
  if (busy || !video.videoWidth) return;
  busy = true;
  showCamera();
  setStatus("Erkenne Karte …");
  try {
    const form = new FormData();
    form.append("photo", await grabFrame(), "photo.jpg");
    if (retakeScan) form.append("scan", retakeScan);
    const result = await api("POST", "/scans", form);
    if (result.error) {
      setStatus(`Nicht erkannt: ${result.error}. Karte neu hinlegen und nochmal aufnehmen.`, true);
      await api("DELETE", `/scans/${result.scan}`);
      return;
    }
    showReview(result);
    setStatus("");
  } catch (err) {
    setStatus(`Fehler: ${err.message}`, true);
  } finally {
    busy = false;
  }
}

function showReview(result) {
  scan = result.scan;
  $("scan-id").textContent = scan;
  $("card-image").src = `/scans/${scan}/card.jpg?t=${Date.now()}`;
  $("number").value = result.number ?? "";
  showDuplicates(result.duplicates);
  result.terms.forEach((t, i) => {
    termInputs[i].value = t.text;
    termInputs[i].classList.toggle("unsure", t.confidence < UNSURE_CONFIDENCE);
    termInputs[i].title = `OCR-Sicherheit ${Math.round(t.confidence)}`;
  });
  $("camera-view").hidden = true;
  review.hidden = false;
  (termInputs.find((i) => i.classList.contains("unsure")) ?? $("number")).focus();
}

function showDuplicates(scans) {
  $("duplicate").hidden = !scans.length;
  $("duplicate").textContent = scans.length
    ? `Nummer schon gespeichert in Scan ${scans.join(", ")} – doppelt gescannt? Dann verwerfen.`
    : "";
}

$("number").addEventListener("change", async () => {
  const n = $("number").value;
  showDuplicates(n ? await api("GET", `/scans/${scan}/duplicates?number=${n}`) : []);
});

review.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const number = $("number").value ? Number($("number").value) : null;
    const body = { number, points: Number($("points").value), texts: termInputs.map((i) => i.value) };
    const { confirmed } = await api("PUT", `/scans/${scan}`, body);
    $("confirmed").textContent = confirmed;
    setStatus(`Scan ${scan} gespeichert (Karte ${number ?? "ohne Nummer"}).`);
    showCamera();
  } catch (err) {
    setStatus(`Fehler beim Speichern: ${err.message}`, true);
  }
});

$("discard").addEventListener("click", discard);
$("retake").addEventListener("click", () => capture(scan));

async function discard() {
  await api("DELETE", `/scans/${scan}`);
  setStatus(`Scan ${scan} verworfen.`);
  showCamera();
}

document.addEventListener("keydown", (e) => {
  if (review.hidden) {
    if (e.code === "Space" && !(e.target instanceof HTMLSelectElement)) {
      e.preventDefault();
      capture();
    }
  } else if (e.code === "Escape") {
    discard();
  } else if (e.code === "KeyR" && e.altKey) {
    e.preventDefault();
    capture(scan);
  }
});

$("points").value = localStorage.getItem("points") ?? "3";
$("points").addEventListener("change", () => localStorage.setItem("points", $("points").value));
$("camera").addEventListener("change", () => startCamera($("camera").value));
startCamera(localStorage.getItem("cameraId")).catch(() =>
  startCamera().catch((err) => setStatus(`Kamera nicht verfügbar: ${err.message}`, true)),
);
