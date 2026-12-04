const INK = {
  c: [10, 140, 200],
  m: [225, 35, 120],
  y: [250, 225, 55],
  k: [28, 26, 30],
};

const PAPER = [247, 243, 229];

const GPU_SCALE = 3;
const FINENESS = 2;

const HALFTONE = {
  spacing: 5,
  kSpacing: 4,
  dotScale: 0.6,
  softness: 0.8,
  angles: { c: 15, m: 75, y: 0, k: 45 },
  desaturate: 0.16,
  fade: 0.2,
};

const VERT_SRC = `
  attribute vec3 aPosition;
  uniform mat4 uModelViewMatrix;
  uniform mat4 uProjectionMatrix;
  void main() {
    gl_Position = uProjectionMatrix * uModelViewMatrix * vec4(aPosition, 1.0);
  }
`;

const FRAG_SRC = `
  precision highp float;

  uniform sampler2D uSource;
  uniform vec2  uResolution;   // physical framebuffer size (canvas × GPU_SCALE)
  uniform vec2  uSourceSize;   // source width × height for cover-crop
  uniform float uFlipX;        // 1.0 = mirror horizontally (front camera)
  uniform float uZoom;         // optical sensor-crop zoom (1.0, 2.0, etc.)
  uniform float uSpacing;      // CMY dot pitch in framebuffer px
  uniform float uKSpacing;     // K dot pitch in framebuffer px
  uniform float uDotScale;
  uniform float uSoftness;     // dot edge half-width in framebuffer px
  uniform float uAngleC;
  uniform float uAngleM;
  uniform float uAngleY;
  uniform float uAngleK;
  uniform vec3  uInkC;
  uniform vec3  uInkM;
  uniform vec3  uInkY;
  uniform vec3  uInkK;
  uniform vec3  uPaper;
  uniform float uDesaturate;
  uniform float uFade;

  // Cover-crop UV: maps a framebuffer pixel position to a source texture UV,
  // preserving the source aspect ratio by cropping the longer axis (like CSS
  // object-fit: cover). Uses native OpenGL orientation (Y=0 at bottom).
  vec2 coverUV(vec2 outPx) {
    vec2 uv = outPx / uResolution;
    if (uFlipX > 0.5) uv.x = 1.0 - uv.x;
    float outAsp = uResolution.x / uResolution.y;
    float srcAsp = uSourceSize.x  / uSourceSize.y;
    if (srcAsp > outAsp) {
      uv.x = (uv.x - 0.5) * (outAsp / srcAsp) + 0.5;
    } else {
      uv.y = (uv.y - 0.5) * (srcAsp / outAsp) + 0.5;
    }
    float zoom = max(uZoom, 1.0);
    uv = (uv - 0.5) / zoom + 0.5;
    return clamp(uv, vec2(0.0), vec2(1.0));
  }

  vec3 sampleAt(vec2 outPx) {
    return texture2D(uSource, coverUV(clamp(outPx, vec2(0.0), uResolution))).rgb;
  }

  float halftone(vec2 px, float angle, float spacing, vec4 chMask) {
    float co = cos(angle), si = sin(angle);
    vec2 gp = vec2(px.x*co + px.y*si, -px.x*si + px.y*co);
    vec2 cell = floor(gp / spacing + 0.5);
    float maxCov = 0.0;
    for (int dj = -1; dj <= 1; dj++) {
      for (int di = -1; di <= 1; di++) {
        vec2 gc   = (cell + vec2(float(di), float(dj))) * spacing;
        vec2 imgP = vec2(gc.x*co - gc.y*si, gc.x*si + gc.y*co);
        vec3 src = sampleAt(imgP);
        float k  = 1.0 - max(max(src.r, src.g), src.b);
        float ik = max(1.0 - k, 0.001);
        vec4 cmyk = clamp(vec4(
          (1.0 - src.r - k) / ik,
          (1.0 - src.g - k) / ik,
          (1.0 - src.b - k) / ik,
          k
        ), 0.0, 1.0);
        float inkVal = dot(cmyk, chMask);
        float R = sqrt(inkVal) * spacing * uDotScale;
        float d = length(gp - gc);
        float e = uSoftness;
        if (d < R + e) {
          float u = clamp((R + e - d) / (2.0 * e + 0.001), 0.0, 1.0);
          maxCov = max(maxCov, u * u * (3.0 - 2.0 * u));
        }
      }
    }
    return maxCov;
  }

  void main() {
    vec2 px = vec2(gl_FragCoord.x, uResolution.y - gl_FragCoord.y);

    float cC = halftone(px, uAngleC, uSpacing,  vec4(1,0,0,0));
    float cM = halftone(px, uAngleM, uSpacing,  vec4(0,1,0,0));
    float cY = halftone(px, uAngleY, uSpacing,  vec4(0,0,1,0));
    float cK = halftone(px, uAngleK, uKSpacing, vec4(0,0,0,1));

    vec3 col = uPaper;
    col *= 1.0 - cC * (1.0 - uInkC);
    col *= 1.0 - cM * (1.0 - uInkM);
    col *= 1.0 - cY * (1.0 - uInkY);
    col *= 1.0 - cK * (1.0 - uInkK);

    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(col, vec3(lum), uDesaturate);
    col = mix(col, uPaper, uFade);

    gl_FragColor = vec4(col, 1.0);
  }
`;

// ─── Globals ───────────────────────────────────────────────────────────────

let video = null;
let showDithered = true;
let flashAlpha = 0;
let htGraphics = null;
let htShader = null;
let photoSource = null;
let cameraFacingMode = "environment";
let detectedModel = "Unknown";
let physicalCameras = {
  ultraWide: null,
  wide: null,
  telephoto: null,
  front: null,
};
let lensOptions = [];
let activeLensId = "1";
let currentDeviceId = null;
let targetShaderZoom = 1.0;
let displayShaderZoom = 1.0;
let cameraSwitchToken = 0;
let isMobile = false;
let photoMode = false;

function setup() {
  isMobile =
    window.innerWidth <= 600 ||
    /iPhone|Android|iPod/i.test(navigator.userAgent || "");

  if (window.innerWidth <= 600) {
    const canvasWidth = window.innerWidth;
    const canvasHeight = (canvasWidth / 600) * 800;
    createCanvas(canvasWidth, canvasHeight);
  } else {
    createCanvas(600, 800);
  }

  noSmooth();

  setupViewportCentering();

  const hasModelOverride = new URLSearchParams(window.location.search).has(
    "model",
  );
  if (isMobile || hasModelOverride) {
    initializeCamerasWithEnumeration();
  } else {
    startDesktopCamera();
  }

  const shutterButton = document.getElementById("shutter-button");
  shutterButton.addEventListener("click", captureImage);

  const flipButton = document.getElementById("flip-button");
  flipButton.addEventListener("click", flipCamera);

  const uploadTrigger = document.getElementById("upload-trigger");
  if (uploadTrigger) {
    uploadTrigger.addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById("photo-upload").click();
    });
  }
  const photoUpload = document.getElementById("photo-upload");
  if (photoUpload) {
    photoUpload.addEventListener("change", (e) => {
      processPhotoFile(e.target.files[0]);
      e.target.value = "";
    });
  }

  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      processPhotoFile(e.dataTransfer.files[0]);
    }
  });

  initHalftoneShader();
}

function syncViewportCenter() {
  const mainEl = document.querySelector("main");
  if (!mainEl) return;
  const vv = window.visualViewport;
  const vw = vv ? vv.width : window.innerWidth;
  const vh = vv ? vv.height : window.innerHeight;
  const offsetTop = vv ? vv.offsetTop : 0;
  const offsetLeft = vv ? vv.offsetLeft : 0;

  mainEl.style.position = "fixed";
  mainEl.style.top = `${offsetTop}px`;
  mainEl.style.left = `${offsetLeft}px`;
  mainEl.style.width = `${vw}px`;
  mainEl.style.height = `${vh}px`;
  mainEl.style.display = "flex";
  mainEl.style.justifyContent = "center";
  mainEl.style.alignItems = "center";
}

function setupViewportCentering() {
  const canvas = document.querySelector("canvas");
  if (canvas) {
    canvas.style.display = "block";
    canvas.style.margin = "0";
  }
  syncViewportCenter();
  window.addEventListener("resize", syncViewportCenter);
  window.addEventListener("orientationchange", () => {
    setTimeout(syncViewportCenter, 100);
  });
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", syncViewportCenter);
    window.visualViewport.addEventListener("scroll", syncViewportCenter);
  }
}

function sourceReady() {
  if (photoMode) return !!(photoSource && photoSource.width > 0);
  return !!(
    video &&
    video.elt &&
    video.elt.readyState >= 2 &&
    video.elt.videoWidth > 0
  );
}

async function captureImage() {
  if (!sourceReady()) return;

  if (video && video.elt && !photoMode) {
    video.elt.pause();
  }

  // Render clean frame without paper flash before encoding
  renderFrame(0);

  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  const hours = String(now.getHours()).padStart(2, "0");
  const minutes = String(now.getMinutes()).padStart(2, "0");
  const seconds = String(now.getSeconds()).padStart(2, "0");
  const base = `${year}-${month}-${day}_img${hours}${minutes}${seconds}`;

  // Capture raw frame from the paused video/photo element into an offscreen canvas (respecting sensor crop zoom).
  function rawBlob() {
    const src = photoMode ? (photoSource?.elt ?? photoSource) : video?.elt;
    if (!src) return Promise.resolve(null);
    const fullW = src.videoWidth || src.naturalWidth || src.width;
    const fullH = src.videoHeight || src.naturalHeight || src.height;
    const zoom = photoMode ? 1.0 : Math.max(displayShaderZoom, 1.0);
    const cropW = Math.round(fullW / zoom);
    const cropH = Math.round(fullH / zoom);
    const sx = Math.round((fullW - cropW) * 0.5);
    const sy = Math.round((fullH - cropH) * 0.5);

    const oc = document.createElement("canvas");
    oc.width = cropW;
    oc.height = cropH;
    const ctx = oc.getContext("2d");
    if (!photoMode && cameraFacingMode === "user") {
      ctx.translate(oc.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(src, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
    return new Promise((resolve) => oc.toBlob(resolve, "image/png"));
  }

  const filteredCanvas = document.querySelector("canvas");
  const filteredBlob = await new Promise((resolve) =>
    filteredCanvas.toBlob(resolve, "image/png"),
  );
  const rawBlobData = await rawBlob();

  flashAlpha = 255;

  if (isMobile && navigator.canShare) {
    try {
      const files = [
        new File([filteredBlob], `${base}_halftone.png`, { type: "image/png" }),
      ];
      if (rawBlobData) {
        files.push(
          new File([rawBlobData], `${base}_raw.png`, { type: "image/png" }),
        );
      }
      if (navigator.canShare({ files })) {
        await navigator.share({ files, title: "Newspaper Cam Photo" });
        if (video && video.elt && !photoMode) video.elt.play();
        return;
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        console.log("Share failed, falling back to download:", err);
      } else {
        if (video && video.elt && !photoMode) video.elt.play();
        return;
      }
    }
    if (video && video.elt && !photoMode) video.elt.play();
  }

  function download(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  }

  download(filteredBlob, `${base}_halftone.png`);
  if (rawBlobData) download(rawBlobData, `${base}_raw.png`);
  if (video && video.elt && !photoMode) video.elt.play();
}

function startDesktopCamera() {
  stopCurrentVideo();
  video = createCapture({
    audio: false,
    video: {
      width: { ideal: 2560 },
      height: { ideal: 1920 },
    },
  });
  video.hide();
}

function stopCurrentVideo() {
  if (!video) return;
  try {
    if (video.elt && video.elt.srcObject) {
      video.elt.srcObject.getTracks().forEach((track) => track.stop());
      video.elt.srcObject = null;
    }
    if (
      htGraphics &&
      htGraphics._renderer &&
      htGraphics._renderer.textures &&
      video.elt
    ) {
      const tex = htGraphics._renderer.textures.get(video.elt);
      if (tex && typeof tex.remove === "function") tex.remove();
      htGraphics._renderer.textures.delete(video.elt);
    }
    video.remove();
  } catch (e) {
    console.warn("Cleanup warning:", e);
  }
  video = null;
}

function classifyCameras(videoDevices) {
  const getCaps = (d) =>
    typeof d.getCapabilities === "function" ? d.getCapabilities() : null;

  const isFront = (d) => {
    const label = (d.label || "").toLowerCase();
    const caps = getCaps(d);
    const facing = caps && Array.isArray(caps.facingMode) ? caps.facingMode : [];
    if (facing.includes("user")) return true;
    return /\b(front|facetime|truedepth|center stage|selfie|user)\b/.test(label);
  };

  const isVirtualMulti = (d) => {
    const label = (d.label || "").toLowerCase();
    return /\b(dual|triple|virtual|desk view|continuity)\b/.test(label);
  };

  const frontCandidates = videoDevices.filter(isFront);
  const front =
    frontCandidates.find((d) => !/desk view/i.test(d.label || "")) ||
    frontCandidates[0] ||
    null;

  let rearPool = videoDevices.filter((d) => !isFront(d) && !isVirtualMulti(d));
  if (rearPool.length === 0) {
    rearPool = videoDevices.filter((d) => !isFront(d));
  }

  const ultraWide =
    rearPool.find((d) =>
      /ultra[\s-]?wide|0\.5x|13\s?mm/i.test(d.label || ""),
    ) || null;

  const telephoto =
    rearPool.find((d) =>
      /telephoto|\btele\b|tetraprism|periscope|\b([3458])x\b|(77|100|120|200)\s?mm/i.test(
        d.label || "",
      ),
    ) || null;

  const wide =
    rearPool.find(
      (d) =>
        d !== ultraWide &&
        d !== telephoto &&
        /^(back camera|back wide camera|back fusion camera|rear camera)$/i.test(
          (d.label || "").trim(),
        ),
    ) ||
    rearPool.find(
      (d) =>
        d !== ultraWide &&
        d !== telephoto &&
        /\b(back|rear|wide|main|fusion|environment)\b/i.test(d.label || ""),
    ) ||
    rearPool.find((d) => d !== ultraWide && d !== telephoto) ||
    videoDevices.find((d) => !isFront(d)) ||
    null;

  return { ultraWide, wide, telephoto, front };
}

function detectPhoneProfile(cams) {
  const params = new URLSearchParams(window.location.search);
  const override = (params.get("model") || "").toLowerCase();

  const sw = Math.round(Math.min(window.screen.width, window.screen.height));
  const sh = Math.round(Math.max(window.screen.width, window.screen.height));
  const ua = navigator.userAgent || "";
  const isIPhone =
    /iPhone/i.test(ua) ||
    (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1 && sw <= 460);

  const { ultraWide, wide, telephoto } = cams;

  if (override.includes("18pro") || override.includes("17pro")) {
    const fallbackCam = wide || ultraWide || telephoto;
    return {
      model: "iPhone 18 Pro",
      lenses: [
        { id: "0.5", label: "0.5", camera: ultraWide || fallbackCam, zoom: 1.0 },
        { id: "1", label: "1", camera: wide || fallbackCam, zoom: 1.0 },
        { id: "2", label: "2", camera: wide || fallbackCam, zoom: 2.0 },
        { id: "4", label: "4", camera: telephoto || fallbackCam, zoom: 1.0 },
        { id: "8", label: "8", camera: telephoto || fallbackCam, zoom: 2.0 },
      ],
    };
  }
  if (override.includes("16pro") || override.includes("15promax")) {
    const fallbackCam = wide || ultraWide || telephoto;
    return {
      model: "iPhone 16 Pro",
      lenses: [
        { id: "0.5", label: "0.5", camera: ultraWide || fallbackCam, zoom: 1.0 },
        { id: "1", label: "1", camera: wide || fallbackCam, zoom: 1.0 },
        { id: "2", label: "2", camera: wide || fallbackCam, zoom: 2.0 },
        { id: "5", label: "5", camera: telephoto || fallbackCam, zoom: 1.0 },
      ],
    };
  }
  if (override.includes("15pro") || override.includes("14pro")) {
    const fallbackCam = wide || ultraWide || telephoto;
    return {
      model: "iPhone 15 Pro",
      lenses: [
        { id: "0.5", label: "0.5", camera: ultraWide || fallbackCam, zoom: 1.0 },
        { id: "1", label: "1", camera: wide || fallbackCam, zoom: 1.0 },
        { id: "2", label: "2", camera: wide || fallbackCam, zoom: 2.0 },
        { id: "3", label: "3", camera: telephoto || fallbackCam, zoom: 1.0 },
      ],
    };
  }

  if (telephoto) {
    const teleLabel = (telephoto.label || "").toLowerCase();

    if (/\b5x\b|120\s?mm/.test(teleLabel)) {
      return {
        model: "iPhone 16 Pro / 15 Pro Max",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "2", label: "2", camera: wide, zoom: 2.0 },
          { id: "5", label: "5", camera: telephoto, zoom: 1.0 },
        ],
      };
    }

    if (/\b3x\b|77\s?mm/.test(teleLabel)) {
      return {
        model: "iPhone 15 Pro / 14 Pro",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "2", label: "2", camera: wide, zoom: 2.0 },
          { id: "3", label: "3", camera: telephoto, zoom: 1.0 },
        ],
      };
    }

    if (
      (sw === 402 && sh === 874) ||
      (sw === 440 && sh === 956) ||
      /\b4x\b|100\s?mm/.test(teleLabel)
    ) {
      const isMax = sw === 440 && sh === 956;
      return {
        model: isMax ? "iPhone 18 Pro Max" : "iPhone 18 Pro",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "2", label: "2", camera: wide, zoom: 2.0 },
          { id: "4", label: "4", camera: telephoto, zoom: 1.0 },
          { id: "8", label: "8", camera: telephoto, zoom: 2.0 },
        ],
      };
    }

    if (sw === 430 && sh === 932) {
      return {
        model: "iPhone 15 Pro Max",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "2", label: "2", camera: wide, zoom: 2.0 },
          { id: "5", label: "5", camera: telephoto, zoom: 1.0 },
        ],
      };
    }

    if (sw === 393 && sh === 852) {
      return {
        model: "iPhone 15 Pro",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "2", label: "2", camera: wide, zoom: 2.0 },
          { id: "3", label: "3", camera: telephoto, zoom: 1.0 },
        ],
      };
    }

    if ((sw === 390 && sh === 844) || (sw === 428 && sh === 926)) {
      return {
        model: "iPhone 13 Pro",
        lenses: [
          { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
          { id: "1", label: "1", camera: wide, zoom: 1.0 },
          { id: "3", label: "3", camera: telephoto, zoom: 1.0 },
        ],
      };
    }

    return {
      model: isIPhone ? "iPhone 18 Pro" : "Pro Multi-Camera",
      lenses: isIPhone
        ? [
            { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
            { id: "1", label: "1", camera: wide, zoom: 1.0 },
            { id: "2", label: "2", camera: wide, zoom: 2.0 },
            { id: "4", label: "4", camera: telephoto, zoom: 1.0 },
            { id: "8", label: "8", camera: telephoto, zoom: 2.0 },
          ]
        : [
            { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
            { id: "1", label: "1", camera: wide, zoom: 1.0 },
            { id: "2", label: "2", camera: wide, zoom: 2.0 },
            { id: "4", label: "4", camera: telephoto, zoom: 1.0 },
          ],
    };
  }

  if (ultraWide && wide) {
    return {
      model: isIPhone ? "iPhone (Dual Fusion)" : "Dual Camera",
      lenses: [
        { id: "0.5", label: "0.5", camera: ultraWide, zoom: 1.0 },
        { id: "1", label: "1", camera: wide, zoom: 1.0 },
        { id: "2", label: "2", camera: wide, zoom: 2.0 },
      ],
    };
  }

  if (wide) {
    return {
      model: "Single Camera",
      lenses: [
        { id: "1", label: "1", camera: wide, zoom: 1.0 },
        { id: "2", label: "2", camera: wide, zoom: 2.0 },
      ],
    };
  }

  return { model: "Generic", lenses: [] };
}

async function initializeCamerasWithEnumeration() {
  try {
    const probeStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "environment" },
    });
    probeStream.getTracks().forEach((track) => track.stop());

    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter((d) => d.kind === "videoinput");

    physicalCameras = classifyCameras(videoDevices);
    const profile = detectPhoneProfile(physicalCameras);
    detectedModel = profile.model;
    lensOptions = profile.lenses;

    console.log(`[Newspaper Cam] Detected ${detectedModel}`, {
      lenses: lensOptions.map((l) => l.label),
      cameras: videoDevices.map((d) => d.label),
    });

    buildLensSelector();

    const defaultLens =
      lensOptions.find((l) => l.id === "1" && l.camera) ||
      lensOptions.find((l) => l.camera);

    if (defaultLens) {
      await selectLens(defaultLens.id);
    } else {
      await openCameraStream(null, cameraFacingMode);
    }
  } catch (err) {
    console.error("Error enumerating cameras:", err);
    await openCameraStream(null, cameraFacingMode);
  }
}

async function applyTrackOrShaderZoom(desiredZoom) {
  if (video && video.elt && video.elt.srcObject) {
    const track = video.elt.srcObject.getVideoTracks()[0];
    if (track && typeof track.getCapabilities === "function") {
      try {
        const caps = track.getCapabilities();
        if (
          caps &&
          caps.zoom &&
          typeof caps.zoom.max === "number" &&
          caps.zoom.max >= desiredZoom
        ) {
          const clampedZoom = Math.max(
            caps.zoom.min || 1,
            Math.min(desiredZoom, caps.zoom.max),
          );
          await track.applyConstraints({ advanced: [{ zoom: clampedZoom }] });
          targetShaderZoom = 1.0;
          displayShaderZoom = 1.0;
          return;
        }
      } catch (e) {
        // Fallback to shader sensor crop on iOS WebKit
      }
    }
  }
  targetShaderZoom = desiredZoom;
}

async function openCameraStream(deviceId, fallbackFacing) {
  const token = ++cameraSwitchToken;
  stopCurrentVideo();

  const baseRes = {
    width: { ideal: 2560 },
    height: { ideal: 1920 },
  };

  let stream = null;
  if (deviceId) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          deviceId: { exact: deviceId },
          ...baseRes,
        },
      });
    } catch (err) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { deviceId: { exact: deviceId } },
        });
      } catch (err2) {
        console.warn("Exact deviceId failed, falling back to facingMode:", err2);
      }
    }
  }

  if (!stream) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: fallbackFacing || "environment",
          ...baseRes,
        },
      });
    } catch (err) {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: true,
      });
    }
  }

  if (token !== cameraSwitchToken) {
    stream.getTracks().forEach((t) => t.stop());
    return;
  }

  currentDeviceId = deviceId;

  const domVid = document.createElement("video");
  domVid.setAttribute("playsinline", "");
  domVid.setAttribute("webkit-playsinline", "");
  domVid.muted = true;
  domVid.autoplay = true;
  domVid.style.display = "none";
  document.body.appendChild(domVid);

  const vid = new p5.MediaElement(domVid, window);
  vid.loadedmetadata = false;

  domVid.addEventListener("loadedmetadata", () => {
    vid.width = domVid.width = domVid.videoWidth;
    vid.height = domVid.height = domVid.videoHeight;
    vid.loadedmetadata = true;
    domVid.play().catch(() => {});
  });

  domVid.srcObject = stream;
  domVid.play().catch(() => {});
  video = vid;
}

async function selectLens(lensId) {
  const lens = lensOptions.find((l) => l.id === lensId);
  if (!lens || !lens.camera) return;

  if (photoMode) {
    photoMode = false;
    photoSource = null;
  }

  activeLensId = lens.id;
  buildLensSelector();

  const samePhysicalSensor =
    video &&
    video.elt &&
    video.elt.srcObject &&
    currentDeviceId === lens.camera.deviceId;

  if (samePhysicalSensor) {
    await applyTrackOrShaderZoom(lens.zoom);
  } else {
    targetShaderZoom = lens.zoom;
    displayShaderZoom = lens.zoom;
    await openCameraStream(lens.camera.deviceId, "environment");
    if (lens.zoom > 1.0) {
      await applyTrackOrShaderZoom(lens.zoom);
    }
  }
}

function buildLensSelector() {
  const container = document.getElementById("lens-selector");
  if (!container) return;
  container.innerHTML = "";

  if (cameraFacingMode !== "environment") {
    container.style.display = "none";
    return;
  }

  const availableLenses = lensOptions.filter((l) => l.camera);
  if (availableLenses.length <= 1) {
    container.style.display = "none";
    return;
  }

  container.style.display = "flex";

  lensOptions.forEach((lens) => {
    const btn = document.createElement("button");
    btn.className = "lens-btn";

    if (lens.id === activeLensId && lens.camera) {
      btn.classList.add("active");
    }

    if (!lens.camera) {
      btn.classList.add("disabled");
    }

    btn.textContent =
      lens.id === activeLensId && lens.camera ? `${lens.label}×` : lens.label;

    if (lens.camera) {
      btn.addEventListener("click", () => {
        selectLens(lens.id);
      });
    }

    container.appendChild(btn);
  });
}

async function flipCamera() {
  if (photoMode) {
    photoMode = false;
    photoSource = null;
  }

  if (cameraFacingMode === "user") {
    cameraFacingMode = "environment";
    buildLensSelector();

    const restoreLens =
      lensOptions.find((l) => l.id === activeLensId && l.camera) ||
      lensOptions.find((l) => l.id === "1" && l.camera) ||
      lensOptions.find((l) => l.camera);

    if (restoreLens) {
      currentDeviceId = null;
      await selectLens(restoreLens.id);
    } else {
      targetShaderZoom = 1.0;
      displayShaderZoom = 1.0;
      await openCameraStream(null, "environment");
    }
  } else {
    cameraFacingMode = "user";
    currentDeviceId = null;
    targetShaderZoom = 1.0;
    displayShaderZoom = 1.0;
    buildLensSelector();

    const frontId = physicalCameras.front
      ? physicalCameras.front.deviceId
      : null;
    await openCameraStream(frontId, "user");
  }
}

function renderFrame(currentFlashAlpha) {
  background(PAPER[0], PAPER[1], PAPER[2]);

  displayShaderZoom += (targetShaderZoom - displayShaderZoom) * 0.38;
  if (Math.abs(targetShaderZoom - displayShaderZoom) < 0.004) {
    displayShaderZoom = targetShaderZoom;
  }

  if (photoMode && photoSource) {
    image(
      renderGPUHalftone(
        photoSource,
        photoSource.width,
        photoSource.height,
        false,
        1.0,
      ),
      0,
      0,
      width,
      height,
    );
    if (currentFlashAlpha > 0) {
      noStroke();
      fill(PAPER[0], PAPER[1], PAPER[2], currentFlashAlpha);
      rect(0, 0, width, height);
    }
    return;
  }

  if (!sourceReady()) return;

  const vw = video.elt.videoWidth || video.elt.width;
  const vh = video.elt.videoHeight || video.elt.height;
  const activeZoom = Math.max(displayShaderZoom, 1.0);

  if (showDithered) {
    image(
      renderGPUHalftone(
        video,
        vw,
        vh,
        cameraFacingMode === "user",
        activeZoom,
      ),
      0,
      0,
      width,
      height,
    );
  } else {
    const ca = width / height;
    const va = vw / vh;
    let dW = width,
      dH = height;
    if (va > ca) {
      dW = height * va;
    } else {
      dH = width / va;
    }
    dW *= activeZoom;
    dH *= activeZoom;
    const dX = -(dW - width) / 2;
    const dY = -(dH - height) / 2;

    if (cameraFacingMode === "user") {
      push();
      translate(width, 0);
      scale(-1, 1);
      image(video, dX, dY, dW, dH);
      pop();
    } else {
      image(video, dX, dY, dW, dH);
    }
  }

  if (currentFlashAlpha > 0) {
    noStroke();
    fill(PAPER[0], PAPER[1], PAPER[2], currentFlashAlpha);
    rect(0, 0, width, height);
  }
}

function draw() {
  renderFrame(flashAlpha);
  if (flashAlpha > 0.5) {
    flashAlpha *= 0.5;
  } else {
    flashAlpha = 0;
  }
}

function initHalftoneShader() {
  htGraphics = createGraphics(width * GPU_SCALE, height * GPU_SCALE, WEBGL);
  htGraphics.pixelDensity(1);
  htGraphics.elt.style.display = "none";
  htShader = htGraphics.createShader(VERT_SRC, FRAG_SRC);
}

function renderGPUHalftone(source, srcW, srcH, flipX, zoom) {
  const g = htGraphics;
  const sc = GPU_SCALE / FINENESS;
  g.shader(htShader);
  htShader.setUniform("uSource", source);
  htShader.setUniform("uResolution", [g.width, g.height]);
  htShader.setUniform("uSourceSize", [srcW, srcH]);
  htShader.setUniform("uFlipX", flipX ? 1.0 : 0.0);
  htShader.setUniform("uZoom", zoom || 1.0);
  htShader.setUniform("uSpacing", HALFTONE.spacing * sc);
  htShader.setUniform("uKSpacing", HALFTONE.kSpacing * sc);
  htShader.setUniform("uDotScale", HALFTONE.dotScale);
  htShader.setUniform("uSoftness", HALFTONE.softness * sc);
  htShader.setUniform("uAngleC", (HALFTONE.angles.c * Math.PI) / 180);
  htShader.setUniform("uAngleM", (HALFTONE.angles.m * Math.PI) / 180);
  htShader.setUniform("uAngleY", (HALFTONE.angles.y * Math.PI) / 180);
  htShader.setUniform("uAngleK", (HALFTONE.angles.k * Math.PI) / 180);
  htShader.setUniform(
    "uInkC",
    INK.c.map((v) => v / 255),
  );
  htShader.setUniform(
    "uInkM",
    INK.m.map((v) => v / 255),
  );
  htShader.setUniform(
    "uInkY",
    INK.y.map((v) => v / 255),
  );
  htShader.setUniform(
    "uInkK",
    INK.k.map((v) => v / 255),
  );
  htShader.setUniform(
    "uPaper",
    PAPER.map((v) => v / 255),
  );
  htShader.setUniform("uDesaturate", HALFTONE.desaturate);
  htShader.setUniform("uFade", HALFTONE.fade);
  g.noStroke();
  g.rect(-g.width / 2, -g.height / 2, g.width, g.height);
  return g;
}

function processPhotoFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  loadImage(url, (img) => {
    photoSource = img;
    photoMode = true;
    if (video && video.elt) video.elt.pause();
    URL.revokeObjectURL(url);
  });
}

function backToLive() {
  if (!photoMode) return;
  photoMode = false;
  photoSource = null;
  if (video && video.elt) video.elt.play();
}

function keyPressed() {
  if (key.toLowerCase() === "s") {
    captureImage();
  } else if (keyCode === ESCAPE) {
    backToLive();
  }
}
