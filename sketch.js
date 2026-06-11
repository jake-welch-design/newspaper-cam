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
    // Cover-crop: source wider than output -> sample center slice of WIDTH;
    // source taller -> sample center slice of HEIGHT. The scale is <1 (crop in).
    if (srcAsp > outAsp) {
      uv.x = (uv.x - 0.5) * (outAsp / srcAsp) + 0.5;
    } else {
      uv.y = (uv.y - 0.5) * (srcAsp / outAsp) + 0.5;
    }
    return clamp(uv, vec2(0.0), vec2(1.0));
  }

  vec3 sampleAt(vec2 outPx) {
    return texture2D(uSource, coverUV(clamp(outPx, vec2(0.0), uResolution))).rgb;
  }

  // Anti-aliased halftone coverage for one CMYK channel. chMask is (1,0,0,0)
  // for C, (0,1,0,0) for M, etc. — used to select the channel via dot product.
  // Coverage is the MAX (union) over the 3×3 neighbourhood of dot centres so
  // that overlapping dots in shadows merge/bleed without darkening midtones.
  float halftone(vec2 px, float angle, float spacing, vec4 chMask) {
    float co = cos(angle), si = sin(angle);
    // Rotate pixel into screen-angle grid space.
    vec2 gp = vec2(px.x*co + px.y*si, -px.x*si + px.y*co);
    vec2 cell = floor(gp / spacing + 0.5);
    float maxCov = 0.0;
    for (int dj = -1; dj <= 1; dj++) {
      for (int di = -1; di <= 1; di++) {
        // Neighbour cell centre in grid space, unrotated back to output space.
        vec2 gc   = (cell + vec2(float(di), float(dj))) * spacing;
        vec2 imgP = vec2(gc.x*co - gc.y*si, gc.x*si + gc.y*co);
        // Sample the source at this dot's grid centre, convert to CMYK.
        vec3 src = sampleAt(imgP);
        float k  = 1.0 - max(max(src.r, src.g), src.b);
        float ik = max(1.0 - k, 0.001);
        vec4 cmyk = clamp(vec4(
          (1.0 - src.r - k) / ik,
          (1.0 - src.g - k) / ik,
          (1.0 - src.b - k) / ik,
          k
        ), 0.0, 1.0);
        // Dot radius: area ∝ ink so tone is preserved (radius ∝ sqrt(ink)).
        float inkVal = dot(cmyk, chMask);
        float R = sqrt(inkVal) * spacing * uDotScale;
        float d = length(gp - gc);
        float e = uSoftness;
        if (d < R + e) {
          float u = clamp((R + e - d) / (2.0 * e + 0.001), 0.0, 1.0);
          maxCov = max(maxCov, u * u * (3.0 - 2.0 * u)); // smoothstep
        }
      }
    }
    return maxCov;
  }

  void main() {
    // Flip Y so px.y=0 is at the TOP, matching the texture's y=0=top convention
    // (p5.js uploads video/images with UNPACK_FLIP_Y_WEBGL, so uv.y=0 = top).
    vec2 px = vec2(gl_FragCoord.x, uResolution.y - gl_FragCoord.y);

    float cC = halftone(px, uAngleC, uSpacing,  vec4(1,0,0,0));
    float cM = halftone(px, uAngleM, uSpacing,  vec4(0,1,0,0));
    float cY = halftone(px, uAngleY, uSpacing,  vec4(0,0,1,0));
    float cK = halftone(px, uAngleK, uKSpacing, vec4(0,0,0,1));

    // Subtractive ink-on-paper compositing: each ink absorbs its complement.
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

let video;
let showDithered = true;
let flashAlpha = 0;
let htGraphics = null;
let htShader = null;
let photoSource = null;
let cameraFacingMode = "environment";
let availableCameras = [];
let currentCameraIndex = 0;
let isMobile = false;
let photoMode = false;

function setup() {
  isMobile = window.innerWidth <= 600;
  if (isMobile) {
    const canvasWidth = window.innerWidth;
    const canvasHeight = (canvasWidth / 600) * 800;
    createCanvas(canvasWidth, canvasHeight);
  } else {
    createCanvas(600, 800);
  }

  noSmooth();

  const container = document.querySelector("body");
  const canvas = document.querySelector("canvas");

  if (isMobile) {
    canvas.style.margin = "auto";
    canvas.style.display = "block";
    container.style.display = "flex";
    container.style.flexDirection = "column";
    container.style.justifyContent = "center";
    container.style.alignItems = "center";
    container.style.height = "100vh";
  } else {
    canvas.style.margin = "auto";
    canvas.style.display = "block";
    container.style.display = "flex";
    container.style.justifyContent = "center";
    container.style.alignItems = "center";
    container.style.height = "100vh";
    container.style.paddingTop = "100px";
    container.style.paddingBottom = "100px";
    container.style.boxSizing = "border-box";
  }

  if (isMobile) {
    initializeCamerasWithEnumeration();
  } else {
    video = createCapture(VIDEO);
    video.hide();
  }

  const shutterButton = document.getElementById("shutter-button");
  shutterButton.addEventListener("click", captureImage);

  const flipButton = document.getElementById("flip-button");
  flipButton.addEventListener("click", flipCamera);

  if (!isMobile) {
    document.getElementById("upload-trigger").addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById("photo-upload").click();
    });
    document.getElementById("photo-upload").addEventListener("change", (e) => {
      processPhotoFile(e.target.files[0]);
      e.target.value = "";
    });
  }

  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    processPhotoFile(e.dataTransfer.files[0]);
  });

  initHalftoneShader();
}

async function captureImage() {
  flashAlpha = 255;

  if (video && video.elt) {
    video.elt.pause();
  }

  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  const hours = String(now.getHours()).padStart(2, "0");
  const minutes = String(now.getMinutes()).padStart(2, "0");
  const seconds = String(now.getSeconds()).padStart(2, "0");
  const filename = `${year}-${month}-${day}_img${hours}${minutes}${seconds}.png`;

  if (isMobile && navigator.canShare) {
    try {
      const canvas = document.querySelector("canvas");
      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/png"),
      );
      const file = new File([blob], filename, { type: "image/png" });

      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          files: [file],
          title: "Newspaper Cam Photo",
        });
        if (video && video.elt) video.elt.play();
        return;
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        console.log("Share failed, falling back to download:", err);
      }
    }
    if (video && video.elt) video.elt.play();
  }

  saveCanvas(filename.replace(".png", ""), "png");
  if (video && video.elt) video.elt.play();
}

async function initializeCamerasWithEnumeration() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    stream.getTracks().forEach((track) => track.stop());

    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter(
      (device) => device.kind === "videoinput",
    );

    const findCamera = (keywords) => {
      return videoDevices.find((d) => {
        const label = d.label.toLowerCase();
        return keywords.some((k) => label.includes(k));
      });
    };

    const ultraWideCamera = findCamera(["ultra wide", "ultra-wide", "0.5x"]);
    const wideCamera =
      findCamera(["back camera"]) ||
      videoDevices.find((d) => {
        const label = d.label.toLowerCase();
        return (
          label.includes("wide") &&
          !label.includes("ultra") &&
          label.includes("back")
        );
      });
    const telephotoCamera = findCamera(["telephoto", "3x"]);
    const frontCamera = findCamera(["front", "facetime", "user"]);

    window.ultraWideCamera = ultraWideCamera;
    window.wideCamera = wideCamera;
    window.telephotoCamera = telephotoCamera;
    window.frontCamera = frontCamera;

    if (cameraFacingMode === "user") {
      availableCameras = frontCamera ? [frontCamera] : [];
    } else {
      availableCameras = [ultraWideCamera, wideCamera, telephotoCamera].filter(
        Boolean,
      );
    }

    if (availableCameras.length === 0) {
      availableCameras = videoDevices;
    }

    buildLensSelector();

    if (availableCameras.length > 0) {
      const wideIndex = availableCameras.findIndex(
        (c) => c.deviceId === window.wideCamera?.deviceId,
      );
      switchToCamera(wideIndex !== -1 ? wideIndex : 0);
    } else {
      video = createCapture({
        audio: false,
        video: { facingMode: cameraFacingMode },
      });
      video.hide();
    }
  } catch (err) {
    console.error("Error enumerating cameras:", err);
    video = createCapture({
      audio: false,
      video: { facingMode: cameraFacingMode },
    });
    video.hide();
  }
}

function buildLensSelector() {
  const container = document.getElementById("lens-selector");
  container.innerHTML = "";

  if (cameraFacingMode !== "environment") {
    container.style.display = "none";
    return;
  }

  const lensOptions = [
    { label: "0.5", camera: window.ultraWideCamera },
    { label: "1", camera: window.wideCamera },
    { label: "3", camera: window.telephotoCamera },
  ];

  const availableLenses = lensOptions.filter((l) => l.camera);
  if (availableLenses.length <= 1) {
    container.style.display = "none";
    return;
  }

  container.style.display = "flex";

  lensOptions.forEach((lens) => {
    const btn = document.createElement("button");
    btn.className = "lens-btn";

    if (
      lens.camera &&
      availableCameras[currentCameraIndex] &&
      lens.camera.deviceId === availableCameras[currentCameraIndex].deviceId
    ) {
      btn.classList.add("active");
    }

    if (!lens.camera) {
      btn.classList.add("disabled");
    }

    btn.textContent = lens.label;

    if (lens.camera) {
      btn.addEventListener("click", () =>
        switchToCameraByDeviceId(lens.camera.deviceId),
      );
    }

    container.appendChild(btn);
  });
}

function switchToCameraByDeviceId(deviceId) {
  const index = availableCameras.findIndex((c) => c.deviceId === deviceId);
  if (index !== -1) switchToCamera(index);
}

function switchToCamera(index) {
  if (index < 0 || index >= availableCameras.length) return;

  currentCameraIndex = index;
  const camera = availableCameras[index];

  if (video && video.elt && video.elt.srcObject) {
    video.elt.srcObject.getTracks().forEach((track) => track.stop());
    video.remove();
  }

  video = createCapture({
    audio: false,
    video: { deviceId: { exact: camera.deviceId } },
  });
  video.hide();

  buildLensSelector();
}

function flipCamera() {
  if (cameraFacingMode === "user") {
    cameraFacingMode = "environment";
    availableCameras = [
      window.ultraWideCamera,
      window.wideCamera,
      window.telephotoCamera,
    ].filter(Boolean);
  } else {
    cameraFacingMode = "user";
    availableCameras = window.frontCamera ? [window.frontCamera] : [];
  }

  if (video && video.elt && video.elt.srcObject) {
    video.elt.srcObject.getTracks().forEach((track) => track.stop());
  }
  video.remove();

  buildLensSelector();

  if (availableCameras.length > 0) {
    if (cameraFacingMode === "environment") {
      const wideIndex = availableCameras.findIndex(
        (c) => c.deviceId === window.wideCamera?.deviceId,
      );
      currentCameraIndex = wideIndex !== -1 ? wideIndex : 0;
    } else {
      currentCameraIndex = 0;
    }
    switchToCamera(currentCameraIndex);
  } else {
    video = createCapture({
      audio: false,
      video: { facingMode: { exact: cameraFacingMode } },
    });
    video.hide();
  }
}

function draw() {
  background(PAPER[0], PAPER[1], PAPER[2]);

  if (photoMode && photoSource) {
    image(
      renderGPUHalftone(
        photoSource,
        photoSource.width,
        photoSource.height,
        false,
      ),
      0,
      0,
      width,
      height,
    );
    if (flashAlpha > 0) {
      noStroke();
      fill(PAPER[0], PAPER[1], PAPER[2], flashAlpha);
      rect(0, 0, width, height);
      flashAlpha *= 0.5;
    }
    return;
  }

  if (!video || !video.elt || video.elt.readyState !== 4) return;

  const vw = video.elt.videoWidth || video.elt.width;
  const vh = video.elt.videoHeight || video.elt.height;

  if (showDithered) {
    image(
      renderGPUHalftone(video, vw, vh, cameraFacingMode === "user"),
      0,
      0,
      width,
      height,
    );
  } else {
    const ca = width / height;
    const va = vw / vh;
    let dW = width,
      dH = height,
      dX = 0,
      dY = 0;
    if (va > ca) {
      dW = height * va;
      dX = -(dW - width) / 2;
    } else {
      dH = width / va;
      dY = -(dH - height) / 2;
    }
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

  if (flashAlpha > 0) {
    noStroke();
    fill(PAPER[0], PAPER[1], PAPER[2], flashAlpha);
    rect(0, 0, width, height);
    flashAlpha *= 0.5;
  }
}

function initHalftoneShader() {
  htGraphics = createGraphics(width * GPU_SCALE, height * GPU_SCALE, WEBGL);
  htGraphics.pixelDensity(1);
  htGraphics.elt.style.display = "none";
  htShader = htGraphics.createShader(VERT_SRC, FRAG_SRC);
}

function renderGPUHalftone(source, srcW, srcH, flipX) {
  const g = htGraphics;
  const sc = GPU_SCALE / FINENESS;
  g.shader(htShader);
  htShader.setUniform("uSource", source);
  htShader.setUniform("uResolution", [g.width, g.height]);
  htShader.setUniform("uSourceSize", [srcW, srcH]);
  htShader.setUniform("uFlipX", flipX ? 1.0 : 0.0);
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

function keyPressed() {
  if (key.toLowerCase() === "s") captureImage();
}
