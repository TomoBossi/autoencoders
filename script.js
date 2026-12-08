p5.disableFriendlyErrors = true;

const CONSTANTS = {
  DARK_BG_COLOR: 0,
  DARK_BASE_COLOR: 125,
  DARK_HIGHLIGHT_COLOR: 190,
  DARK_FOCUS_COLOR: 240,
  LIGHT_BG_COLOR: 255,
  LIGHT_BASE_COLOR: 150,
  LIGHT_HIGHLIGHT_COLOR: 90,
  LIGHT_FOCUS_COLOR: 20,
  PALETTE: {
    0: [76, 114, 176],
    1: [221, 132, 82],
    2: [85, 168, 104],
    3: [196, 78, 82],
    4: [129, 114, 179],
    5: [147, 120, 96],
    6: [218, 139, 195],
    7: [140, 140, 140],
    8: [204, 185, 116],
    9: [100, 181, 205],
  },
};

let state = {
  architecture: "ae",
  prevArchitecture: "ae",
  shownArchitecture: "ae",
  epoch: 0,
  prevEpoch: 0,
  shownEpoch: 0,
  epochs: 0,
  layerSizes: [],
  testSetSize: 0,
  showTestSet: true,
  mode: "dark",
  bgColor: CONSTANTS.DARK_BG_COLOR,
  baseColor: CONSTANTS.DARK_BASE_COLOR,
  highlightColor: CONSTANTS.DARK_HIGHLIGHT_COLOR,
  focusColor: CONSTANTS.DARK_FOCUS_COLOR,
  hover: false,
  scale: 1,
  code: null,
  keyboardHeldFrame: null,
  closest: null,
  closestLabel: null,
  decoded: null,
  encoded: Array(28*28).fill(0),
  erasing: false,
};

let info = {};
let grid = {ae: {}, vae: {}};
let embeddings = {ae: {}, vae: {}};
let models = {ae: {}, vae: {}};
let images = null
let labels = null
let testSetEmbeddingsGraphics = {ae: {}, vae: {}};
let trainLoss = {ae: [], vae: []};
let testLoss = {ae: [], vae: []};
let acc = {ae: [], vae: []};

let modeToggleSwitch = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let architectureToggleButton = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let testSetToggleButton = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let embeddingContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let lossPlotContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let accPlotContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let epochSliderContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let epochSliderStepSize = 0;

let fontSize = 0;
let strokeSize = 0;

async function preload_export() {
  await preload_info();
  await Promise.all([
    preload_embeddings(state.architecture, state.epoch),
    preload_grid(state.architecture, state.epoch),
    preload_model(state.architecture, state.epoch),
    preload_images(),
    preload_labels(),
  ]);
}

async function preload_binary(path, arrayType) {
  const response = await fetch(path);
  const buffer = await response.arrayBuffer();
  return new arrayType(buffer);
}

async function preload_model(architecture, epoch) {
  if (!(epoch in models[architecture])) {
    models[architecture][epoch] = {
      encoder: {
        weight: [],
        bias: [],
      },
      decoder: {
        weight: [],
        bias: [],
      },
      ready: false,
    }
    for (let half of ["encoder", "decoder"]) {
      for (let i = 0; i < 2*state.layerSizes.length; i += 2) {
        for (let parameterType of ["weight", "bias"]) {
          models[architecture][epoch][half][parameterType].push(preload_binary(`./export/data/${architecture}/${epoch}/model/${half}.${i}.${parameterType}.bin`, Float16Array));
        }
      }
    }
    for (let half of ["encoder", "decoder"]) {
      for (let parameterType of ["weight", "bias"]) {
        models[architecture][epoch][half][parameterType] = await Promise.all(models[architecture][epoch][half][parameterType]);
      }
    }
    models[architecture][epoch].ready = true;
  }
}

async function preload_info() {
  info = await loadJSON('./export/data/info.json');
  state.epochs = info.epochs;
  state.epoch = state.epochs;
  state.prevEpoch = state.epochs;
  state.shownEpoch = state.epochs;
  state.layerSizes = info.layer_sizes;
  state.testSetSize = info.test_set_size;
  trainLoss = {ae: info.ae.train_loss_history, vae: info.vae.train_loss_history};
  testLoss = {ae: info.ae.test_loss_history, vae: info.vae.test_loss_history};
  acc = {ae: info.ae.knn_accuracy_history, vae: info.vae.knn_accuracy_history};
}

async function preload_embeddings(architecture, epoch) {
  if (!(epoch in embeddings[architecture])) {
    embeddings[architecture][epoch] = []
    embeddings[architecture][epoch] = await preload_binary(`./export/data/${architecture}/${epoch}/embeddings.bin`, Float32Array);
  }
}

async function preload_grid(architecture, epoch) {
  if (!(epoch in grid[architecture])) {
    grid[architecture][epoch] = {}
    const [gridInfo, img] = await Promise.all([
      loadJSON(`./export/data/${architecture}/${epoch}/grid.json`),
      loadImage(`./export/data/${architecture}/${epoch}/grid.png`),
    ]);
    grid[architecture][epoch] = {info: gridInfo, img: img};
  }
}

async function preload_images() {
  images = await preload_binary(`./export/data/test_set_images.bin`, Uint8Array);

}

async function preload_labels() {
  labels = await preload_binary(`./export/data/test_set_labels.bin`, Uint8Array);
}

async function setup() {
  loadingAnimation();
  state.scale = windowWidth/80;
  createCanvas(0.985*windowWidth, 37.5*state.scale);
  textFont("IBM Plex Mono");
  smooth();
  frameRate(60);
  updateColors();

  await preload_export();

  modeToggleSwitch = {pos: {x: width - state.scale, y: 2*state.scale}, size: {w: 2*state.scale, h: 2*state.scale}};
  architectureToggleButton = {pos: {x: 1.5*state.scale, y: 1.25*state.scale}, size: {w: 0, h: 1.5*state.scale}};
  testSetToggleButton = {pos: {x: 24*state.scale, y: 1.25*state.scale}, size: {w: 8.5*state.scale, h: 1.5*state.scale}};
  embeddingContainer = {pos: {x: 1.5*state.scale, y: 4*state.scale}, size: {w: 31*state.scale, h: 31*state.scale}};
  lossPlotContainer = {pos: {x: 57*state.scale, y: 4*state.scale}, size: {w: 21*state.scale, h: 17*state.scale}};
  accPlotContainer = {pos: {x: 57*state.scale, y: 22*state.scale}, size: {w: 21*state.scale, h: 13*state.scale}};
  decodedContainer = {pos: {x: 35.25*state.scale, y: 16*state.scale}, size: {w: 19*state.scale, h: 19*state.scale}};
  encodedContainer = {pos: {x: 45.25*state.scale, y: 4*state.scale}, size: {w: 9*state.scale, h: 9*state.scale}};
  closestContainer = {pos: {x: 35.25*state.scale, y: 4*state.scale}, size: {w: 9*state.scale, h: 9*state.scale}};
  epochSliderContainer = {pos: {x: width - 16.2*state.scale, y: 1.5*state.scale}, size: {w: 13*state.scale, h: state.scale}};
  epochSliderStepSize = epochSliderContainer.size.w/state.epochs;

  fontSize = state.scale;
  strokeSize = 0.2*state.scale;
}

function draw() {
  checkKeyboard();
  if (state.architecture != state.prevArchitecture || state.epoch != state.prevEpoch) {
    preload_embeddings(state.architecture, state.epoch);
    preload_grid(state.architecture, state.epoch);
    state.shownArchitecture = state.architecture;
    state.shownEpoch = state.epoch;
    state.prevArchitecture = state.architecture;
    state.prevEpoch = state.epoch;
    // TODO flag pending update and update these on following frames as embeddings, grids, and models finish loading
    state.code = null;
    state.closest = null;
    state.closestLabel = null;
    state.decoded = null;
    state.encoded = Array(28*28).fill(0);
  }
  cursor("");
  state.hover = false;
  background(state.bgColor);
  drawModeToggleSwitch();
  drawArchitectureToggleButton();
  drawButton(testSetToggleButton, state.showTestSet ? "HIDE TEST SET" : "SHOW TEST SET");
  drawEpochSlider();
  drawEmbeddingSpace();
  drawEncoded();
  drawDecoded();
  drawClosest();
  drawLossPlot();
  drawAccPlot();
  checkMouse();
}

function mouseHover(element) {
  let hover = mouseX > element.pos.x && mouseX < element.pos.x + element.size.w && mouseY > element.pos.y && mouseY < element.pos.y + element.size.h;
  if (hover) {
    state.hover = true;
    cursor('pointer');
  }
  return hover;
}

function mouseHoverModeToggleSwitch() {
  return mouseHover({
    "pos": {
      x: modeToggleSwitch.pos.x - modeToggleSwitch.size.w/4, 
      y: modeToggleSwitch.pos.y - modeToggleSwitch.size.h/4
    }, 
    "size": {
      w: modeToggleSwitch.size.w/2, 
      h: modeToggleSwitch.size.h/2
    }
  })
}

function mouseClicked() {
  if (mouseHover(architectureToggleButton)) {
    architectureToggle();
  } else if (mouseHoverModeToggleSwitch()) {
    modeToggle();
  } else if (mouseHover(epochSliderContainer)) {
    updateEpoch(seekEpoch());
  } else if (mouseHover(testSetToggleButton)) {
    showTestSetToggle();
  }
}

function checkMouse() {
  if (mouseIsPressed) {
    if (mouseHover(embeddingContainer)) {
      updateCodeOnMousePos();
    } else if (mouseHover(encodedContainer)) {
      noFill();
      strokeWeight(strokeSize/2);
      if (state.erasing) {
        stroke(255, 0, 0);
        ellipse(mouseX, mouseY, 2*state.scale);
        eraseEncoded();
      } else {
        stroke(0, 0, 255);
        ellipse(mouseX, mouseY, 0.75*state.scale);
        paintEncoded();
      }
    }
    // TODO allow dragging the epoch slider
  }
}

function editEncoded(distance, value) {
  const before = [...state.encoded];
  const x = mouseX - encodedContainer.pos.x;
  const y = mouseY - encodedContainer.pos.y;
  const w = encodedContainer.size.w/28;
  const h = encodedContainer.size.h/28;
  for (let i = 0; i < 28*28; i++) {
    const row = int(i/28);
    const column = i%28;
    const rowCenter = (0.5 + column)*w;
    const columnCenter = (0.5 + row)*h;
    const d = sqrt(sq(rowCenter - x) + sq(columnCenter - y));
    if (d < distance) {
      state.encoded[i] = value;
    }
  }
  if (!isEqual(before, state.encoded)) {
    updateCodeOnEncodedEdit();
  }
}

function paintEncoded() {
  editEncoded(0.3*state.scale, 1);
}

function eraseEncoded() {
  editEncoded(state.scale, 0);
}

function isEqual(array1, array2) {
  if (array1.length != array2.length) {
    return false;
  }
  for (let i = 0; i < array1.length; i++) {
    if (array1[i] != array2[i]) {
      return false;
    }
  }
  return true;
}

function updateCodeOnMousePos() {
  if ("img" in grid[state.shownArchitecture][state.shownEpoch]) {
    const xLow = grid[state.shownArchitecture][state.shownEpoch].info.low[0];
    const xHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[0];
    const yLow = grid[state.shownArchitecture][state.shownEpoch].info.low[1];
    const yHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[1];
    const x = constrain(mouseX, embeddingContainer.pos.x, embeddingContainer.pos.x + embeddingContainer.size.w) - embeddingContainer.pos.x;
    const y = constrain(mouseY, embeddingContainer.pos.y, embeddingContainer.pos.y + embeddingContainer.size.h) - embeddingContainer.pos.y;
    const embeddingX = xLow + x/embeddingContainer.size.w*(xHigh - xLow);
    const embeddingY = yHigh - y/embeddingContainer.size.h*(yHigh - yLow);
    if (state.code === null || embeddingX != state.code.x || embeddingY != state.code.y) {
      state.code = {x: embeddingX, y: embeddingY};
      updateDecoded();
      updateClosest();
      state.encoded = Array(28*28).fill(0);
    }
  }
}

function updateCodeOnEncodedEdit() {
  let data = false;
  for (let i = 0; i < state.encoded.length; i++) {
    if (state.encoded[i] != 0) {
      data = true;
      break;
    }
  }
  if (data) {
    const encoded = encode(mnistPreprocess(state.encoded));
    if (encoded) {
      state.code = {x: encoded[0], y: encoded[1]};
      updateDecoded();
      updateClosest();
    }
  } else {
    state.code = null;
    state.closest = null;
    state.closestLabel = null;
    state.decoded = null;
  }
}

function updateClosest() {
  if (state.code !== null && state.shownEpoch in embeddings[state.shownArchitecture]) {
    let iClosest = 0;
    let dClosest = null;
    for (let i = 0; i < state.testSetSize*2; i += 2) {
      const j = int(i/2);
      const embeddingX = embeddings[state.shownArchitecture][state.shownEpoch][i];
      const embeddingY = embeddings[state.shownArchitecture][state.shownEpoch][i + 1];
      const d = sq(state.code.x - embeddingX) + sq(state.code.y - embeddingY);
      if (dClosest === null || d < dClosest) {
        dClosest = d;
        iClosest = j;
      }
    }
    let img = createImage(28, 28);
    img.loadPixels();
    for (let i = 0; i < 28*28; i++) { 
      const v = images[28*28*iClosest + i]
      const j = i*4;
      img.pixels[j + 0] = v; 
      img.pixels[j + 1] = v;
      img.pixels[j + 2] = v;
      img.pixels[j + 3] = 255;
    }
    img.updatePixels();
    state.closest = img;
    state.closestLabel = labels[iClosest];
  }
}

function checkKeyboard() {
  if (keyIsDown("ArrowRight") && (state.keyboardHeldFrame === null || (frameCount - state.keyboardHeldFrame)%3 == 0)) {
    increaseEpoch();
    state.keyboardHeldFrame = frameCount;
  } else if (keyIsDown("ArrowLeft") && (state.keyboardHeldFrame === null || (frameCount - state.keyboardHeldFrame)%3 == 0)) {
    decreaseEpoch();
    state.keyboardHeldFrame = frameCount;
  } 
  if (!keyIsDown("ArrowLeft") && !keyIsDown("ArrowRight")) {
    state.keyboardHeldFrame = null;
  }
  if (keyIsDown("Shift")) {
    state.erasing = true;
  } else {
    state.erasing = false;
  }
}

function showTestSetToggle() {
  state.showTestSet = !state.showTestSet;
}

function architectureToggle() {
  state.architecture = state.architecture == "ae" ? "vae" : "ae";
}

function modeToggle() {
  state.mode = state.mode == "dark" ? "light" : "dark";
  updateColors();
}

function seekEpoch() {
  return round((constrain(mouseX, epochSliderContainer.pos.x, epochSliderContainer.pos.x + epochSliderContainer.size.w) - epochSliderContainer.pos.x)/epochSliderStepSize);
}

function updateEpoch(epoch) {
  if (epoch != state.epoch) {
    state.epoch = epoch;
  }
}

function increaseEpoch() {
  updateEpoch(constrain(state.epoch + 1, 0, state.epochs))
}

function decreaseEpoch() {
  updateEpoch(constrain(state.epoch - 1, 0, state.epochs))
}

function updateColors() {
  state.bgColor = state.mode == "dark" ? CONSTANTS.DARK_BG_COLOR : CONSTANTS.LIGHT_BG_COLOR;
  state.baseColor = state.mode == "dark" ? CONSTANTS.DARK_BASE_COLOR : CONSTANTS.LIGHT_BASE_COLOR;
  state.highlightColor = state.mode == "dark" ? CONSTANTS.DARK_HIGHLIGHT_COLOR : CONSTANTS.LIGHT_HIGHLIGHT_COLOR;
  state.focusColor = state.mode == "dark" ? CONSTANTS.DARK_FOCUS_COLOR : CONSTANTS.LIGHT_FOCUS_COLOR;
  document.body.style.backgroundColor = `rgb(${state.bgColor},${state.bgColor},${state.bgColor})`;
}

function sigmoid(x) {
  return 1/(1 + exp(-x));
}

function silu(x) {
  return x*sigmoid(x);
}

function forward(model, input, lastActivationFunction) {
  const weights = model.weight;
  const biases = model.bias;
  for (let i = 0; i < weights.length; i++) {
    const layerWeights = weights[i];
    const layerBiases = biases[i];
    input = layerForward(input, layerWeights, layerBiases, i < weights.length - 1 ? silu : lastActivationFunction);
  }
  return input;
}

function layerForward(input, weights, biases, activationFunction) {
  let output = [...biases];
  for (let i = 0; i < input.length; i++) {
    for (let j = 0; j < output.length; j++) {
      output[j] += weights[j*input.length + i]*input[i]
    }
  }
  return activate(output, activationFunction);
}

function activate(output, activationFunction) {
  let activatedOutput = [];
  for (let v of output) {
    activatedOutput.push(activationFunction(v));
  }
  return activatedOutput;
}

function decode(input) {
  if (state.shownEpoch in models[state.shownArchitecture]) {
    if (models[state.shownArchitecture][state.shownEpoch].ready) {
      return forward(models[state.shownArchitecture][state.shownEpoch].decoder, input, sigmoid);
    }
  } else {
    preload_model(state.shownArchitecture, state.shownEpoch);
  }
}

function encode(input) {
  if (state.shownEpoch in models[state.shownArchitecture]) {
    if (models[state.shownArchitecture][state.shownEpoch].ready) {
      let output = forward(models[state.shownArchitecture][state.shownEpoch].encoder, input, (x => x));
      if (state.shownArchitecture == "vae") {
        output = output.slice(0, 2);
      }
      return output;
    }
  } else {
    preload_model(state.shownArchitecture, state.shownEpoch);
  }
}

function updateDecoded() {
  const decoded = decode([state.code.x, state.code.y])
  if (decoded) {
    let img = createImage(28, 28);
    img.loadPixels();
    for (let i = 0; i < 28*28; i++) { 
      const v = decoded[i]*255;
      const j = i*4;
      img.pixels[j + 0] = v; 
      img.pixels[j + 1] = v;
      img.pixels[j + 2] = v;
      img.pixels[j + 3] = 255;
    }
    img.updatePixels();
    state.decoded = img;
  };
}

function updateEncoded() {
  const encoded = encode(state.encoded);
  if (!encoded) {
    state.code.x = encoded[0];
    state.code.y = encoded[1];
  };
}

function drawEmbeddingSpace() {
  let hover = mouseHover(embeddingContainer);
  let xLowLabel = "...";
  let xHighLabel = "...";
  let yLowLabel = "...";
  let yHighLabel = "...";
  if ("img" in grid[state.shownArchitecture][state.shownEpoch]) {
    image(grid[state.shownArchitecture][state.shownEpoch].img, embeddingContainer.pos.x, embeddingContainer.pos.y, embeddingContainer.size.w, embeddingContainer.size.h);
    const xLow = grid[state.shownArchitecture][state.shownEpoch].info.low[0];
    const xHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[0];
    const yLow = grid[state.shownArchitecture][state.shownEpoch].info.low[1];
    const yHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[1];
    xLowLabel = xLow.toFixed(2);
    xHighLabel = xHigh.toFixed(2);
    yLowLabel = yLow.toFixed(2);
    yHighLabel = yHigh.toFixed(2);
    if (state.showTestSet) {
      drawTestSet();
    }
    if (state.code !== null) {
      const shownCode = {x: constrain(state.code.x, xLow, xHigh) - xLow, y: constrain(state.code.y, yLow, yHigh) - yLow}
      strokeWeight(strokeSize);
      stroke(state.bgColor);
      fill(255*sin(frameCount/10), 255 - 255*sin(frameCount/10), 255 - 255*sin(frameCount/10))
      ellipse(embeddingContainer.pos.x + shownCode.x/(xHigh - xLow)*embeddingContainer.size.w, embeddingContainer.pos.y + (1 - shownCode.y/(yHigh - yLow))*embeddingContainer.size.h, state.scale/1.75);
    }
  }
  strokeWeight(strokeSize);
  stroke(hover ? state.highlightColor : state.baseColor);
  noFill();
  rect(embeddingContainer.pos.x, embeddingContainer.pos.y, embeddingContainer.size.w, embeddingContainer.size.h);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize/1.5);
  textAlign("left", "center");
  text(xLowLabel, embeddingContainer.pos.x - 0.2*state.scale, embeddingContainer.pos.y + embeddingContainer.size.h + state.scale/1.5);
  textAlign("right", "center");
  text(xHighLabel, embeddingContainer.pos.x + embeddingContainer.size.w + 0.1*state.scale, embeddingContainer.pos.y + embeddingContainer.size.h + state.scale/1.5);
  push();
  translate(embeddingContainer.pos.x + embeddingContainer.size.w + 0.6*state.scale, embeddingContainer.pos.y + embeddingContainer.size.h + 0.2*state.scale);
  rotate(-PI/2);
  textAlign("left", "center");
  text(yLowLabel, 0, 0);
  textAlign("right", "center");
  translate(embeddingContainer.size.h + 0.2*state.scale, 0)
  text(yHighLabel, 0, 0);
  pop();
}

function drawTestSet() {
  if (state.shownEpoch in embeddings[state.shownArchitecture] && "img" in grid[state.shownArchitecture][state.shownEpoch]) {
    if (state.shownEpoch in testSetEmbeddingsGraphics[state.shownArchitecture]) {
      image(testSetEmbeddingsGraphics[state.shownArchitecture][state.shownEpoch], embeddingContainer.pos.x, embeddingContainer.pos.y, embeddingContainer.size.w, embeddingContainer.size.h);
    } else {
      let g = createGraphics(embeddingContainer.size.w, embeddingContainer.size.h);
      let labelCums = {};
      const xLow = grid[state.shownArchitecture][state.shownEpoch].info.low[0];
      const xHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[0];
      const yLow = grid[state.shownArchitecture][state.shownEpoch].info.low[1];
      const yHigh = grid[state.shownArchitecture][state.shownEpoch].info.high[1];
      for (let i = 0; i < state.testSetSize*2; i += 2) {
        const j = int(i/2);
        const label = labels[j];
        if (!(label in labelCums)) {
          labelCums[label] = {sum: {x: 0, y: 0}, count: 0};
        }
        const embeddingX = embeddings[state.shownArchitecture][state.shownEpoch][i];
        const embeddingY = embeddings[state.shownArchitecture][state.shownEpoch][i + 1];
        const x = (embeddingX - xLow)/(xHigh - xLow)*embeddingContainer.size.w;
        const y = (1 - (embeddingY - yLow)/(yHigh - yLow))*embeddingContainer.size.h;
        g.stroke(CONSTANTS.PALETTE[label]);
        g.strokeWeight(strokeSize);
        g.point(x, y);
        labelCums[label].sum.x += embeddingX;
        labelCums[label].sum.y += embeddingY;
        labelCums[label].count++;
      }
      for (const [label, cums] of Object.entries(labelCums)) {
        const center = {x: cums.sum.x/cums.count, y: cums.sum.y/cums.count};
        g.stroke(CONSTANTS.DARK_BG_COLOR);
        g.strokeWeight(1.5*strokeSize);
        g.textStyle("bold");
        g.fill(CONSTANTS.PALETTE[label]);
        g.textSize(1.5*fontSize);
        g.textAlign("center", "center");
        const x = (center.x - xLow)/(xHigh - xLow)*embeddingContainer.size.w;
        const y = (1 - (center.y - yLow)/(yHigh - yLow))*embeddingContainer.size.h;
        g.text(label, x, y);
      } 
      testSetEmbeddingsGraphics[state.shownArchitecture][state.shownEpoch] = g;
    }
  }
}

function drawClosest() {
  noStroke();
  fill(CONSTANTS.DARK_BG_COLOR);
  rect(closestContainer.pos.x, closestContainer.pos.y, closestContainer.size.w, closestContainer.size.h);
  if (state.code !== null && state.closest !== null) {
    image(state.closest, closestContainer.pos.x, closestContainer.pos.y, closestContainer.size.w, closestContainer.size.h);
  }
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(closestContainer.pos.x, closestContainer.pos.y, closestContainer.size.w, closestContainer.size.h);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("left", "center");
  text("CLOSEST REAL", closestContainer.pos.x - 0.2*state.scale, closestContainer.pos.y - 2*state.scale);
  if (state.closestLabel !== null) {
    textSize(fontSize/1.5);
    text(`LABEL: ${state.closestLabel}`, closestContainer.pos.x - 0.15*state.scale, closestContainer.pos.y + closestContainer.size.h + state.scale/1.5);
  }
}

function drawEncoded() {
  let hover = mouseHover(encodedContainer);
  noStroke();
  fill(CONSTANTS.DARK_BG_COLOR);
  rect(encodedContainer.pos.x, encodedContainer.pos.y, encodedContainer.size.w, encodedContainer.size.h);
  fill(CONSTANTS.LIGHT_BG_COLOR);
  const w = encodedContainer.size.w/28;
  const h = encodedContainer.size.h/28;
  for (let i = 0; i < 28*28; i++) {
    if (state.encoded[i]) {
      const row = int(i/28);
      const column = i%28;
      rect(encodedContainer.pos.x + column*w, encodedContainer.pos.y + row*h, w, h);
    }
  }
  strokeWeight(strokeSize);
  stroke(hover ? state.highlightColor : state.baseColor);
  noFill();
  rect(encodedContainer.pos.x, encodedContainer.pos.y, encodedContainer.size.w, encodedContainer.size.h);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("left", "center");
  text("INPUT", encodedContainer.pos.x - 0.2*state.scale, encodedContainer.pos.y - 2*state.scale);
  textSize(fontSize/1.5);
  text("LMB DRAW", encodedContainer.pos.x - 0.15*state.scale, encodedContainer.pos.y + encodedContainer.size.h + state.scale/1.5);
  textAlign("right", "center");
  text("+ SHIFT ERASE", encodedContainer.pos.x + encodedContainer.size.w + 0.15*state.scale, encodedContainer.pos.y + encodedContainer.size.h + state.scale/1.5);
}

function drawDecoded() {
  noStroke();
  fill(CONSTANTS.DARK_BG_COLOR);
  rect(decodedContainer.pos.x, decodedContainer.pos.y, decodedContainer.size.w, decodedContainer.size.h);
  if (state.code !== null && state.decoded !== null) {
    image(state.decoded, decodedContainer.pos.x, decodedContainer.pos.y, decodedContainer.size.w, decodedContainer.size.h);
  }
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(decodedContainer.pos.x, decodedContainer.pos.y, decodedContainer.size.w, decodedContainer.size.h);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("left", "center");
  text("OUTPUT", decodedContainer.pos.x - 0.2*state.scale, decodedContainer.pos.y - state.scale);
}

function drawLossPlot() {
  const startX = epochSliderContainer.pos.x;
  const endX = startX + epochSliderContainer.size.w;
  const startY = lossPlotContainer.pos.y + 4*state.scale;
  const endY = lossPlotContainer.pos.y + 13*state.scale;
  const lowestLoss = min(min(trainLoss[state.shownArchitecture]), min(testLoss[state.shownArchitecture]));
  const highestLoss = max(max(trainLoss[state.shownArchitecture]), max(testLoss[state.shownArchitecture]));
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(lossPlotContainer.pos.x, lossPlotContainer.pos.y, lossPlotContainer.size.w, lossPlotContainer.size.h);
  line(lossPlotContainer.pos.x + 4*state.scale, lossPlotContainer.pos.y + 3*state.scale, lossPlotContainer.pos.x + 4*state.scale, lossPlotContainer.pos.y + 14*state.scale);
  line(lossPlotContainer.pos.x + 4*state.scale, lossPlotContainer.pos.y + 14*state.scale, lossPlotContainer.pos.x + 19*state.scale, lossPlotContainer.pos.y + 14*state.scale);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("center", "center");
  text(state.architecture == "ae" ? "BCE LOSS" : "BCE + KL LOSS", lossPlotContainer.pos.x + lossPlotContainer.size.w/2, lossPlotContainer.pos.y + 1.5*state.scale);
  textSize(fontSize/1.5);
  text("EPOCH", lossPlotContainer.pos.x + lossPlotContainer.size.w/2, lossPlotContainer.pos.y + 14.75*state.scale);
  text("0", startX, lossPlotContainer.pos.y + 14.75*state.scale);
  text(state.epochs, endX, lossPlotContainer.pos.y + 14.75*state.scale);
  strokeWeight(strokeSize/2);
  stroke(state.baseColor);
  line(startX, lossPlotContainer.pos.y + 14*state.scale, startX, lossPlotContainer.pos.y + 14.25*state.scale);
  line(endX, lossPlotContainer.pos.y + 14*state.scale, endX, lossPlotContainer.pos.y + 14.25*state.scale);
  line(lossPlotContainer.pos.x + 4*state.scale, startY, lossPlotContainer.pos.x + 3.75*state.scale, startY);
  line(lossPlotContainer.pos.x + 4*state.scale, endY, lossPlotContainer.pos.x + 3.75*state.scale, endY);
  line(epochSliderContainer.pos.x + epochSliderStepSize*state.epoch, startY, epochSliderContainer.pos.x + epochSliderStepSize*state.epoch, endY);
  push();
  noStroke();
  translate(lossPlotContainer.pos.x + 3.25*state.scale, lossPlotContainer.pos.y + 8.5*state.scale);
  rotate(3*PI/2);
  text("LOSS", 0, 0);
  text(round(highestLoss), 4.5*state.scale, 0);
  text(round(lowestLoss), -4.5*state.scale, 0);
  pop();
  noStroke();
  fill(state.bgColor);
  rect(lossPlotContainer.pos.x + 19*state.scale - 2.275*state.scale, lossPlotContainer.pos.y + 3*state.scale, 2.275*state.scale, 1.5*state.scale);
  textAlign("right", "top");
  fill(CONSTANTS.PALETTE[0]);
  text("TRAIN", lossPlotContainer.pos.x + 19*state.scale, lossPlotContainer.pos.y + 3*state.scale);
  fill(CONSTANTS.PALETTE[1]);
  text("TEST", lossPlotContainer.pos.x + 19*state.scale, lossPlotContainer.pos.y + 3.75*state.scale);
  for (let i = 0; i < state.epochs; i++) {
    const fromTrain = mapToPixel(i, trainLoss[state.shownArchitecture][i], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
    const toTrain = mapToPixel(i + 1, trainLoss[state.shownArchitecture][i + 1], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
    stroke(CONSTANTS.PALETTE[0]);
    line(fromTrain.x, fromTrain.y, toTrain.x, toTrain.y);
    const fromTest = mapToPixel(i, testLoss[state.shownArchitecture][i], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
    const toTest = mapToPixel(i + 1, testLoss[state.shownArchitecture][i + 1], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
    stroke(CONSTANTS.PALETTE[1]);
    line(fromTest.x, fromTest.y, toTest.x, toTest.y);
  }
  stroke(state.bgColor);
  fill(CONSTANTS.PALETTE[0]);
  const currentTrain = mapToPixel(state.shownEpoch, trainLoss[state.shownArchitecture][state.shownEpoch], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
  ellipse(currentTrain.x, currentTrain.y, state.scale/2);
  fill(CONSTANTS.PALETTE[1]);
  const currentTest = mapToPixel(state.shownEpoch, testLoss[state.shownArchitecture][state.shownEpoch], 0, state.epochs, lowestLoss, highestLoss, startX, endX, startY, endY);
  ellipse(currentTest.x, currentTest.y, state.scale/2);
}

function drawAccPlot() {
  const startX = epochSliderContainer.pos.x;
  const endX = startX + epochSliderContainer.size.w;
  const startY = accPlotContainer.pos.y + 4*state.scale;
  const endY = accPlotContainer.pos.y + 9*state.scale;
  const lowestAcc = min(acc[state.shownArchitecture]);
  const highestAcc = max(acc[state.shownArchitecture]);
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(accPlotContainer.pos.x, accPlotContainer.pos.y, accPlotContainer.size.w, accPlotContainer.size.h);
  line(accPlotContainer.pos.x + 4*state.scale, accPlotContainer.pos.y + 3*state.scale, accPlotContainer.pos.x + 4*state.scale, accPlotContainer.pos.y + 10*state.scale);
  line(accPlotContainer.pos.x + 4*state.scale, accPlotContainer.pos.y + 10*state.scale, accPlotContainer.pos.x + 19*state.scale, accPlotContainer.pos.y + 10*state.scale);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("center", "center");
  text("KNN ACCURACY", accPlotContainer.pos.x + accPlotContainer.size.w/2, accPlotContainer.pos.y + 1.5*state.scale);
  textSize(fontSize/1.5);
  text("EPOCH", accPlotContainer.pos.x + accPlotContainer.size.w/2, accPlotContainer.pos.y + 10.75*state.scale);
  text("0", startX, accPlotContainer.pos.y + 10.75*state.scale);
  text(state.epochs, endX, accPlotContainer.pos.y + 10.75*state.scale);
  strokeWeight(strokeSize/2);
  stroke(state.baseColor);
  line(startX, accPlotContainer.pos.y + 10*state.scale, startX, accPlotContainer.pos.y + 10.25*state.scale);
  line(endX, accPlotContainer.pos.y + 10*state.scale, endX, accPlotContainer.pos.y + 10.25*state.scale);
  line(accPlotContainer.pos.x + 4*state.scale, startY, accPlotContainer.pos.x + 3.75*state.scale, startY);
  line(accPlotContainer.pos.x + 4*state.scale, endY, accPlotContainer.pos.x + 3.75*state.scale, endY);
  line(epochSliderContainer.pos.x + epochSliderStepSize*state.epoch, startY, epochSliderContainer.pos.x + epochSliderStepSize*state.epoch, endY);
  push();
  noStroke();
  translate(accPlotContainer.pos.x + 3.25*state.scale, accPlotContainer.pos.y + 6.5*state.scale);
  rotate(3*PI/2);
  text("ACC", 0, 0);
  text(highestAcc.toFixed(2), 2.5*state.scale, 0);
  text(lowestAcc.toFixed(2), -2.5*state.scale, 0);
  pop();
  stroke(CONSTANTS.PALETTE[2]);
  for (let i = 0; i < state.epochs; i++) {
    const from = mapToPixel(i, acc[state.shownArchitecture][i], 0, state.epochs, lowestAcc, highestAcc, startX, endX, startY, endY);
    const to = mapToPixel(i + 1, acc[state.shownArchitecture][i + 1], 0, state.epochs, lowestAcc, highestAcc, startX, endX, startY, endY);
    line(from.x, from.y, to.x, to.y);
  }
  stroke(state.bgColor);
  fill(CONSTANTS.PALETTE[2]);
  const current = mapToPixel(state.shownEpoch, acc[state.shownArchitecture][state.shownEpoch], 0, state.epochs, lowestAcc, highestAcc, startX, endX, startY, endY);
  ellipse(current.x, current.y, state.scale/2);
}

function mapToPixel(x, y, lowX, highX, lowY, highY, startX, endX, startY, endY) {
  return {x: startX + (endX - startX)*(x - lowX)/(highX - lowX), y: endY - (endY - startY)*(y - lowY)/(highY - lowY)};
}

function drawEpochSlider() {
  let hover = mouseHover(epochSliderContainer);
  strokeWeight(1.25*strokeSize);
  stroke(hover ? state.highlightColor : state.baseColor);
  line(epochSliderContainer.pos.x, epochSliderContainer.pos.y + epochSliderContainer.size.h/2, epochSliderContainer.pos.x + epochSliderContainer.size.w, epochSliderContainer.pos.y + epochSliderContainer.size.h/2);
  noStroke();
  fill(hover ? state.focusColor : state.highlightColor);
  ellipse(epochSliderContainer.pos.x + epochSliderStepSize*state.epoch, epochSliderContainer.pos.y + epochSliderContainer.size.h/2, 0.7*state.scale);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("right", "center");
  text(`EPOCH ${String(state.epoch).padStart(String(state.epochs).length, "0")}`, epochSliderContainer.pos.x - state.scale, epochSliderContainer.pos.y + epochSliderContainer.size.h/2);
}

function drawButton(button, label) {
  let hover = mouseHover(button);
  strokeWeight(strokeSize);
  stroke(hover ? state.focusColor : state.baseColor);
  noFill();
  rect(button.pos.x, button.pos.y, button.size.w, button.size.h);
  noStroke();
  textStyle("bold");
  fill(hover ? state.focusColor : state.highlightColor);
  textSize(fontSize);
  textAlign("center", "center");
  text(label, button.pos.x + button.size.w/2, button.pos.y + button.size.h/2);
}

function drawArchitectureToggleButton() {
  architectureToggleButton.size.w = state.architecture == "ae" ? 7.25*state.scale : 14.5*state.scale;
  drawButton(architectureToggleButton, state.architecture == "ae" ? "AUTOENCODER" : "VARIATIONAL AUTOENCODER");
}

function drawModeToggleSwitch() {
  let hover = mouseHoverModeToggleSwitch();
  if (state.mode == "dark") {
    for (let i = 0; i < 4; i++) {
      push();
      translate(modeToggleSwitch.pos.x, modeToggleSwitch.pos.y);
      rotate(i*PI/4);
      stroke(hover ? state.focusColor : state.baseColor);
      strokeWeight(strokeSize);
      line(-modeToggleSwitch.size.w/4, 0, modeToggleSwitch.size.h/4, 0);
      pop();
    }
    noStroke();
    fill(state.bgColor);
    ellipse(modeToggleSwitch.pos.x, modeToggleSwitch.pos.y, modeToggleSwitch.size.w/2.3);
    stroke(hover ? state.focusColor : state.baseColor);
    strokeWeight(0.75*strokeSize);
    noFill();
    ellipse(modeToggleSwitch.pos.x, modeToggleSwitch.pos.y, modeToggleSwitch.size.w/3.5);
  } else {
    fill(hover ? state.focusColor : state.baseColor);
    noStroke();
    ellipse(modeToggleSwitch.pos.x, modeToggleSwitch.pos.y, modeToggleSwitch.size.w/2.5);
    fill(CONSTANTS.LIGHT_BG_COLOR);
    ellipse(modeToggleSwitch.pos.x+modeToggleSwitch.size.w/12, modeToggleSwitch.pos.y, modeToggleSwitch.size.h*0.6/2.5);
  }
}

function mnistPreprocess(input) {
  return flatten(fromImage(blurImage(toImage(center(resize(trim(reshape(input, 28, 28), 0), 20, 20), 28, 28)), 1)));
}

function fromImage(img) {
  let output = [];
  img.loadPixels();
  for (let i = 0; i < img.height; i++) {
    let row = [];
    for (let j = 0; j < img.width; j++) {
      row.push(img.pixels[4*(i*img.width + j)]/255)
    }
    output.push(row);
  }
  return output;
}

function toImage(input) {
  const inputWidth = input[0].length;
  const inputHeight = input.length;
  let img = createImage(inputWidth, inputHeight);
  img.loadPixels();
  for (let i = 0; i < inputHeight*inputWidth; i++) { 
    const y = int(i/inputWidth);
    const x = i%inputWidth;
    const v = input[y][x]*255;
    const j = i*4;
    img.pixels[j + 0] = v;
    img.pixels[j + 1] = v;
    img.pixels[j + 2] = v;
    img.pixels[j + 3] = 255;
  }
  img.updatePixels();
  return img;
}

function reshape(input, width, height) {
  let output = [];
  for (let i = 0; i < height; i++) {
    let row = [];
    for (let j = 0; j < width; j++) {
      row.push(input[(i*width + j)]);
    }
    output.push(row);
  }
  return output;
}

function resize(input, width, height, keepAR=true) {
  let output = toImage(input);
  if (!keepAR) {
    output.resize(width, height);
  } else {
    const widthRatio = width/output.width;
    const heightRatio = height/output.height;
    if (widthRatio < heightRatio) {
      output.resize(width, max(1, round(output.height*widthRatio)));
    } else {
      output.resize(max(1, round(output.width*heightRatio)), height);
    }
  }
  return fromImage(output);
}

function blurImage(img, radius) {
  img.filter(BLUR, radius);
  return img;
}

function trim(input, value=0) {
  const inputWidth = input[0].length;
  const inputHeight = input.length;
  let data = false;
  let dataRows = Array(inputHeight).fill(false);
  let dataColumns = Array(inputWidth).fill(false);
  for (let i = 0; i < inputHeight; i++) {
    for (let j = 0; j < inputWidth; j++) {
      if (input[i][j] != value) {
        data = true;
        dataRows[i] = true;
        dataColumns[j] = true;
      }
    }
  }
  if (!data) {
    return input;
  }
  let rowStart = 0;
  for (let i = 0; i < inputHeight; i++) {
    if (dataRows[i]) {
      break;
    } else {
      rowStart++;
    }
  }
  let rowEnd = inputHeight - 1;
  for (let i = inputHeight - 1; i >= 0; i--) {
    if (dataRows[i]) {
      break;
    } else {
      rowEnd--;
    }
  }
  let colStart = 0;
  for (let i = 0; i < inputWidth; i++) {
    if (dataColumns[i]) {
      break;
    } else {
      colStart++;
    }
  }
  let colEnd = inputWidth - 1;
  for (let i = inputWidth - 1; i >= 0; i--) {
    if (dataColumns[i]) {
      break;
    } else {
      colEnd--;
    }
  }
  let output = [];
  for (let i = rowStart; i <= rowEnd; i++) {
    let row = [];
    for (let j = colStart; j <= colEnd; j++) {
      row.push(input[i][j]);
    }
    output.push(row);
  }
  return output;
}

function center(input, width, height, value=0) {
  const inputWidth = input[0].length;
  const inputHeight = input.length;
  let shiftRows = int((height - inputHeight)/2);
  let shiftCols = int((width - inputWidth)/2);
  let rowSum = 0;
  let colSum = 0;
  let total = 0;
  for (let i = 0; i < inputHeight; i++) {
    for (let j = 0; j < inputWidth; j++) {
      rowSum += i*input[i][j];
      colSum += j*input[i][j];
      total += input[i][j];
    }
  }
  shiftRows += constrain(round(inputHeight/2 - rowSum/total), -shiftRows, shiftRows);
  shiftCols += constrain(round(inputWidth/2 - colSum/total), -shiftCols, shiftCols);
  let output = [];
  for (let i = 0; i < height; i++) {
    output.push(Array(width).fill(value));
  }
  for (let i = shiftRows; i < inputHeight + shiftRows; i++) {
    for (let j = shiftCols; j < inputWidth + shiftCols; j++) {
      output[i][j] = input[i - shiftRows][j - shiftCols];
    }
  }
  return output;
}

function flatten(input) {
  const inputWidth = input[0].length;
  const inputHeight = input.length;
  let output = []
  for (let i = 0; i < inputHeight; i++) {
    for (let j = 0; j < inputWidth; j++) {
      output.push(input[i][j]);
    }
  }
  return output;
}