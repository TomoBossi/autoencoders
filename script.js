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
  decoded: null,
  encoded: null,
};

let info = {};
let grid = {ae: {}, vae: {}};
let embeddings = {ae: {}, vae: {}};
let models = {ae: {}, vae: {}};
let images = null
let labels = null
let testSetEmbeddingsGraphics = {ae: {}, vae: {}};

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
  epochSliderContainer = {pos: {x: width - 13.1*state.scale, y: 1.5*state.scale}, size: {w: 9*state.scale, h: state.scale}};
  epochSliderStepSize = epochSliderContainer.size.w/state.epochs;

  fontSize = state.scale;
  strokeSize = 0.2*state.scale;
}

function draw() {
  checkMouse();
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
    state.decoded = null;
    state.encoded = null;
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
  } else if (mouseHover(embeddingContainer)) {
    updateCodeOnMousePos();
  }
}

function checkMouse() {
  if (mouseIsPressed && mouseHover(embeddingContainer)) {
    updateCodeOnMousePos();
  }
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
    }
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
      const d = sq(state.code.x - embeddingX) + sq(state.code.y - embeddingY)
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
}

function drawEncoded() {
  let hover = mouseHover(encodedContainer);
  strokeWeight(strokeSize);
  stroke(hover ? state.highlightColor : state.baseColor);
  fill(CONSTANTS.DARK_BG_COLOR);
  rect(encodedContainer.pos.x, encodedContainer.pos.y, encodedContainer.size.w, encodedContainer.size.h);
  noStroke();
  textStyle("bold");
  fill(state.highlightColor);
  textSize(fontSize);
  textAlign("left", "center");
  text("INPUT", encodedContainer.pos.x - 0.2*state.scale, encodedContainer.pos.y - 2*state.scale);
  textSize(fontSize/1.5);
  text("L DRAW", encodedContainer.pos.x - 0.15*state.scale, encodedContainer.pos.y + encodedContainer.size.h + state.scale/1.5);
  textAlign("right", "center");
  text("R ERASE", encodedContainer.pos.x + encodedContainer.size.w + 0.15*state.scale, encodedContainer.pos.y + encodedContainer.size.h + state.scale/1.5);

}

function drawDecoded() {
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
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(lossPlotContainer.pos.x, lossPlotContainer.pos.y, lossPlotContainer.size.w, lossPlotContainer.size.h);
}

function drawAccPlot() {
  strokeWeight(strokeSize);
  stroke(state.baseColor);
  noFill();
  rect(accPlotContainer.pos.x, accPlotContainer.pos.y, accPlotContainer.size.w, accPlotContainer.size.h);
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
  text(`EPOCH ${String(state.epoch).padStart(String(state.epochs).length, "0")} / ${state.epochs}`, epochSliderContainer.pos.x - state.scale, epochSliderContainer.pos.y + epochSliderContainer.size.h/2);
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