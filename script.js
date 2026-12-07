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
};

let state = {
  architecture: "ae",
  prevArchitecture: "ae",
  epoch: 0,
  prevEpoch: 0,
  epochs: 0,
  layerSizes: [],
  mode: "dark",
  bgColor: CONSTANTS.DARK_BG_COLOR,
  baseColor: CONSTANTS.DARK_BASE_COLOR,
  highlightColor: CONSTANTS.DARK_HIGHLIGHT_COLOR,
  focusColor: CONSTANTS.DARK_FOCUS_COLOR,
  hover: false,
  scale: 1,
};

let info = {};
let grid = {ae: {}, vae: {}};
let embeddings = {ae: {}, vae: {}};
let models = {ae: {}, vae: {}};
let images = null
let labels = null

let modeToggleSwitch = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let architectureToggleButton = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
let testSetToggleButton = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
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
  }
}

async function preload_info() {
  info = await loadJSON('./export/data/info.json');
  state.epochs = info.epochs;
  state.epoch = state.epochs;
  state.prevEpoch = state.epochs;
  state.layerSizes = info.layer_sizes;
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
  textFont("Courier New");
  smooth();
  frameRate(60);
  state.scale = windowWidth/80;
  createCanvas(0.985*windowWidth, 30*state.scale);
  updateColors();

  await preload_export();

  modeToggleSwitch = {pos: {x: width - state.scale, y: 2*state.scale}, size: {w: 2*state.scale, h: 2*state.scale}};
  architectureToggleButton = {pos: {x: 1.5*state.scale, y: 1.5*state.scale}, size: {w: 0, h: 1.5*state.scale}};
  testSetToggleButton = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
  lossPlotContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
  accPlotContainer = {pos: {x: 0, y: 0}, size: {w: 0, h: 0}};
  epochSliderContainer = {pos: {x: width - 30*state.scale, y: 1.5*state.scale}, size: {w: 25*state.scale, h: state.scale}};
  epochSliderStepSize = epochSliderContainer.size.w/state.epochs;

  fontSize = state.scale;
  strokeSize = 0.2*state.scale;
}

function draw() {
  checkKeyboard();
  if (state.architecture != state.prevArchitecture || state.epoch != state.prevEpoch) {
    preload_embeddings(state.architecture, state.epoch);
    preload_grid(state.architecture, state.epoch);
    state.prevArchitecture = state.architecture;
    state.prevEpoch = state.epoch;
  }
  cursor("");
  state.hover = false;
  background(state.bgColor);
  drawModeToggleSwitch();
  drawArchitectureToggleButton();
  drawEpochSlider();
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
    updateEpoch(seekEpoch())
  }
}

function checkKeyboard() {
  if (keyIsDown("ArrowLeft") && frameCount%10 == 0) {
    decreaseEpoch();
  } else if (keyIsDown("ArrowRight") && frameCount%10 == 0) {
    increaseEpoch();
  }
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
  fill(state.baseColor);
  textSize(fontSize);
  textAlign("right", "center");
  text(`EPOCH ${String(state.epoch).padStart(String(state.epochs).length, "0")} / ${state.epochs}`, epochSliderContainer.pos.x - state.scale, epochSliderContainer.pos.y + epochSliderContainer.size.h/2 + 0.1*state.scale);
}

function drawButton(button, label) {
  let hover = mouseHover(button);
  strokeWeight(strokeSize);
  stroke(hover ? state.focusColor : state.baseColor);
  rect(button.pos.x, button.pos.y, button.size.w, button.size.h);
  noStroke();
  textStyle("bold");
  fill(hover ? state.focusColor : state.highlightColor);
  textSize(fontSize);
  textAlign("center", "center");
  text(label, button.pos.x + button.size.w/2, button.pos.y + button.size.h/2 + 0.1*state.scale);
}

function drawArchitectureToggleButton() {
  architectureToggleButton.size.w = state.architecture == "ae" ? 9*state.scale : 16*state.scale;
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