"use strict";

const ZOOM = 4;
// Pointer travel, in screen pixels, below which a gesture counts as a click.
const CLICK_TOLERANCE = 4;

const view = document.getElementById("view");
const image = document.getElementById("image");
const boxes = {
  automatic: document.getElementById("automatic"),
  manual: document.getElementById("manual"),
  draft: document.getElementById("draft"),
};

let bboxes = { automatic: null, manual: null };
let zoom = 1;
// Top-left corner of the visible area, in unzoomed display pixels.
let origin = { x: 0, y: 0 };
let drag = null;

function send(type, data) {
  window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

/** Screen pixels per original image pixel. */
function scale() {
  return (view.clientWidth / image.naturalWidth) * zoom;
}

function placeBox(element, left, top, right, bottom) {
  element.style.display = "block";
  element.style.left = `${left}px`;
  element.style.top = `${top}px`;
  element.style.width = `${right - left}px`;
  element.style.height = `${bottom - top}px`;
}

function redraw() {
  if (!image.naturalWidth) return;
  image.style.transform =
    `scale(${zoom}) translate(${-origin.x}px, ${-origin.y}px)`;

  for (const name of ["automatic", "manual"]) {
    const bbox = bboxes[name];
    if (!bbox) {
      boxes[name].style.display = "none";
      continue;
    }
    const s = scale();
    // Draw the 2px border outside the box so that it does not cover the ball.
    placeBox(
      boxes[name],
      bbox[0] * s - origin.x * zoom - 2,
      bbox[1] * s - origin.y * zoom - 2,
      bbox[2] * s - origin.x * zoom + 2,
      bbox[3] * s - origin.y * zoom + 2,
    );
  }

  if (drag) {
    placeBox(
      boxes.draft,
      Math.min(drag.x1, drag.x2),
      Math.min(drag.y1, drag.y2),
      Math.max(drag.x1, drag.x2),
      Math.max(drag.y1, drag.y2),
    );
  } else {
    boxes.draft.style.display = "none";
  }
}

function pointerPosition(event) {
  const rect = view.getBoundingClientRect();
  return {
    x: clamp(event.clientX - rect.left, 0, rect.width),
    y: clamp(event.clientY - rect.top, 0, rect.height),
  };
}

function toggleZoom(point) {
  if (zoom > 1) {
    zoom = 1;
    origin = { x: 0, y: 0 };
    return;
  }
  zoom = ZOOM;
  const visibleWidth = view.clientWidth / zoom;
  const visibleHeight = view.clientHeight / zoom;
  origin = {
    x: clamp(point.x - visibleWidth / 2, 0, view.clientWidth - visibleWidth),
    y: clamp(point.y - visibleHeight / 2, 0, view.clientHeight - visibleHeight),
  };
}

view.addEventListener("pointerdown", (event) => {
  if (drag || event.button !== 0 || !image.naturalWidth) return;
  // Keeps the drag alive when the pointer leaves the image or the iframe.
  view.setPointerCapture(event.pointerId);
  const { x, y } = pointerPosition(event);
  drag = { id: event.pointerId, x1: x, y1: y, x2: x, y2: y };
  redraw();
});

view.addEventListener("pointermove", (event) => {
  if (!drag || event.pointerId !== drag.id) return;
  const { x, y } = pointerPosition(event);
  drag.x2 = x;
  drag.y2 = y;
  redraw();
});

view.addEventListener("pointerup", (event) => {
  if (!drag || event.pointerId !== drag.id) return;
  const { x, y } = pointerPosition(event);
  const { x1, y1 } = drag;
  drag = null;

  const width = Math.abs(x - x1);
  const height = Math.abs(y - y1);
  if (Math.max(width, height) < CLICK_TOLERANCE) {
    toggleZoom({ x, y });
  } else if (width >= 1 && height >= 1) {
    const s = scale();
    const toX = (value) =>
      clamp((value + origin.x * zoom) / s, 0, image.naturalWidth);
    const toY = (value) =>
      clamp((value + origin.y * zoom) / s, 0, image.naturalHeight);
    bboxes.manual = [
      toX(Math.min(x1, x)),
      toY(Math.min(y1, y)),
      toX(Math.max(x1, x)),
      toY(Math.max(y1, y)),
    ];
    send("streamlit:setComponentValue", {
      value: { bbox: bboxes.manual, id: Date.now() },
      dataType: "json",
    });
  }
  redraw();
});

view.addEventListener("pointercancel", () => {
  drag = null;
  redraw();
});

image.addEventListener("load", redraw);

let lastWidth = 0;
new ResizeObserver(() => {
  // A new width invalidates the zoom origin, which is in display pixels.
  if (view.clientWidth !== lastWidth) {
    lastWidth = view.clientWidth;
    zoom = 1;
    origin = { x: 0, y: 0 };
  }
  send("streamlit:setFrameHeight", { height: view.offsetHeight });
  redraw();
}).observe(view);

window.addEventListener("message", (event) => {
  if (event.data.type !== "streamlit:render") return;
  const { src, automatic_bbox, manual_bbox } = event.data.args;
  bboxes = { automatic: automatic_bbox, manual: manual_bbox };
  if (image.src !== src) {
    zoom = 1;
    origin = { x: 0, y: 0 };
    image.src = src;
  }
  redraw();
});

send("streamlit:componentReady", { apiVersion: 1 });
