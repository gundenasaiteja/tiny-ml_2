
#!/usr/bin/env python3
"""
MNIST touchscreen application for Raspberry Pi + ESP32.

Commands:
Pi -> ESP32:
    M                 Request memory/performance report
    I + 784 bytes     Send MNIST image

ESP32 -> Pi:
    REPORT_START ... REPORT_END
    PRED:<digit>
    INFERENCE_US:<microseconds>
"""

import glob
import sys
import time

import numpy as np
import pygame
import serial
from PIL import Image

# ---------- Settings ----------
SERIAL_PORT = None
BAUD_RATE = 115200
CANVAS_SIZE = 320
BRUSH_RADIUS = 11
PACKET_MARKER = b"I"
REPORT_COMMAND = b"M"
PIXEL_COUNT = 28 * 28

pygame.init()
pygame.display.set_caption("MNIST TinyML - Raspberry Pi + ESP32")

screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
SCREEN_W, SCREEN_H = screen.get_size()

clock = pygame.time.Clock()
font = pygame.font.Font(None, 34)
small_font = pygame.font.Font(None, 24)
tiny_font = pygame.font.Font(None, 21)

# ---------- Screen layout ----------
canvas_rect = pygame.Rect(35, 90, CANVAS_SIZE, CANVAS_SIZE)

button_x = SCREEN_W - 190

clear_rect = pygame.Rect(button_x, 105, 155, 54)
predict_rect = pygame.Rect(button_x, 175, 155, 54)
info_rect = pygame.Rect(button_x, 245, 155, 54)
quit_rect = pygame.Rect(button_x, 315, 155, 54)

canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
canvas.fill((0, 0, 0))

drawing = False
last_pos = None

prediction_text = "Draw a digit"
latency_text = "Inference: --"

status_text = "Connecting to ESP32..."

report_lines = [
    "Press INFO to request measurements."
]

ser = None


# ---------- Serial connection ----------
def find_serial_port():

    if SERIAL_PORT:
        return SERIAL_PORT

    candidates = sorted(
        glob.glob("/dev/ttyUSB*") +
        glob.glob("/dev/ttyACM*")
    )

    return candidates[0] if candidates else None


def connect_esp32():

    port = find_serial_port()

    if not port:
        raise RuntimeError(
            "No USB serial device found. Check ESP32 cable."
        )

    device = serial.Serial(
        port,
        BAUD_RATE,
        timeout=0.15,
        write_timeout=3
    )

    time.sleep(2.0)
    device.reset_input_buffer()

    print("Connected to ESP32:", port)

    return device


# ---------- Image processing ----------
def make_mnist_image(surface):

    rgb = pygame.surfarray.array3d(surface)

    gray = np.max(rgb, axis=2).T.astype(np.uint8)

    ys, xs = np.where(gray > 20)

    if len(xs) == 0:
        raise ValueError("Please draw a digit first.")

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1

    cropped = gray[y0:y1, x0:x1]

    pil = Image.fromarray(cropped, mode="L")

    pil.thumbnail((20, 20), Image.Resampling.LANCZOS)

    result = Image.new("L", (28, 28), 0)

    px = (28 - pil.width) // 2
    py = (28 - pil.height) // 2

    result.paste(pil, (px, py))

    return np.asarray(
        result,
        dtype=np.uint8
    ).reshape(PIXEL_COUNT)


# ---------- Request ESP32 memory report ----------
def request_report(device):

    global report_lines, status_text

    report_lines = []

    device.reset_input_buffer()

    device.write(REPORT_COMMAND)
    device.flush()

    deadline = time.time() + 5.0
    started = False

    while time.time() < deadline:

        raw = device.readline()

        if not raw:
            continue

        line = raw.decode(
            "ascii",
            errors="ignore"
        ).strip()

        if not line:
            continue

        if line == "REPORT_START":

            started = True
            report_lines = []
            continue

        if line == "REPORT_END":

            if started:
                status_text = "Performance report received"
                return

        if started:
            report_lines.append(line)

    if report_lines:
        status_text = "Partial report received"
    else:
        status_text = (
            "No report. Check ESP32 M command."
        )


# ---------- Digit prediction ----------
def predict(device):

    global prediction_text
    global latency_text
    global status_text

    pixels = make_mnist_image(canvas)

    device.reset_input_buffer()

    device.write(PACKET_MARKER)
    device.write(pixels.tobytes())
    device.flush()

    status_text = "Waiting for ESP32 prediction..."

    deadline = time.time() + 8.0

    got_prediction = False

    while time.time() < deadline:

        raw = device.readline()

        if not raw:
            continue

        line = raw.decode(
            "ascii",
            errors="ignore"
        ).strip()

        if line.startswith("PRED:"):

            digit = line.split(":", 1)[1]

            prediction_text = (
                "Predicted digit: " + digit
            )

            got_prediction = True

        elif line.startswith("INFERENCE_US:"):

            try:

                elapsed_us = int(
                    line.split(":", 1)[1]
                )

                elapsed_ms = elapsed_us / 1000.0

                latency_text = (
                    f"Inference: {elapsed_ms:.3f} ms"
                    
                )

            except ValueError:

                latency_text = "Inference timing unavailable"

            if got_prediction:

                status_text = "Inference completed on ESP32"
                return

        elif line.startswith("ERROR:"):

            status_text = "ESP32 error: " + line
            return

    if not got_prediction:

        status_text = "No prediction received"


# ---------- Drawing helpers ----------
def draw_button(rect, label, color):

    pygame.draw.rect(
        screen,
        color,
        rect,
        border_radius=9
    )

    text = font.render(
        label,
        True,
        (255, 255, 255)
    )

    screen.blit(
        text,
        text.get_rect(center=rect.center)
    )


def draw_report():

    x = 35 + CANVAS_SIZE + 30
    y = 390

    title = small_font.render(
        "ESP32 PERFORMANCE",
        True,
        (130, 220, 190)
    )

    screen.blit(title, (x, y))

    y += 25

    for line in report_lines:

        rendered = tiny_font.render(
            line[:35],
            True,
            (225, 230, 235)
        )

        screen.blit(rendered, (x, y))

        y += 19

        if y > SCREEN_H - 55:
            break


# ---------- Main application ----------
running = True

try:

    ser = connect_esp32()

    status_text = "ESP32 connected - draw a digit"

except Exception as exc:

    status_text = str(exc)


while running:

    screen.fill((28, 32, 42))

    heading = font.render(
        "MNIST Digit Recognition",
        True,
        (255, 255, 255)
    )

    screen.blit(heading, (35, 25))

    pygame.draw.rect(
        screen,
        (230, 230, 230),
        canvas_rect,
        border_radius=5
    )

    screen.blit(canvas, canvas_rect.topleft)

    pygame.draw.rect(
        screen,
        (120, 130, 145),
        canvas_rect,
        2,
        border_radius=5
    )

    draw_button(clear_rect, "CLEAR", (90, 100, 120))
    draw_button(predict_rect, "PREDICT", (20, 135, 90))
    draw_button(info_rect, "INFO", (45, 100, 155))
    draw_button(quit_rect, "EXIT", (150, 65, 65))

    pred = font.render(
        prediction_text,
        True,
        (255, 220, 90)
    )

    screen.blit(pred, (button_x - 20, 385))

    latency = small_font.render(
        latency_text,
        True,
        (180, 220, 255)
    )

    screen.blit(latency, (button_x - 20, 420))

    draw_report()

    status = small_font.render(
        status_text[:75],
        True,
        (210, 215, 225)
    )

    screen.blit(
        status,
        (35, SCREEN_H - 28)
    )

    pygame.display.flip()

    for event in pygame.event.get():

        if event.type == pygame.QUIT:

            running = False

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:

            pos = event.pos

            if canvas_rect.collidepoint(pos):

                drawing = True

                local = (
                    pos[0] - canvas_rect.x,
                    pos[1] - canvas_rect.y
                )

                last_pos = local

                pygame.draw.circle(
                    canvas,
                    (255, 255, 255),
                    local,
                    BRUSH_RADIUS
                )

            elif clear_rect.collidepoint(pos):

                canvas.fill((0, 0, 0))

                prediction_text = "Draw a digit"
                latency_text = "Inference: --"

                status_text = "Canvas cleared"

            elif predict_rect.collidepoint(pos):

                if ser is None or not ser.is_open:

                    try:
                        ser = connect_esp32()

                    except Exception as exc:
                        status_text = str(exc)

                if ser is not None and ser.is_open:

                    try:
                        predict(ser)

                    except Exception as exc:
                        status_text = str(exc)

            elif info_rect.collidepoint(pos):

                if ser is None or not ser.is_open:

                    try:
                        ser = connect_esp32()

                    except Exception as exc:
                        status_text = str(exc)

                if ser is not None and ser.is_open:

                    try:
                        request_report(ser)

                    except Exception as exc:
                        status_text = str(exc)

            elif quit_rect.collidepoint(pos):

                running = False

        elif event.type == pygame.MOUSEBUTTONUP:

            drawing = False
            last_pos = None

        elif event.type == pygame.MOUSEMOTION and drawing:

            pos = event.pos

            if canvas_rect.collidepoint(pos):

                local = (
                    pos[0] - canvas_rect.x,
                    pos[1] - canvas_rect.y
                )

                if last_pos is not None:

                    pygame.draw.line(
                        canvas,
                        (255, 255, 255),
                        last_pos,
                        local,
                        BRUSH_RADIUS * 2
                    )

                pygame.draw.circle(
                    canvas,
                    (255, 255, 255),
                    local,
                    BRUSH_RADIUS
                )

                last_pos = local

    clock.tick(60)


# ---------- Cleanup ----------
if ser is not None and ser.is_open:
    ser.close()

pygame.quit()
sys.exit(0)
