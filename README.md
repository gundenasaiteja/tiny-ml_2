# TinyML – MNIST Inference on ESP32 (Checkpointed Inference Project)

A quantization-aware-trained CNN for MNIST handwritten digits, running fully
on an **ESP32** with **TensorFlow Lite Micro**. It is the baseline for my
TinyML course project on **intermittent (checkpointed) inference**, where
inference must resume from the last saved checkpoint after a complete power loss
instead of restarting from zero.

**Status:** Ongoing. Baseline on-device inference works; checkpoint and resume is in progress.

## What works now

- Loads a quantized TFLite model (23,752 bytes, about 23.2 KB) stored in flash
- Allocates a 100 KB tensor arena and runs inference on a hard-coded MNIST test image
- Registers only the operators the model needs: Quantize, Conv2D, MaxPool2D,
  Reshape, FullyConnected, Dequantize
- Prints over serial: flash size, free RAM before and after allocation, model size,
  per-operator tensor shapes, inference time, output scores and the predicted digit

## Raspberry Pi touchscreen app

`raspberry-pi/mnist_touchscreen.py` is a pygame app where you draw a digit on a
touchscreen. It centres the drawing into a 28x28 image and sends it to the
ESP32 over USB serial (115200 baud).

| Direction | Message |
| --- | --- |
| Pi to ESP32 | `M` requests a memory and performance report |
| Pi to ESP32 | `I` + 784 bytes sends a 28x28 image |
| ESP32 to Pi | `PRED:<digit>`, `INFERENCE_US:<microseconds>`, `REPORT_START ... REPORT_END` |

The ESP32-side serial handler for these commands is still being added to `src/main.cpp`.

## Project goal: intermittent inference

RAM is lost when power is cut, so progress must be saved to non-volatile memory.
Planned design:

- Split inference into resumable units (layer index plus activations)
- Save checkpoints to flash with a sequence number and CRC (write data first, commit header last)
- On boot, pick the latest valid checkpoint and resume
- Verify that the final output after many interruptions matches an uninterrupted run
- Measure checkpoint overhead, work lost per failure, and compare against restart-from-scratch

## Hardware and tools

- ESP32 DevKit (`esp32dev`), Arduino framework
- PlatformIO and TensorFlow Lite Micro (`spaziochirale/Chirale_TensorFLowLite`)
- Raspberry Pi with touchscreen (Python, pygame, pyserial, NumPy, Pillow)
- Wokwi simulation config included (`wokwi.toml`, `diagram.json`)

## Project structure

text
esp32-mnist-tinyml/
├── src/
│   ├── main.cpp          # setup, model load, inference, serial output
│   └── model_data.cc     # quantized model as a C array
├── include/
│   ├── model_data.h
│   └── mnist_image.h     # one 28x28 MNIST test image (float)
├── raspberry-pi/
│   ├── mnist_touchscreen.py
│   └── requirements.txt
├── platformio.ini
├── wokwi.toml
├── diagram.json
└── README.md


## Build and run

**ESP32 firmware**

1. Install VS Code and the PlatformIO extension.
2. Open this folder in VS Code.
3. Build and upload: `pio run -t upload`
4. Open the serial monitor at 115200 baud: `pio device monitor -b 115200`

**Raspberry Pi app**

bash
cd raspberry-pi
pip install -r requirements.txt
python3 mnist_touchscreen.py


## Roadmap

- [x] Quantized CNN running on ESP32
- [x] Memory and latency reporting over serial
- [x] Raspberry Pi touchscreen app (Pi side)
- [ ] ESP32 serial handler for the Pi commands
- [ ] Checkpoint save and resume with CRC
- [ ] Power-failure testing and comparison with restart-from-scratch

## Author

Sai Teja