# PCB Assembly Intelligence

An AI-assisted PCB component inspection prototype that compares a known-good (golden) PCB image against an inspection image.

## Features

- Detects Capacitors, Connectors, and ICs using an ONNX object detection model.
- Compares components between two images.
- Matches detections using bounding-box overlap.
- Flags potentially missing components and unexpected detections.
- Provides PASS, FAIL, or REVIEW outcomes.
- Displays annotated images and a component comparison report.

## Model

- Model: ModelBench v3 ONNX
- Input size: 1280 x 1280
- Classes: Capacitor, Connector, IC
- Validation mAP50: approximately 68.95%

## Technology

- Python
- Streamlit
- ONNX Runtime
- OpenCV
- Pillow

## Run locally

Install the required dependencies, place the ONNX model at:

Models/PCB_Assembly_Intelligence_v3.onnx

Then run:

streamlit run app.py

## Important limitations

This is a proof-of-concept prototype, not a certified industrial inspection system.

- Both PCB images should show the same board design, orientation, scale, and alignment.
- Unmatched detections do not prove physical defects.
- Human verification is required before making manufacturing decisions.
- Detection performance varies by component class and image quality.

## Project status

Working local Streamlit prototype with golden-board comparison and annotated inspection results.
