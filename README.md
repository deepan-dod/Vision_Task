# Vision Task Agent

An AI-powered computer vision system that understands natural-language object placement commands, detects objects using YOLO-World, and verifies their placement inside predefined polygon regions using a live camera feed.

## Overview

Vision Task Agent combines a local Large Language Model (LLM) with open-vocabulary object detection to understand and process object placement instructions.

Users can provide commands such as:

- "Take the phone and place it on A."
- "Take the pen and place it on B."

The system interprets the command, searches for the requested object through a live camera, checks the destination region, and verifies whether the object has been placed correctly and remains stable.

**Note:** Object movement is performed manually by the user. The system detects and verifies placement; it does not physically manipulate objects.

## Features

- **Natural Language Understanding:** Uses Qwen 3 4B (`qwen3:4b`) through Ollama to interpret user placement commands.
- **Open-Vocabulary Object Detection:** Uses YOLO-World (`yolov8s-worldv2.pt`) to detect requested objects.
- **Live Camera Processing:** Captures and processes real-time video (1280×720) using OpenCV.
- **Polygon-Based Regions:** Defines placement areas such as `A` and `B` using custom polygon coordinates in `config/regions.json`.
- **Object Search Timeout:** Searches the live camera feed for up to 20 seconds; if the requested object is not found, reports that it is missing and exits.
- **Placement Verification:** Verifies that at least 3 of the 4 corners of the object's bounding box are inside the destination polygon and remain stable across 15 consecutive frames.
- **GPU/CPU Support:** Automatically selects CUDA when available or falls back to CPU.
- **Structured Results:** Prints success or failure results in JSON format.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Language Understanding | Qwen 3 4B |
| LLM Runtime | Ollama |
| Object Detection | YOLO-World |
| Computer Vision | OpenCV |
| Image Processing | NumPy |
| Deep Learning Framework | PyTorch |
| Camera Input | Laptop / USB Camera |

## Project Architecture

```text
Vision Task/
│
├── .gitignore
├── main.py
├── README.md
├── requirements.txt
│
├── camera/
│   ├── __init__.py
│   └── camera_manager.py
│
├── llm/
│   ├── __init__.py
│   ├── ollama_client.py
│   └── command_parser.py
│
├── vision/
│   ├── __init__.py
│   ├── detector.py
│   └── scene.py
│
├── agent/
│   ├── __init__.py
│   ├── verifier.py
│   └── task_manager.py
│
└── config/
    └── regions.json
```

## System Workflow

1. **User Command:** The user enters a natural-language placement instruction.
2. **Command Parsing:** Qwen 3 4B extracts `action`, `object`, and `destination` (currently only the `place` action is supported).
3. **Destination Validation:** The system verifies that the destination exists in `config/regions.json`.
4. **Object Detection:** YOLO-World searches for the requested object in the live camera feed.
5. **Object Search Timeout:** The system allows up to 20 seconds to locate the requested object. If it is not found within 20 seconds, it displays a not-found message, prints the failure JSON, and exits.
6. **Placement Detection:** The system checks whether at least 3 of the 4 corners of the requested object's bounding box are inside the destination polygon.
7. **Stability Verification:** The system checks that the object stays inside the destination for 15 consecutive frames with minimal movement (center Manhattan displacement ≤ 30 px).
8. **Task Result:** The system displays the result, closes the camera window, and prints a structured JSON response before exiting.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/deepan-dod/Vision_Task.git
cd Vision_Task
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

Ensure `git` is installed (required by the OpenAI/Ultralytics CLIP dependency), then run:

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama:

https://ollama.com/

Pull the Qwen 3 4B model:

```bash
ollama pull qwen3:4b
```

Start the Ollama server (if not already running as a background service):

```bash
ollama serve
```

The application communicates with Ollama through its local API:

```text
http://localhost:11434/api/generate
```

Keep Ollama running while executing the project.

### 5. Run the Application

Open another terminal in the project directory and execute:

```bash
python main.py
```

Enter a command when prompted:

```text
Enter command: Take the phone and place it on A.
```

Press `Q` or `ESC` in the camera window at any time to stop early.

## Polygon-Based Placement Regions

The system uses custom polygon coordinates to define placement destinations.

Configuration is maintained in:

```text
config/regions.json
```

Example:

```json
{
    "regions": {
        "A": {
            "polygon": [
                [100, 200],
                [400, 200],
                [400, 500],
                [100, 500]
            ]
        },
        "B": {
            "polygon": [
                [800, 200],
                [1100, 200],
                [1100, 500],
                [800, 500]
            ]
        }
    }
}
```

The coordinates represent polygon vertices in the camera frame.

For a camera resolution of 1280 × 720:

- X coordinates range from 0 to 1280.
- Y coordinates range from 0 to 720.

Adjust these coordinates according to the actual camera view and desired placement areas.

## Hardware Requirements

- Windows (camera capture currently uses `cv2.CAP_DSHOW`; adjust `camera/camera_manager.py` for Linux/macOS backends).
- Python 3.11 recommended.
- Laptop camera or USB camera.
- Sufficient RAM to run the local LLM (`qwen3:4b`) and object detection model (`yolov8s-worldv2.pt`).
- NVIDIA GPU recommended for faster object detection, but CPU execution is supported.

## Result Examples

### Successful Placement

```json
{
    "status": "success",
    "action": "place",
    "object": "phone",
    "destination": "A",
    "message": "Phone successfully placed in A"
}
```

### Object Not Found

```json
{
    "status": "failed",
    "reason": "object_not_found",
    "object": "phone",
    "destination": "A",
    "message": "No phone found in the camera view."
}
```

### Destination Occupied

```json
{
    "status": "failed",
    "reason": "destination_occupied",
    "object": "phone",
    "destination": "A",
    "message": "Destination A is occupied."
}
```

## License

This project is intended for educational and research purposes. Add an appropriate open-source license before distributing the project.

---

**Vision Task Agent**  
*Natural Language Understanding + Open-Vocabulary Object Detection + Computer Vision*