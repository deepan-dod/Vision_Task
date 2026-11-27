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

- **Natural Language Understanding:** Uses Qwen 3 4B through Ollama to interpret user commands.
- **Open-Vocabulary Object Detection:** Uses YOLO-World to detect requested objects.
- **Live Camera Processing:** Captures and processes real-time video using OpenCV.
- **Polygon-Based Regions:** Defines placement areas such as A and B using custom polygon coordinates.
- **Object Search:** Provides up to 20 seconds to locate the requested object.
- **Destination Occupancy Detection:** Checks whether another detected object occupies the destination.
- **Placement Verification:** Verifies that the requested object is inside the destination polygon and remains stable across multiple frames.
- **GPU/CPU Support:** Automatically selects CUDA when available or falls back to CPU.
- **Structured Results:** Returns success or failure information in JSON format.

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
Vision_Task/
│
├── main.py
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
2. **Command Parsing:** Qwen 3 4B extracts the action, object, and destination.
3. **Object Detection:** YOLO-World searches for the requested object using the live camera.
4. **Object Search Timeout:** The system allows up to 20 seconds to find the requested object.
5. **Destination Validation:** The system checks whether another detected object occupies the target polygon.
6. **Placement Detection:** The system checks whether the requested object's bottom-center point enters the destination polygon.
7. **Stability Verification:** The system checks the object's position across multiple frames.
8. **Task Result:** The system returns a structured success or failure response.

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

Start the model:

```bash
ollama run qwen3:4b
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
Enter your task: Take the phone and place it on A.
```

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
        "A": [
            [200, 300],
            [500, 300],
            [500, 600],
            [200, 600]
        ],
        "B": [
            [700, 300],
            [1000, 300],
            [1000, 600],
            [700, 600]
        ]
    }
}
```

The coordinates represent polygon vertices in the camera frame.

For a camera resolution of 1280 × 720:

- X coordinates range from 0 to 1280.
- Y coordinates range from 0 to 720.

Adjust these coordinates according to the actual camera view and desired placement areas.

## Hardware Requirements

- Windows, Linux, or another supported Python environment.
- Python 3.11 recommended.
- Laptop camera or USB camera.
- Sufficient RAM to run the local LLM and object detection model.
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