# 🕺 AI Pose Challenge

> **Copy the pose before time runs out. Your webcam is the controller.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![React](https://img.shields.io/badge/React%2019-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)

---

## 📝 Overview

AI Pose Challenge is a small browser game that uses computer vision to score your body pose. The screen shows a pose, you have 3 seconds to copy it, and the server measures your joint angles to decide whether you passed.

---

## ✨ Features

- **Real-time body tracking** with MediaPipe Pose
- **Live score** while you hold the pose
- **Skeleton overlay** on the webcam video
- **Three poses:** Raise Hands, Siu and Jog
- **Success and fail counter** with a 3-second timer for each round

---

## 🏗️ Technical Architecture

```mermaid
flowchart LR
    CAM["Webcam"] --> CV["OpenCV frame"]
    CV --> MP["MediaPipe Pose<br/>body landmarks"]
    MP --> ANG["Joint angles"]
    ANG --> SC["Score against target pose"]
    SC --> ST["Game state"]
    MP --> SK["Skeleton overlay"]
    SK -->|"MJPEG stream"| UI["React game UI"]
    ST -->|"JSON, every 200 ms"| UI
```

### 🎯 How scoring works

1. MediaPipe finds the body landmarks in each frame.
2. The server calculates the angle at selected joints, such as shoulder, elbow and wrist.
3. Each angle scores `100 - |measured - target|`, with a minimum of 0.
4. The weighted score must reach the pose's threshold when the timer ends.

| Pose | Joints checked | Pass score |
|---|---|---|
| Raise Hands | Both elbows | 60 |
| Siu | Both shoulders | 70 |
| Jog | Left knee and left elbow | 70 |

### 🔌 API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/start_game` | Reset the score and start the camera |
| `GET` | `/video_feed` | Webcam stream with the skeleton |
| `GET` | `/game_state` | Pose, score, timer and result |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Computer vision** | MediaPipe Pose, OpenCV, NumPy |
| **Backend** | Python, Flask |
| **Frontend** | React 19, Vite |

---

## 🚀 Getting Started

**You need:** Python 3.9, Node.js 18+ and a webcam.

```bash
git clone https://github.com/FoxlyTenTen/AIPoseServer.git
cd AIPoseServer
pip install -r requirements.txt
python server.py
```

In a second terminal:

```bash
cd AI_Pose_Interface
npm install
npm run dev
```

Open http://localhost:5173, press **Start Game** and step back so your whole body is visible.

---

## 📁 Project Structure

```
AIPoseServer/
├── server.py              # Camera, pose scoring and game API
├── requirements.txt
└── AI_Pose_Interface/     # React game UI
    ├── src/App.jsx
    ├── images/            # Pose guides
    └── audio/
```

---

## 📌 Current Status

This is a prototype for one player on one computer. The camera runs on the server, so the server and browser should be on the same machine. A server endpoint for ending the game is still to be added.

---

## 👤 Author

**Mohd Adli Syukri** · [GitHub](https://github.com/FoxlyTenTen) · [LinkedIn](https://www.linkedin.com/in/adli-syukri-8a782a28a)
