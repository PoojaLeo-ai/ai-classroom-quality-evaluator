# AI Classroom Quality Evaluator

## 1. Project Overview

The AI Classroom Quality Evaluator is a Python-based application designed to assess the quality of online teaching sessions using audio and video analysis.

The application analyzes classroom recordings and generates a preliminary quality classification — **Poor, Average, Good, or Excellent** — along with positive observations and areas for improvement.

The goal is to support consistent, evidence-based evaluation and help educators identify opportunities to improve their online teaching experience.

## 2. Key Features

- **Video Upload:** Upload classroom recordings in MP4, MOV, AVI, or MKV format.
- **Speech-to-Text:** Uses Faster-Whisper to extract spoken content from recordings.
- **Rapport Analysis:** Identifies introductory expressions and rapport-building indicators.
- **Interaction Analysis:** Detects question-based interaction prompts in the transcript.
- **Homework Detection:** Identifies homework and practice-related instructions.
- **Class Structure:** Checks for introductory and closing expressions.
- **Visual Analysis:** Uses OpenCV to detect faces in sampled video frames and calculate average brightness.
- **Quality Classification:** Generates a preliminary classification: Poor, Average, Good, or Excellent.
- **Actionable Feedback:** Presents positive observations and areas requiring improvement.
- **Transcript Review:** Displays the recognized transcript with timestamps.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Speech Recognition | Faster-Whisper |
| Video Processing | OpenCV |
| Audio Processing | FFmpeg, NumPy, Python Wave |
| Assessment Logic | Rule-based heuristic scoring |

## 4. Application Workflow

1. The user uploads an online classroom recording.
2. FFmpeg extracts the audio from the video.
3. Faster-Whisper converts the audio into text.
4. The transcript is analyzed for rapport, interaction, homework, positive communication expressions, and class conclusion indicators.
5. OpenCV analyzes sampled video frames for face detection and brightness.
6. The application calculates dimension-wise heuristic scores.
7. A preliminary overall score and quality category are generated.
8. The application displays observations, improvement suggestions, technical indicators, and the transcript.

## 5. Assessment Dimensions

The application considers the following dimensions:

| Dimension | Assessment Indicators | Weight |
|---|---|---:|
| Rapport Building | Greetings and introductory expressions | 20% |
| Interaction Evidence | Questions and participation prompts | 25% |
| Communication Indicators | Positive and encouraging expressions | 15% |
| Visual Setup | Face detection and brightness indicators | 15% |
| Homework | Homework and practice instructions | 10% |
| Class Structure | Introduction and closing indicators | 15% |

### Quality Classification

- **Excellent:** Overall score of 80 or above.
- **Good:** Overall score of 65–79.9.
- **Average:** Overall score of 45–64.9.
- **Poor:** Overall score below 45.

These thresholds and weights are prototype heuristics, not results from a trained or validated classification model.

## 6. Installation and Execution

### Prerequisites

- Python 3.10 or later
- FFmpeg installed and accessible through the system PATH
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
cd classroom-ai-evaluator
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 7. Project Structure

```text
classroom-ai-evaluator/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Privacy and Data Handling

The prototype is designed for local processing. It does not use an external LLM API or send uploaded recordings to an external AI service.

Recordings are temporarily stored during analysis and processed locally. Temporary processing files are cleaned up after execution.

Recordings containing children must not be uploaded to public repositories or exposed through publicly accessible hosting. Any hosted deployment or external processing must first comply with the challenge organizer's data-handling and consent requirements.

## 9. Limitations and Future Enhancements

The current implementation uses rule-based indicators and computer vision rather than a trained classroom-quality classification model.

Some aspects of teaching quality require deeper contextual understanding and cannot be reliably established using the current indicators alone.

Future enhancements include:

- Context-aware LLM-based transcript evaluation.
- More accurate individual student participation analysis.
- Verification of the official classroom background.
- Better assessment of teacher engagement, clarity, and communication.
- Validation against human evaluator ratings.
- Improved scoring calibration using the provided sample recordings.
- Secure deployment with appropriate access controls.

## 10. Conclusion

The AI Classroom Quality Evaluator provides an initial automated approach to online classroom assessment by combining speech recognition, transcript-based evidence extraction, video analysis, and explainable heuristic scoring.

It aims to make classroom feedback more structured, transparent, and actionable while highlighting areas where further contextual analysis and validation are required.