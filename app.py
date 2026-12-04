import streamlit as st
import cv2
import traceback
import subprocess
import tempfile
import os
import re
import wave
import numpy as np
import shutil
from faster_whisper import WhisperModel

st.set_page_config(
    page_title="AI Classroom Quality Evaluator",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Classroom Quality Evaluator")
st.caption("Evidence-based assessment of online teaching sessions")

# ---------------- CONFIGURATION ----------------

st.sidebar.header("Assessment settings")
model_size = st.sidebar.selectbox(
    "Speech recognition model",
    ["base", "small", "tiny"],
    index=2
)

st.sidebar.info(
    "Recordings are processed. "
    "No external API is used."
)

# ---------------- AUDIO EXTRACTION ----------------


def extract_audio(video_path, audio_path):
    command = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        audio_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Audio extraction failed. Check FFmpeg installation.")

    return audio_path


# ---------------- TRANSCRIPTION ----------------

@st.cache_resource
def load_whisper(model_name):
    return WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8"
    )



def transcribe_audio(audio_path, model_name):
    model = load_whisper(model_name)

    transcript = []
    timestamps = []

    with wave.open(audio_path, "rb") as audio:
        sample_rate = audio.getframerate()
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()

        chunk_size = sample_rate * 10
        offset = 0

        with tempfile.TemporaryDirectory() as temp_dir:
            chunk_number = 0

            while True:
                frames = audio.readframes(chunk_size)

                if not frames:
                    break

                chunk_path = os.path.join(
                    temp_dir, f"chunk_{chunk_number}.wav"
                )

                with wave.open(chunk_path, "wb") as chunk_file:
                    chunk_file.setnchannels(channels)
                    chunk_file.setsampwidth(sample_width)
                    chunk_file.setframerate(sample_rate)
                    chunk_file.writeframes(frames)

                segments, info = model.transcribe(
                    chunk_path,
                    beam_size=1,
                    best_of=1,
                    vad_filter=True,
                    condition_on_previous_text=False
                )

                chunk_transcript = []

                for segment in segments:
                    text = segment.text.strip()

                    if text:
                        chunk_transcript.append(text)
                        transcript.append(text)

                        timestamps.append({
                            "start": round(offset + segment.start, 1),
                            "end": round(offset + segment.end, 1),
                            "text": text
                        })

                offset += len(frames) / (
                    sample_rate * channels * sample_width
                )

                chunk_number += 1

    return " ".join(transcript), timestamps

transcript, timestamps = transcribe_audio(
    audio_path,
    model_size
)


# ---------------- AUDIO METRICS ----------------


def get_audio_metrics(audio_path):
    with wave.open(audio_path, "rb") as audio:
        sample_rate = audio.getframerate()
        total_frames = audio.getnframes()

        duration = total_frames / sample_rate if sample_rate else 0

        # Process audio in small chunks to reduce RAM usage
        chunk_size = 16000 * 10  # 10 seconds
        sum_squares = 0.0
        total_samples = 0

        while True:
            frames = audio.readframes(chunk_size)
            if not frames:
                break

            samples = np.frombuffer(frames, dtype=np.int16)
            chunk = samples.astype(np.float32)

            sum_squares += float(np.sum(chunk * chunk, dtype=np.float64))
            total_samples += len(chunk)

    if total_samples == 0:
        return {"duration": 0, "volume": 0}

    rms = np.sqrt(sum_squares / total_samples)

    return {
        "duration": round(duration, 2),
        "volume": round(float(rms), 2)
    }


# ---------------- VIDEO ANALYSIS ----------------

def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = total_frames / fps if fps > 0 else 0

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    sampled_frames = 0
    frames_with_face = 0
    brightness_values = []

    interval = max(int(fps * 15), 1)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES,
                sampled_frames * interval)

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(30, 30)
        )

        if len(faces) > 0:
            frames_with_face += 1

        brightness_values.append(float(np.mean(gray)))

        sampled_frames += 1

    cap.release()

    face_percentage = (
        frames_with_face / sampled_frames * 100
        if sampled_frames else 0
    )

    avg_brightness = (
        np.mean(brightness_values)
        if brightness_values else 0
    )

    return {
        "duration": round(duration / 60, 2),
        "sampled_frames": sampled_frames,
        "face_visibility": round(face_percentage, 1),
        "brightness": round(float(avg_brightness), 1)
    }


# ---------------- EVIDENCE EXTRACTION ----------------

def count_matches(patterns, text):
    return sum(
        len(re.findall(pattern, text, re.IGNORECASE))
        for pattern in patterns
    )


def assess_transcript(transcript):

    text = transcript.lower()

    evidence = {}

    evidence["rapport"] = count_matches([
        r"\bhello\b",
        r"\bwelcome\b",
        r"\bhow are you\b",
        r"\bgood morning\b",
        r"\bgood afternoon\b",
        r"\bhow was your day\b",
        r"\bnice to see you\b"
    ], text)

    evidence["interaction"] = count_matches([
        r"\bwhat do you think\b",
        r"\bcan you tell me\b",
        r"\bcan you answer\b",
        r"\byour turn\b",
        r"\btell me\b",
        r"\bwho can answer\b",
        r"\banyone\b",
        r"\bcan you explain\b"
    ], text)

    evidence["questions"] = (
        text.count("?")
    )

    evidence["homework"] = count_matches([
        r"\bhomework\b",
        r"\bhome work\b",
        r"\bpractice at home\b",
        r"\bassignment\b",
        r"\bcomplete this\b"
    ], text)

    evidence["conclusion"] = count_matches([
        r"\bthank you\b",
        r"\bgoodbye\b",
        r"\bsee you\b",
        r"\bsee you next class\b",
        r"\bbye\b",
        r"\bthat's all\b"
    ], text)

    evidence["energy_language"] = count_matches([
        r"\bexcellent\b",
        r"\bvery good\b",
        r"\bwell done\b",
        r"\bamazing\b",
        r"\bgreat job\b",
        r"\bawesome\b"
    ], text)

    evidence["word_count"] = len(text.split())

    return evidence


# ---------------- QUALITY SCORING ----------------

def calculate_scores(evidence, video):

    # These are heuristic indicators, not trained model predictions.

    rapport = min(100, evidence["rapport"] * 20)

    interaction = min(
        100,
        evidence["interaction"] * 15 +
        min(evidence["questions"], 5) * 8
    )

    communication = min(
        100,
        evidence["energy_language"] * 15 +
        (20 if evidence["word_count"] > 100 else 0)
    )

    visual = min(
        100,
        video["face_visibility"] * 0.8 +
        (20 if video["brightness"] >= 60 else 0)
    )

    homework = min(100, evidence["homework"] * 50)

    structure = min(100, evidence["conclusion"] * 40 +
                    (30 if evidence["rapport"] > 0 else 0))

    scores = {
        "Rapport building": rapport,
        "Interaction evidence": interaction,
        "Communication indicators": communication,
        "Visual setup": visual,
        "Homework": homework,
        "Class structure": structure
    }

    weights = {
        "Rapport building": 20,
        "Interaction evidence": 25,
        "Communication indicators": 15,
        "Visual setup": 15,
        "Homework": 10,
        "Class structure": 15
    }

    overall = sum(
        scores[key] * weights[key] / 100
        for key in scores
    )

    if overall >= 80:
        quality = "Excellent"
    elif overall >= 65:
        quality = "Good"
    elif overall >= 45:
        quality = "Average"
    else:
        quality = "Poor"

    return scores, round(overall, 1), quality


# ---------------- OBSERVATIONS ----------------

def generate_observations(evidence, video):

    strengths = []
    improvements = []

    if evidence["rapport"] >= 2:
        strengths.append(
            "Transcript contains multiple rapport-building expressions."
        )
    else:
        improvements.append(
            "Limited evidence of introductory or rapport-building expressions."
        )

    if evidence["interaction"] >= 3:
        strengths.append(
            "Multiple question-based interaction prompts were identified."
        )
    else:
        improvements.append(
            "More opportunities for individual questions and participation could be encouraged."
        )

    if evidence["homework"] > 0:
        strengths.append(
            "Homework or practice instructions were identified in the transcript."
        )
    else:
        improvements.append(
            "No explicit homework instructions were detected."
        )

    if evidence["conclusion"] > 0:
        strengths.append(
            "Closing expressions were detected."
        )
    else:
        improvements.append(
            "No clear closing expression was detected."
        )

    if video["face_visibility"] >= 80:
        strengths.append(
            "Teacher face was detected in most sampled frames."
        )
    elif video["face_visibility"] < 40:
        improvements.append(
            "Teacher face was not detected consistently in sampled frames."
        )

    if video["brightness"] < 60:
        improvements.append(
            "Sampled video frames have relatively low brightness."
        )

    return strengths, improvements


# ---------------- USER INTERFACE ----------------

uploaded_file = st.file_uploader(
    "Upload classroom recording",
    type=["mp4", "mov", "avi", "mkv"],
    max_upload_size=1000
)

if uploaded_file:

    st.video(uploaded_file)

    if st.button("Analyze Classroom", type="primary"):

        with tempfile.TemporaryDirectory() as temp_dir:

            video_path = os.path.join(
                temp_dir,
                "input_video.mp4"
            )

            audio_path = os.path.join(
                temp_dir,
                "audio.wav"
            )

            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:

                with st.spinner("Extracting audio..."):
                    extract_audio(video_path, audio_path)

                with st.spinner("Transcribing class..."):
                    transcript, timestamps = transcribe_audio(
                        audio_path,
                        model_size
                    )

                with st.spinner("Analyzing audio and video..."):
                    audio_metrics = get_audio_metrics(audio_path)
                    video_metrics = analyze_video(video_path)

                evidence = assess_transcript(transcript)

                scores, overall, quality = calculate_scores(
                    evidence,
                    video_metrics
                )

                strengths, improvements = generate_observations(
                    evidence,
                    video_metrics
                )

                st.divider()
                st.header("Class Quality Assessment")

                col1, col2 = st.columns(2)

                col1.metric("Overall Score", f"{overall}/100")
                col2.metric("Quality Classification", quality)

                st.subheader("Dimension-wise Assessment")

                for name, score in scores.items():
                    st.write(f"**{name}: {score:.0f}/100**")
                    st.progress(int(score))

                st.subheader("Positive Observations")

                if strengths:
                    for item in strengths:
                        st.success(item)
                else:
                    st.info("No strong positive evidence detected.")

                st.subheader("Areas for Improvement")

                if improvements:
                    for item in improvements:
                        st.warning(item)
                else:
                    st.write("No specific improvement indicators detected.")

                st.subheader("Technical Quality Indicators")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Teacher face detected",
                    f"{video_metrics['face_visibility']}%"
                )

                c2.metric(
                    "Average brightness",
                    video_metrics["brightness"]
                )

                c3.metric(
                    "Audio duration",
                    f"{audio_metrics['duration']/60:.1f} min"
                )

                st.subheader("Transcript")

                st.text_area(
                    "Recognized class conversation",
                    transcript,
                    height=250
                )

                with st.expander("Timestamped transcript"):
                    for segment in timestamps:
                        st.write(
                            f"[{segment['start']}s] {segment['text']}"
                        )

                st.info(
                    "This prototype uses heuristic evidence extraction. "
                    "It cannot reliably determine pleasantness, actual "
                    "one-to-one participation, student engagement, or "
                    "whether the official 8x8 background is present. "
                    "These require additional visual/contextual validation. "
                    "The quality label is a preliminary assessment, "
                    "not a validated teacher-performance rating."
                )

            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
                st.code(traceback.format_exc())
