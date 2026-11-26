# Speaker Diarization System

An AI-powered application that automatically identifies different speakers in audio recordings and generates structured, speaker-wise transcripts.

Built with **FastAPI, Faster-Whisper, and Pyannote.audio**, the system combines speech recognition and speaker diarization to make audio conversations easier to understand, search, and analyze.

## Features

- **Audio Upload:** Upload audio recordings for automatic processing.
- **Speech Recognition:** Convert spoken audio into text using Faster-Whisper.
- **Speaker Diarization:** Identify and distinguish multiple speakers using Pyannote.audio.
- **Speaker-wise Transcription:** Organize complete phrases and sentences under the corresponding speaker.
- **Timestamp Support:** Display the start and end times of spoken segments.
- **Audio Visualization:** Explore recordings using an interactive waveform.
- **Transcript Search:** Search for specific words and phrases.
- **Transcript Management:** View, edit, and export transcription results.
- **Speaker Analytics:** Analyze speaker participation and conversation statistics.

## Technology Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Speech Recognition | Faster-Whisper |
| Speaker Diarization | Pyannote.audio |
| Database | SQLite, SQLAlchemy |
| Frontend | HTML, CSS, JavaScript |
| Audio Visualization | WaveSurfer.js |
| Data Visualization | Chart.js |
| Audio Processing | FFmpeg |

## System Workflow

1. Upload an audio recording.
2. Preprocess the audio into the required WAV format.
3. Generate speech transcription using Faster-Whisper.
4. Detect speaker segments using Pyannote.audio.
5. Match transcription segments with detected speakers.
6. Generate a structured speaker-wise transcript.
7. Display results with timestamps and audio visualization.

## Project Structure

```text
speaker-diarization-system/
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── config.py
│       ├── models.py
│       ├── database.py
│       │
│       ├── routers/
│       │
│       └── services/
│           ├── audio.py
│           ├── transcription.py
│           ├── diarization.py
│           └── pipeline.py
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── styles.css
│   └── js/
│       ├── app.js
│       └── api.js
│
├── requirements.txt
├── .env.example
└── README.md
```

*Note: The structure above represents the intended organization; adjust it to match the actual repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/speaker-diarization-system.git

cd speaker-diarization-system
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using `.env.example` as a reference.

Configure the Hugging Face access token required for the Pyannote speaker diarization model.

```env
HF_TOKEN=your_huggingface_token
```

Ensure you have accepted the required model access conditions on Hugging Face.

### 5. Run the Application

Navigate to the backend directory:

```bash
cd backend
```

Start the FastAPI server:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Example Output

```text
Speaker 0: Hello, how are you?

Speaker 1: I'm doing fine. How about you?

Speaker 0: I'm doing great. Thank you!
```

The system groups dialogue into readable speaker-wise phrases instead of displaying every word as a separate transcript entry.

## Applications

- Meeting and conference transcription
- Interview analysis
- Online lectures and educational recordings
- Customer support call analysis
- Podcast transcription
- Multi-speaker conversation analysis

## Future Enhancements

- Real-time speaker diarization
- Improved speaker recognition accuracy
- Speaker profile management
- Multilingual transcription support
- Advanced conversation analytics
- Export transcripts into PDF and DOCX formats

## Security

- Store API tokens and credentials in environment variables.
- Do not upload `.env` files or private access tokens to GitHub.
- Exclude virtual environments, temporary audio files, and sensitive recordings from version control.

## Author

**Udhayaprabha S**



