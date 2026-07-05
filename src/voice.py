import re
import os
import pyttsx3
from faster_whisper import WhisperModel

_WHISPER_MODEL = None

def _get_whisper_model():
    """Lazily loads the Whisper model."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Voice] Loading local faster-whisper model (tiny)...")
        # Run tiny model on CPU for efficiency and small memory footprint
        _WHISPER_MODEL = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _WHISPER_MODEL

def transcribe_audio(audio_path: str) -> str:
    """
    Transcribes a given local audio file using faster-whisper.
    """
    if not audio_path or not os.path.exists(audio_path):
        print(f"[Voice] Audio path does not exist: {audio_path}")
        return ""
        
    try:
        model = _get_whisper_model()
        segments, info = model.transcribe(audio_path, beam_size=5)
        
        # Accumulate transcribed text segments
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text)
            
        transcription = " ".join(text_parts).strip()
        print(f"[Voice] Transcription success: '{transcription}'")
        return transcription
    except Exception as e:
        print(f"[Voice] Transcription failed with error: {e}")
        return ""

def synthesize_speech(text: str, output_path: str) -> str:
    """
    Synthesizes clean text to a local audio file using pyttsx3.
    Strips out any HTML markup from the input.
    """
    if not text:
        return ""
        
    try:
        # Strip HTML markup like <b> and <br>
        clean_text = re.sub(r"<[^>]+>", " ", text)
        # Strip citation annotations like [Chunk 1] so it sounds natural
        clean_text = re.sub(r"\[Chunk\s+\d+\]", "", clean_text, flags=re.IGNORECASE)
        # Collapse spacing
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        
        # Initialize pyttsx3 engine
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)  # Moderate speaking rate
        
        # Write directly to file
        engine.save_to_file(clean_text, output_path)
        engine.runAndWait()
        
        print(f"[Voice] Successfully synthesized speech to: {output_path}")
        return output_path
    except Exception as e:
        print(f"[Voice] Speech synthesis failed: {e}")
        return ""
