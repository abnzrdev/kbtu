"""Diarization → ASR per uninterrupted turn → speaker-grouped candidate events."""

from pathlib import Path
from time import perf_counter
from typing import Callable

from faster_whisper.audio import decode_audio

from src.asr import get_model, transcribe
from src.diarization import MODEL as DIARIZATION_MODEL, diarize
from src.events import detect_events
from src.language import detect_switches, tag_words
from src.runtime import baseline_model, compute_type, inference_device

KAZAKH_MODEL = str(Path(__file__).resolve().parents[1] / "models/kazakh-whisper-large-v3-turbo-ct2")


def analyze_conversation(
    audio_path: str | Path, *, language: str | None = None,
    model_mode: str = "auto", pause_threshold: float = 0.7,
    diarization_enabled: bool = True, progress: Callable[[str], None] | None = None,
    num_speakers: int | None = None,
) -> dict:
    """Analyze without counting another speaker's speech as a learner pause."""
    if language not in (None, "en", "kk") or model_mode not in ("auto", "turbo", "kazakh"):
        raise ValueError("Invalid language or ASR model selection.")
    if num_speakers is not None and (type(num_speakers) is not int or not 1 <= num_speakers <= 10):
        raise ValueError("Participant count must be an integer from 1 to 10.")
    path = Path(audio_path)
    if not path.is_file():
        raise ValueError("Audio file is missing. Upload or record it again.")
    started = perf_counter()
    report = progress or (lambda message: None)
    report("Decoding audio...")
    samples = decode_audio(str(path), sampling_rate=16000)
    if not samples.size:
        raise ValueError("Audio contains no samples.")
    duration = len(samples) / 16000
    report("Finding up to 10 speakers..." if diarization_enabled else "Single speaker mode...")
    turns = diarize(samples, num_speakers=num_speakers) if diarization_enabled else [{"speaker": "Speaker A", "start": 0.0, "end": duration}]
    speakers = {}
    words, segments, events = [], [], []
    for index, turn in enumerate(turns):
        report(f"Transcribing turn {index + 1}/{len(turns)} — {turn['speaker']}...")
        start = max(0, round(turn["start"] * 16000))
        stop = min(len(samples), round(turn["end"] * 16000))
        if stop <= start:
            continue
        clip = samples[start:stop]
        selected_language, detected_language, probability = language, None, None
        if language is None and model_mode == "auto":
            detected_language, probability, _ = get_model("turbo").detect_language(audio=clip)
            selected_language = detected_language if detected_language in ("en", "kk") else None
        use_kazakh = model_mode == "kazakh" or (model_mode == "auto" and selected_language == "kk")
        model = KAZAKH_MODEL if use_kazakh else "turbo"
        if use_kazakh and not (Path(model) / "model.bin").is_file():
            raise RuntimeError("Kazakh model is not prepared. Run `.venv/bin/python scripts/prepare_models.py`.")
        result = transcribe(clip, language=selected_language, model_name=model, vad_filter=True,
                            condition_on_previous_text=False, hallucination_silence_threshold=1.0)
        offset = start / 16000
        turn_words = []
        for segment in result["segments"]:
            shifted_words = [{**word, "start": word["start"] + offset if word["start"] is not None else None,
                              "end": word["end"] + offset if word["end"] is not None else None,
                              "speaker": turn["speaker"], "turn": index}
                             for word in segment["words"]]
            shifted_words = tag_words(shifted_words)
            turn_words.extend(shifted_words)
            segments.append({**segment, "id": len(segments), "start": segment["start"] + offset,
                             "end": segment["end"] + offset, "speaker": turn["speaker"],
                             "turn": index, "model": model, "words": shifted_words})
        turn_events = detect_events(turn_words, pause_threshold)
        for event in turn_events:
            event.update(speaker=turn["speaker"], turn=index)
        group = speakers.setdefault(turn["speaker"], {"transcript": "", "words": [], "events": [], "turns": []})
        group["transcript"] = (group["transcript"] + " " + result["transcript"]).strip()
        group["words"].extend(turn_words)
        group["events"].extend(turn_events)
        group["turns"].append({**turn, "language": result["language"], "model": model,
                               "language_probability": probability if detected_language else result["language_probability"],
                               "language_mode": "detected" if language is None else "forced"})
        words.extend(turn_words)
        events.extend(turn_events)
    for speaker, group in speakers.items():
        switches = [{**event, "speaker": speaker} for event in detect_switches(group["words"])]
        group["events"].extend(switches)
        group["events"].sort(key=lambda event: event["start"] if event["start"] is not None else float("inf"))
        events.extend(switches)
    events.sort(key=lambda event: event["start"] if event["start"] is not None else float("inf"))
    bottlenecks = []
    for event in events:
        evidence = event.get("next_word") or event.get("word")
        bottlenecks.append({"speaker": event["speaker"], "word": evidence,
                            "time": event["start"], "reason": event["type"]})
    return {"audio": {"duration": duration}, "transcript": " ".join(segment["text"].strip() for segment in segments),
            "speakers": speakers, "segments": segments, "words": words, "events": events,
            "bottleneck_words": bottlenecks, "processing_seconds": perf_counter() - started,
            "settings": {"model_mode": model_mode, "kazakh_model": KAZAKH_MODEL,
                         "device": inference_device(), "compute_type": compute_type(),
                         "baseline_model": baseline_model(), "language": language,
                         "diarization": DIARIZATION_MODEL if diarization_enabled else None,
                         "num_speakers": len(speakers), "requested_speakers": num_speakers,
                         "max_speakers": 10 if diarization_enabled else 1,
                         "word_timestamps": True, "vad_filter": True,
                         "beam_size": 1 if inference_device() == "cpu" else 5,
                         "condition_on_previous_text": False, "hallucination_silence_threshold": 1.0,
                         "pause_threshold_seconds": pause_threshold,
                         "language_detector": "lingua en/kk/ru; confidence >=0.8; adjacent token candidates"}}
