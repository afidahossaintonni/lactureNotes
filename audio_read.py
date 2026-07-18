import os
from pathlib import Path
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from faster_whisper import WhisperModel
model = None
def load_model():
    global model
    if model is None:
        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "int8_float16"
        else:
            device = "cpu"
            compute_type = "int8"
        model = WhisperModel("distil-large-v3", device=device, compute_type=compute_type)
    return model
def warmup():
    load_model()
    print("Whisper ready.")
def unload_model():
    global model
    if model is not None:
        del model
        model = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
def transcribe_audio(input_path):
    if not Path(input_path).exists():
        raise FileNotFoundError("Audio file not found: " + input_path)
    m = load_model()
    segments, info = m.transcribe(
        input_path,
        language="en",
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    text = ""
    for s in segments:
        if s.text:
            text += s.text.strip() + " "
    return text.strip()
