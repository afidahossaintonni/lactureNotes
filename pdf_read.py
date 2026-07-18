import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import fitz
import torch
from PIL import Image
MODEL_PATH = "zai-org/GLM-OCR"
processor = None
model = None
def load_model():
    global processor, model
    if processor is not None:
        return processor, model
    from transformers import AutoProcessor, AutoModelForImageTextToText
    print("Loading GLM-OCR...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    if torch.cuda.is_available():
        dtype = torch.bfloat16
        device_map = {"": "cuda:0"}
    else:
        dtype = "auto"
        device_map = "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH,
        dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    print("GLM-OCR ready.")
    return processor, model
def warmup():
    load_model()
def ocr_image(image):
    p, m = load_model()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": "Text Recognition:"},
        ],
    }]
    inputs = p.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(m.device)
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        out_ids = m.generate(**inputs, max_new_tokens=1024)
    start = inputs["input_ids"].shape[1]
    text = p.decode(out_ids[0][start:], skip_special_tokens=True)
    return text.strip()
def extract_from_pdf(pdf_path, dpi=200):
    print("Processing PDF: " + pdf_path)
    doc = fitz.open(pdf_path)
    results = {}
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text("text").strip()
        if not text:
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = ocr_image(img)
        results[i + 1] = text
        print("  Page " + str(i + 1) + " done")
    doc.close()
    return results
