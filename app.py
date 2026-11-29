from flask import Flask, request, jsonify, send_from_directory
import torch
import torch.nn as nn
import re
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "buhoor_bilstm.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# نفس بنية CharBiLSTM المستخدمة أثناء التدريب
class CharBiLSTM(nn.Module):
    def __init__(self, vocab, n_cls, emb=64, hid=192, layers=2, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(
            emb, hid, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=drop
        )
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hid * 4, n_cls)

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(
            h, batch_first=True, total_length=x.size(1)
        )
        mask = (x != 0).unsqueeze(-1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask, -1e9).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=-1)))

# مطابق تماماً لدالة clean_verse في دفتر التدريب
_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_JOIN = re.compile(r"\u0640\s+\u0640")
_NONAR_STRIP = re.compile(r"[^\u0621-\u064A\s]")
_NORM = str.maketrans({
    "\u0671": "\u0627", "\u06CC": "\u064A",
    "\u06A9": "\u0643", "\u06D5": "\u0647"
})

def clean_verse(text):
    text = str(text).translate(_NORM)
    text = _TATWEEL_JOIN.sub("", text).replace("\u0640", "")
    text = _DIAC.sub("", text)
    text = _NONAR_STRIP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "لم يتم العثور على buhoor_bilstm.pt. ضعه بجانب app.py."
        )
    try:
        bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except TypeError:  # توافق مع إصدارات PyTorch الأقدم
        bundle = torch.load(MODEL_PATH, map_location="cpu")
    required = {"model_state", "char2id", "AR", "CHAR_MAX", "NUM_LABELS"}
    missing = required.difference(bundle.keys())
    if missing:
        raise ValueError("مفاتيح ملف النموذج غير مكتملة: " + ", ".join(sorted(missing)))
    model = CharBiLSTM(len(bundle["char2id"]) + 2, bundle["NUM_LABELS"])
    model.load_state_dict(bundle["model_state"], strict=True)
    model.to(DEVICE).eval()
    return model, bundle["char2id"], bundle["AR"], int(bundle["CHAR_MAX"])

model, char2id, labels_ar, CHAR_MAX = load_bundle()
app = Flask(__name__, static_folder=BASE_DIR)

def predict(text):
    cleaned = clean_verse(text)
    if not cleaned:
        raise ValueError("لم يتبق نص عربي صالح للتحليل بعد تنظيف البيت.")
    seq = [char2id.get(ch, 1) for ch in cleaned[:CHAR_MAX]] or [1]
    x = torch.tensor([seq], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x).float(), dim=-1)[0].cpu().tolist()
    ranked = sorted(
        [{"name": labels_ar[i], "score": float(probs[i])} for i in range(len(labels_ar))],
        key=lambda item: item["score"], reverse=True
    )[:5]
    return {
        "cleaned_text": cleaned,
        "winner": ranked[0]["name"],
        "top5": [
            {"name": item["name"], "probability": round(item["score"] * 100, 2)}
            for item in ranked
        ]
    }

@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "أدخل البيت الشعري أولاً."}), 400
    verse = data.get("verse", "")
    if not isinstance(verse, str) or not verse.strip():
        return jsonify({"error": "أدخل البيت الشعري أولاً."}), 400
    if len(verse) > 300:
        return jsonify({"error": "الحد الأقصى لطول النص هو 300 حرف."}), 400
    try:
        return jsonify(predict(verse))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "حدث خطأ أثناء التحليل. راجع نافذة تشغيل التطبيق."}), 500

if __name__ == "__main__":
    print(f"BUHOOR running on {DEVICE}. Open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
