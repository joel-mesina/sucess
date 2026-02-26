from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import torch
import torch.nn as nn
from torchvision import transforms, models

app = FastAPI()

# Allow frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------
# Load Model
# -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes: Real, AI

try:
    model.load_state_dict(torch.load("model.pth", map_location=device))
    print("✅ Custom trained model loaded")
except:
    print("⚠️ model.pth not found. Using base model (accuracy will be low)")

model.eval()
model.to(device)

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------
# API Endpoint
# -------------------
@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    content = await file.read()
    img = Image.open(io.BytesIO(content)).convert("RGB")

    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    ai_score = float(probs[0])  # index 1 = AI
    real_score = float(probs[1])

    if ai_score > 0.6:
        verdict = "Likely AI Generated"
    elif real_score >0.6:
        verdict = "Likely Real Image"
    else:
        verdict = "Uncertain"

    return {
        "verdict": verdict,
        "ai_confidence": round(ai_score * 100, 2),
        "real_confidence": round(real_score * 100, 2)
    }