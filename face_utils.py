#face_utils
import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1

model = InceptionResnetV1(pretrained='vggface2').eval()

def decode_image(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def extract_embedding(img_rgb):
    img = Image.fromarray(img_rgb).resize((160, 160))
    tensor = torch.tensor(np.array(img)).permute(2, 0, 1).float().unsqueeze(0)
    with torch.no_grad():
        emb = model(tensor)
    return emb.squeeze().numpy().astype(np.float32)
