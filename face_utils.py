import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1, MTCNN

model = InceptionResnetV1(pretrained='vggface2').eval()
mtcnn = MTCNN(keep_all=False, device='cpu')  # Face detector

def decode_image(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def extract_embedding(img_rgb):
    # Detect face first
    face = mtcnn(Image.fromarray(img_rgb))
    
    if face is None:
        raise ValueError("No face detected in image")
    
    # face is already 160x160 tensor, normalized
    with torch.no_grad():
        emb = model(face.unsqueeze(0))
    
    return emb.squeeze().numpy().astype(np.float32)