#main.py
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import numpy as np

from database import engine
from models import FaceTemplate, Base
from deps import get_db
from crypto_utils import aes_encrypt, aes_decrypt, cancelable_transform
from face_utils import decode_image, extract_embedding

Base.metadata.create_all(bind=engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def build_aad(user_id: str):
    return f"user:{user_id}|pipeline:B".encode()

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

@app.get("/")
def root():
    return {"message": "Face recognition backend is running!"}

@app.get("/users")
def list_users(db: Session = Depends(get_db)):
    users = db.query(FaceTemplate).all()
    return [{"user_id": u.user_id, "template_size": len(u.encrypted_template)} for u in users]

@app.post("/enroll")
async def enroll(
    user_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    image = decode_image(await file.read())
    emb = extract_embedding(image)
    print(f"[ENROLL] Raw embedding shape: {emb.shape}")  # Debug
    
    cancelable = cancelable_transform(emb)
    print(f"[ENROLL] Cancelable shape: {cancelable.shape}")  # Debug

    aad = build_aad(user_id)
    encrypted = aes_encrypt(cancelable.tobytes(), aad)
    print(f"[ENROLL] Encrypted bytes: {len(encrypted)}")  # Debug

    record = FaceTemplate(
        user_id=user_id,
        encrypted_template=encrypted
    )
    db.merge(record)
    db.commit()

    return {"message": "Enrollment successful", "embedding_dim": len(cancelable)}

@app.post("/verify")
async def verify(
    user_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    record = db.query(FaceTemplate).filter_by(user_id=user_id).first()
    if not record:
        raise HTTPException(404, "User not enrolled")

    aad = build_aad(user_id)
    decrypted_bytes = aes_decrypt(record.encrypted_template, aad)
    
    print(f"[VERIFY] Encrypted blob size: {len(record.encrypted_template)}")
    print(f"[VERIFY] Decrypted bytes: {len(decrypted_bytes)}")
    
    # Convert to float32 array
    stored = np.frombuffer(decrypted_bytes, dtype=np.float32)
    print(f"[VERIFY] Stored shape: {stored.shape}")  # Should be (512,)
    
    # Safety check
    if stored.shape[0] != 512:
        raise HTTPException(500, f"Template corruption: expected 512 dims, got {stored.shape[0]}")

    image = decode_image(await file.read())
    emb = extract_embedding(image)
    print(f"[VERIFY] Raw embedding shape: {emb.shape}")
    
    cancelable = cancelable_transform(emb)
    print(f"[VERIFY] Cancelable shape: {cancelable.shape}")

    score = cosine_similarity(cancelable, stored)

    return {
        "similarity": score,
        "match": score >= 0.85
    }
