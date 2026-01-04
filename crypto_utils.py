import os
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY = b'\x02' * 32
CANCEL_KEY = 12345

def aes_encrypt(data: bytes, aad: bytes):
    nonce = os.urandom(12)
    aesgcm = AESGCM(KEY)
    ciphertext = aesgcm.encrypt(nonce, data, aad)
    return nonce + ciphertext

def aes_decrypt(blob: bytes, aad: bytes):
    nonce, ciphertext = blob[:12], blob[12:]
    aesgcm = AESGCM(KEY)
    plaintext = aesgcm.decrypt(nonce, ciphertext, aad)
    print(f"[DECRYPT] Decrypted {len(plaintext)} bytes")
    return plaintext

def cancelable_transform(embedding: np.ndarray):
    # Ensure input is float32
    embedding = embedding.astype(np.float32)
    
    np.random.seed(CANCEL_KEY)
    G = np.random.randn(len(embedding), len(embedding))
    Q, _ = np.linalg.qr(G)
    z = Q @ embedding
    result = z / (np.linalg.norm(z) + 1e-12)
    
    # Force output to float32
    return result.astype(np.float32)