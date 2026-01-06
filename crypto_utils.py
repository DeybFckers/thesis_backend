import os
import numpy as np
import hashlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY = b'\x02' * 32

def get_cancel_key(user_id: str) -> int:
    """Generate a unique cancelable key for each user"""
    hash_bytes = hashlib.sha256(user_id.encode()).digest()
    # Convert first 4 bytes to integer
    return int.from_bytes(hash_bytes[:4], byteorder='big')

def aes_encrypt(data: bytes, aad: bytes):
    nonce = os.urandom(12)
    aesgcm = AESGCM(KEY)
    ciphertext = aesgcm.encrypt(nonce, data, aad)
    return nonce + ciphertext

def aes_decrypt(blob: bytes, aad: bytes):
    nonce, ciphertext = blob[:12], blob[12:]
    aesgcm = AESGCM(KEY)
    plaintext = aesgcm.decrypt(nonce, ciphertext, aad)
    return plaintext

def cancelable_transform(embedding: np.ndarray, user_id: str):
    """Apply user-specific cancelable transformation"""
    # Ensure input is float32
    embedding = embedding.astype(np.float32)
    
    # Use user-specific seed
    cancel_key = get_cancel_key(user_id)
    np.random.seed(cancel_key)
    
    G = np.random.randn(len(embedding), len(embedding))
    Q, _ = np.linalg.qr(G)
    z = Q @ embedding
    result = z / (np.linalg.norm(z) + 1e-12)
    
    # Force output to float32
    return result.astype(np.float32)