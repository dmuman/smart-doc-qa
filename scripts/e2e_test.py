import asyncio
import sys
import time

import httpx

BASE_URL = "http://localhost:8000/api/v1"
TEST_PDF_PATH = "scripts/legacy/transformers.pdf" 

async def run_test():
    print("=== Starting E2E Test ===")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        print(f"\n[1] Uploading {TEST_PDF_PATH}...")
        start_time = time.time()
        
        try:
            with open(TEST_PDF_PATH, "rb") as f: # noqa: ASYNC230
                files = {"file": ("transformers.pdf", f, "application/pdf")}
                data = {"telegram_id": "test_user_123"}
                response = await client.post(f"{BASE_URL}/upload", files=files, data=data)
            
            response.raise_for_status()
            resp_data = response.json()
            print(f"Upload Status: {resp_data['status'].upper()}! Chunks: {resp_data['chunks_processed']}")
            print(f"Message: {resp_data['message']}")
            print(f"Time: {time.time() - start_time:.2f}s")
            
        except FileNotFoundError:
            print(f"Error: Could not find {TEST_PDF_PATH}")
            sys.exit(1)
        except Exception as e: # noqa: BLE001
            print(f"Upload Failed: {e}")
            sys.exit(1)

        question = "What is the architecture of transformers?"
        print(f"\n[2] Asking RAG: '{question}'...")
        start_time = time.time()
        
        try:
            payload = {
                "telegram_id": "test_user_123",
                "question": question,
                "model": "qwen3.5:4b"
            }
            response = await client.post(f"{BASE_URL}/ask", json=payload)
            
            response.raise_for_status()
            answer_data = response.json()
            
            print(f"RAG Answer received (Model: {answer_data['model_used']}):\n")
            print("-" * 50)
            print(answer_data['answer'])
            print("-" * 50)
            print(f"Time: {time.time() - start_time:.2f}s")
            
        except Exception as e: # noqa: BLE001
            print(f"Ask Failed: {e}")

if __name__ == "__main__":
    asyncio.run(run_test())