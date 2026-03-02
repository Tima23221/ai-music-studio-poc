import os
import asyncio
import httpx
import jwt
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from jwt import PyJWKClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY")
RUNPOD_ENDPOINT_ID = os.getenv("RUNPOD_ENDPOINT_ID")
CLERK_ISSUER_URL = os.getenv("CLERK_ISSUER_URL")

# Initialize FastAPI app
app = FastAPI(title="AI Music Generation API", version="1.0.0")

# Security scheme for Bearer token
security = HTTPBearer()

# Request and Response models
class GenerateRequest(BaseModel):
    prompt: str
    duration: int = 15

class GenerateResponse(BaseModel):
    audio_base64: str
    status: str

async def verify_clerk_token(
        credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """
    Validates the Bearer token against Clerk's JWKS.
    """
    token = credentials.credentials
    if not CLERK_ISSUER_URL:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CLERK_ISSUER_URL is not configured.")

    jwks_url = f"{CLERK_ISSUER_URL}/.well-known/jwks.json"
    jwks_client = PyJWKClient(jwks_url)

    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        data = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            options={"verify_aud": False}
        )
        return data
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail=f"Authentication failed: {str(e)}")

@app.post("/api/generate", response_model=GenerateResponse)
async def generate_music(request: GenerateRequest,
                         user_data: dict = Depends(verify_clerk_token)):
    """
    Trigger and poll RunPod music generation.
    """
    if not RUNPOD_API_KEY:
        raise HTTPException(status_code=500, detail="RunPod API Key is missing.")

    run_url = f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/run"
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "input": {
            "prompt": request.prompt,
            "duration": request.duration,
            "thinking": True,
            "audio_format": "mp3"
        }
    }

    async with httpx.AsyncClient(timeout=180.0) as client:
        try:
            # 1. Trigger the job
            run_response = await client.post(run_url, headers=headers, json=payload)
            run_response.raise_for_status()
            job_data = run_response.json()
            job_id = job_data.get("id")

            if not job_id:
                raise HTTPException(status_code=502, detail="Failed to retrieve Job ID.")

            status_url = f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/status/{job_id}"

            # 2. Polling logic: 36 * 5s = 180s
            for _ in range(100):
                status_response = await client.get(status_url, headers=headers)
                status_response.raise_for_status()
                status_data = status_response.json()
                
                if status_data.get("status") == "COMPLETED":
                    output = status_data.get("output", {})
                    # Handle diverse RunPod output formats
                    audio = output if isinstance(output, str) else output.get("audio_base64")
                    
                    if not audio:
                        raise HTTPException(status_code=500, detail="No audio returned from GPU worker.")
                    return GenerateResponse(audio_base64=audio, status="success")
                
                if status_data.get("status") in ["FAILED", "CANCELLED"]:
                    error_msg = status_data.get('error', 'Unknown error')
                    raise HTTPException(status_code=500, detail=f"Generation failed: {error_msg}")
                
                await asyncio.sleep(5)
                
            raise HTTPException(status_code=504, detail="Generation timed out (180s).")
        except Exception as e:
            if isinstance(e, HTTPException): raise e
            raise HTTPException(status_code=500, detail=str(e))

# Root route serves the UI
@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse("client/index.html")

# Static files for everything else
app.mount("/", StaticFiles(directory="client"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
