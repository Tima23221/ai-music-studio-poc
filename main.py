import os
import asyncio
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import httpx
import jwt
from jwt import PyJWKClient
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Configuration
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY")
RUNPOD_ENDPOINT_ID = os.getenv("RUNPOD_ENDPOINT_ID")
CLERK_ISSUER_URL = os.getenv("CLERK_ISSUER_URL")  # e.g., https://clerk.your-domain.com

# Initialize FastAPI app
app = FastAPI(title="AI Music Generation API", version="1.0.0")

# Security scheme for Bearer token
security = HTTPBearer()

# Request and Response models
class GenerateRequest(BaseModel):
    prompt: str
    duration: int = 10

class GenerateResponse(BaseModel):
    audio_base64: str
    status: str

async def verify_clerk_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """
    Validates the Bearer token against Clerk's JWKS.
    Ensures that the request is authenticated.
    """
    token = credentials.credentials
    if not CLERK_ISSUER_URL:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CLERK_ISSUER_URL is not configured in the environment variables."
        )

    # Fetch the JSON Web Key Set from Clerk
    jwks_url = f"{CLERK_ISSUER_URL}/.well-known/jwks.json"
    jwks_client = PyJWKClient(jwks_url)
    
    try:
        # Retrieve the signing key corresponding to the token
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        
        # Decode and validate the token
        data = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            options={"verify_aud": False} # Set to True and specify audience if required
        )
        return data
        
    except jwt.PyJWKClientError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unable to fetch JWKS from Clerk.")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired.")
    except jwt.DecodeError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token.")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))

@app.post("/generate", response_model=GenerateResponse)
async def generate_music(
    request: GenerateRequest, 
    user_data: dict = Depends(verify_clerk_token)
):
    """
    POST /generate
    1. Authenticates request via Clerk.
    2. Appends high-quality modifiers to the prompt.
    3. Triggers async RunPod serverless job.
    4. Polls RunPod until completion and returns the generated base64 audio.
    """
    if not RUNPOD_API_KEY or not RUNPOD_ENDPOINT_ID:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="RunPod API Key or Endpoint ID is missing from environment variables."
        )

    # Quality Enhancement
    enhanced_prompt = f"{request.prompt}, high fidelity, studio master, 44.1kHz"
    
    run_url = f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/run"
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "input": {
            "prompt": enhanced_prompt,
            "duration": request.duration
        }
    }

    # Async HTTP client for communicating with RunPod
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            # 1. Trigger the job
            run_response = await client.post(run_url, headers=headers, json=payload)
            run_response.raise_for_status()
            
            job_data = run_response.json()
            job_id = job_data.get("id")
            
            if not job_id:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Failed to retrieve Job ID from RunPod."
                )
                
            status_url = f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/status/{job_id}"
            
            # 2. Polling logic (every 2 seconds)
            max_attempts = 150 # Timeout after ~5 minutes
            attempts = 0
            
            while attempts < max_attempts:
                status_response = await client.get(status_url, headers=headers)
                status_response.raise_for_status()
                
                status_data = status_response.json()
                job_status = status_data.get("status")
                
                if job_status == "COMPLETED":
                    output = status_data.get("output", {})
                    audio_base64 = output.get("audio_base64")
                    
                    if not audio_base64:
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail="Task completed but 'audio_base64' was not found in the response."
                        )
                    
                    return GenerateResponse(audio_base64=audio_base64, status="success")
                    
                elif job_status in ["FAILED", "CANCELLED"]:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=f"RunPod task failed or was cancelled: {status_data.get('error', 'Unknown error')}"
                    )
                
                # If IN_QUEUE or IN_PROGRESS, wait and poll again
                attempts += 1
                await asyncio.sleep(2)
                
            # Exceeded max attempts
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="RunPod generation timed out while polling."
            )

        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=f"RunPod API error: {e.response.text}"
            )
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Network error communicating with RunPod: {str(e)}"
            )

if __name__ == "__main__":
    import uvicorn
    # Vibe-coding simple run command:
    # Use `python main.py` to start the server locally on port 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
