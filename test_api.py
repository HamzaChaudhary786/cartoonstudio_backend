import os
import httpx
import asyncio
from dotenv import load_dotenv

load_dotenv('backend/.env')

hf_token = os.getenv('HF_TOKEN')
gemini_key = os.getenv('GEMINI_API_KEY')

print(f"HF_TOKEN: {hf_token[:10]}... (len={len(hf_token) if hf_token else 0})")
print(f"GEMINI_API_KEY: {gemini_key[:10]}... (len={len(gemini_key) if gemini_key else 0})")

async def test_apis():
    # 1. Test HF Router
    hf_models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
    ]
    for m in hf_models:
        url = f"https://router.huggingface.co/hf-inference/models/{m}"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {hf_token}"},
                    json={"inputs": "masterpiece 3D Pixar Disney style cute boy explorer in lush glowing enchanted forest, octane render, 8k, Unreal Engine 5"}
                )
                print(f"[HF] {m}: status={r.status_code}, type={r.headers.get('content-type')}, bytes={len(r.content)}")
                if r.status_code != 200:
                    print(f"   Response text: {r.text[:200]}")
        except Exception as e:
            print(f"[HF] {m} failed: {e}")

    # 2. Test Gemini models
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.get(url)
            print(f"[Gemini] models status: {r.status_code}")
            if r.status_code == 200:
                data = r.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                print(f"[Gemini] found {len(models)} models:")
                for m in models:
                    if any(x in m.lower() for x in ["image", "imagen", "flash", "pro"]):
                        print(f"   - {m}")
            else:
                print(f"[Gemini] error: {r.text[:200]}")
    except Exception as e:
        print(f"[Gemini] error: {e}")

    # 3. Test Pollinations FLUX
    try:
        p_prompt = "masterpiece 3D Pixar Disney style cute boy explorer in lush glowing enchanted forest, octane render 8k"
        p_url = f"https://image.pollinations.ai/prompt/{httpx.URL(p_prompt)}?width=1280&height=720&model=flux&nologo=true"
        async with httpx.AsyncClient(timeout=40.0, follow_redirects=True) as client:
            r = await client.get(p_url)
            print(f"[Pollinations] status={r.status_code}, type={r.headers.get('content-type')}, bytes={len(r.content)}")
            if r.status_code == 200 and len(r.content) > 10000:
                with open("backend/storage/images/test_pollinations.png", "wb") as f:
                    f.write(r.content)
                print("[Pollinations] successfully saved test_pollinations.png!")
    except Exception as e:
        print(f"[Pollinations] failed: {e}")

asyncio.run(test_apis())
