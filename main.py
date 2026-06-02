from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
import httpx
import os
import stripe

app = FastAPI(title="TubeBoost API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
stripe.api_key = os.getenv("STRIPE_SECRET_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")


class AnalyzeRequest(BaseModel):
    video_url: str

class GenerateRequest(BaseModel):
    topic: str
    niche: str = "general"
    style: str = "engaging"

class CheckoutRequest(BaseModel):
    email: str
    plan: str = "pro"


def get_api_key(x_api_key: str = Header(...)):
    if not x_api_key or len(x_api_key) < 8:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


def extract_video_id(url: str) -> str:
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    return url.strip()


async def fetch_video_data(video_id: str) -> dict:
    api_url = (
        f"https://www.googleapis.com/youtube/v3/videos"
        f"?part=snippet,statistics&id={video_id}&key={YOUTUBE_API_KEY}"
    )
    async with httpx.AsyncClient() as client:
        resp = await client.get(api_url)
    data = resp.json()
    if not data.get("items"):
        raise HTTPException(status_code=404, detail="Video not found")
    item = data["items"][0]
    return {
        "title": item["snippet"].get("title"),
        "description": item["snippet"].get("description", "")[:500],
        "tags": item["snippet"].get("tags", []),
        "views": item.get("statistics", {}).get("viewCount", "0"),
        "likes": item.get("statistics", {}).get("likeCount", "0"),
    }


@app.get("/")
def root():
    return {"status": "TubeBoost API running", "docs": "/docs"}


@app.post("/analyze")
async def analyze_video(req: AnalyzeRequest, _: str = Depends(get_api_key)):
    video_id = extract_video_id(req.video_url)
    video = await fetch_video_data(video_id)
    prompt = f"""You are a YouTube SEO expert. Analyze this video and respond in JSON.
Title: {video['title']}
Description: {video['description']}
Tags: {', '.join(video['tags'][:10])}
Views: {video['views']} | Likes: {video['likes']}
Return JSON with: seo_score, seo_explanation, title_suggestions (5), improved_description, optimized_tags (15), key_insight"""
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return {"video": video, "analysis": resp.choices[0].message.content}


@app.post("/generate")
async def generate_content(req: GenerateRequest, _: str = Depends(get_api_key)):
    prompt = f"""You are a YouTube content strategist. Generate content for:
Topic: {req.topic}, Niche: {req.niche}, Style: {req.style}
Return JSON with: titles (10), description (300 words), tags (20), thumbnail_text (3), best_post_time"""
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return {"content": resp.choices[0].message.content}


@app.post("/checkout")
async def create_checkout(req: CheckoutRequest):
    prices = {
        "basic": os.getenv("STRIPE_PRICE_BASIC", "price_REPLACE"),
        "pro": os.getenv("STRIPE_PRICE_PRO", "price_REPLACE"),
    }
    session = stripe.checkout.Session.create(
        payment_method_types=["card"],
        mode="subscription",
        customer_email=req.email,
        line_items=[{"price": prices.get(req.plan, prices["pro"]), "quantity": 1}],
        success_url=os.getenv("DOMAIN", "https://yourdomain.com") + "/success",
        cancel_url=os.getenv("DOMAIN", "https://yourdomain.com") + "/#pricing",
    )
    return {"checkout_url": session.url}


@app.post("/webhook")
async def stripe_webhook(request: Request, stripe_signature: str = Header(None)):
    payload = await request.body()
    try:
        event = stripe.Webhook.construct_event(
            payload, stripe_signature, os.getenv("STRIPE_WEBHOOK_SECRET")
        )
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid webhook")
    if event["type"] == "checkout.session.completed":
        email = event["data"]["object"].get("customer_email")
        print(f"New subscriber: {email}")
    return {"status": "ok"}
