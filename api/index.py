from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
from dotenv import load_dotenv
from openai import OpenAI
from dateutil import parser
import os
import json

load_dotenv()

app = FastAPI(title="Dynamic Extract API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# AI Pipe client
client = OpenAI(
    api_key=os.getenv("AIPIPE_API_KEY"),
    base_url="https://aipipe.org/openrouter/v1",
)

# Request model
class ExtractRequest(BaseModel):
    text: str
    schema: Dict[str, str]


def convert_type(value: Any, typ: str):
    """Convert extracted value to requested type."""

    if value is None:
        return None

    try:
        if typ == "string":
            return str(value)

        elif typ == "integer":
            return int(value)

        elif typ == "float":
            return float(value)

        elif typ == "boolean":
            if isinstance(value, bool):
                return value

            if isinstance(value, str):
                return value.lower() in ["true", "yes", "1"]

            return bool(value)

        elif typ == "date":
            return parser.parse(str(value), fuzzy=True).date().isoformat()

        elif typ == "array[string]":
            if isinstance(value, list):
                return [str(x) for x in value]

            if isinstance(value, str):
                return [x.strip() for x in value.split(",") if x.strip()]

            return None

        elif typ == "array[integer]":
            if isinstance(value, list):
                return [int(x) for x in value]

            return None

    except Exception:
        return None

    return None


@app.get("/")
def home():
    return {
        "message": "Dynamic Extract API is running"
    }


@app.post("/dynamic-extract")
async def dynamic_extract(req: ExtractRequest):

    prompt = f"""
You are an information extraction system.

Extract structured information from the text.

TEXT
{req.text}

SCHEMA
{json.dumps(req.schema, indent=2)}

Rules:

Return ONLY valid JSON.

Return EXACTLY the schema keys.

No markdown.

No explanation.

Missing values should be null.

Use arrays where requested.

Return booleans as true/false.

Dates must be YYYY-MM-DD.
"""

    try:

        response = client.chat.completions.create(
            model="openai/gpt-4.1-mini",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "You extract structured data accurately."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
        )

        content = response.choices[0].message.content.strip()

        # Remove markdown if model returns it
        if content.startswith("```"):
            content = content.replace("```json", "").replace("```", "").strip()

        extracted = json.loads(content)

    except Exception:
        extracted = {}

    result = {}

    for field, typ in req.schema.items():
        result[field] = convert_type(extracted.get(field), typ)

    return result