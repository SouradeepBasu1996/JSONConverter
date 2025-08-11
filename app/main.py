from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import openai
import re
import json
import os

# === CONFIGURATION ===

# Qwen OpenAI-compatible API config
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://10.0.141.160:8010/v1")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-instruct")  # Set exact model name or override via env var

# OpenAI client instance (no actual API key needed for local Qwen)
suggestion_api = openai.OpenAI(
    api_key="not-needed",
    base_url=QWEN_BASE_URL
)

# === PYDANTIC MODELS ===

class MicroserviceItem(BaseModel):
    name: str
    description: str
    classes: List[str]

class MicroserviceResult(BaseModel):
    result: dict

# === FASTAPI APP ===

app = FastAPI(
    title="Microservice Analyzer (Qwen Instruct)",
    description="Analyze Java microservices and produce intelligent JSON summaries using Qwen Instruct model",
    version="1.0.0"
)

# === UTILITY: Call Qwen Instruct Model ===

def call_qwen_instruct(prompt: str) -> str:
    """
    Calls Qwen Instruct's OpenAI-compatible API with the given prompt.
    Returns the output text from the model.
    """
    try:
        response = suggestion_api.chat.completions.create(
            model=QWEN_MODEL,
            messages=[
                {"role": "system", "content": "You are an assistant that generates a JSON summary for a microservice based on Java code and its context."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2048,
            temperature=0,
            top_p=1
        )
        # Standard OpenAI-style response
        return response.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qwen API error: {e}")

# === ENDPOINT ===

@app.post("/construct-json")
def analyze_microservices(request: List[MicroserviceItem]):
    """
    Accepts a list of microservice input specs, returns a list of analyzed JSON summaries via Qwen Instruct.
    """
    results = []
    for micro in request:
        # ==== Prompt construction ====
        prompt = f"""You are an assistant that generates a JSON summary for a microservice based on Java code and its context.

Below are the monolithic code file paths (Java class references, full code content may be loaded separately):
{chr(10).join(micro.classes)}

Microservice name: {micro.name}
Description: {micro.description}

Analyze these class references and imagine you have access to their Java source. Fill the following JSON template with realistic, code-accurate values:

{{
  "projectName": "string",
  "groupId": "string",
  "artifactId": "string",
  "microserviceDetailsList": [
    {{
      "microserviceName": "string",
      "groupId": "string",
      "artifactId": "string",
      "description": "string",
      "controllerModel": {{
        "controllerClassName": "string",
        "restControllerEndpoint": "string",
        "controllerMethods": [
          {{
            "methodName": "string",
            "returnType": "string",
            "methodArguments": [
              {{
                "argumentName": "string",
                "dataType": "string",
                "parameterAnnotation": "string"
              }}
            ],
            "httpMethod": "string",
            "endPoint": "string",
            "description": "string"
          }}
        ]
      }},
      "serviceClassName": "string",
      "entity": {{
        "entityName": "string",
        "entityFields": [
          {{
            "fieldName": "string",
            "dataType": "string"
          }}
        ]
      }},
      "portNumber": "string",
      "dataSourceDetails": {{
        "portNumber": "string",
        "databaseName": "string",
        "userName": "string",
        "password": "string"
      }},
      "dependentOn": "string"
    }}
  ]
}}
Your response must ONLY be a valid JSON object, parseable by Python's json.loads().
"""
        # ==== Call Qwen ====
        llm_output = call_qwen_instruct(prompt)

        # ==== Try to extract a JSON object ====
        match = re.search(r"\{.*\}", llm_output, re.DOTALL)
        json_result = None
        if match:
            try:
                json_result = json.loads(match.group(0))
            except Exception:
                json_result = None
        if not json_result:
            # fallback: deliver the raw text so client can debug/prompt tune
            json_result = {"raw_output": llm_output}
        results.append(json_result)
    return results

# === HEALTH CHECK ENDPOINT ===

@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "model": QWEN_MODEL,
        "qwen_base_url": QWEN_BASE_URL
    }
