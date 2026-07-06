import os
import sys
import json
import base64
import time
import urllib.request
import urllib.error
import mimetypes
from typing import List, Dict, Any, Tuple

class VLMClient:
    """
    A robust, zero-dependency VLM Client that calls Gemini or OpenAI APIs
    using Python's native urllib.request.
    """
    def __init__(self, provider: str = None, model: str = None):
        # Load API keys from environment
        self.gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.openai_key = os.environ.get("OPENAI_API_KEY")

        # Resolve provider (explicit argument -> env VLM_PROVIDER -> auto-detect based on keys)
        env_provider = os.environ.get("VLM_PROVIDER")
        if provider:
            self.provider = provider.lower()
        elif env_provider:
            self.provider = env_provider.lower()
        elif self.openai_key and not self.gemini_key:
            self.provider = "openai"
        elif self.gemini_key and not self.openai_key:
            self.provider = "gemini"
        else:
            # Fallback based on keys or default to gemini
            self.provider = "openai" if self.openai_key else "gemini"

        # Resolve model (explicit argument -> env model names -> provider defaults)
        if model:
            self.model = model
        else:
            env_model = os.environ.get("OPENAI_MODEL") or os.environ.get("GEMINI_MODEL") or os.environ.get("VLM_MODEL") or os.environ.get("MODEL_NAME")
            if env_model:
                self.model = env_model
            elif self.provider == "openai":
                self.model = "gpt-4o"  # Default to gpt-4o for best accuracy
            else:
                self.model = "gemini-2.5-flash"

        # Pricing assumptions (per token) for operational analysis
        if self.provider == "gemini":
            self.input_price_per_token = 0.075 / 1_000_000
            self.output_price_per_token = 0.30 / 1_000_000
        else:
            # Check if it is gpt-4o-mini or standard gpt-4o
            if "mini" in self.model.lower():
                self.input_price_per_token = 0.150 / 1_000_000
                self.output_price_per_token = 0.600 / 1_000_000
            else:
                # GPT-4o pricing: input=$2.50/1M, output=$10.00/1M
                self.input_price_per_token = 2.50 / 1_000_000
                self.output_price_per_token = 10.00 / 1_000_000

        # Operational metrics trackers
        self.metrics = {
            "model_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "images_processed": 0,
            "total_cost": 0.0,
            "total_latency_seconds": 0.0
        }

    def _encode_image(self, file_path: str) -> Tuple[str, str]:
        """Encodes local image to base64 and gets its MIME type."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Image not found at {file_path}")
        
        # Read header to detect HEIC/AVIF
        with open(file_path, "rb") as f:
            header = f.read(12)
            
        # AVIF/HEIC files contain 'ftyp' in first 12 bytes
        is_heif_or_avif = b"ftyp" in header or (header.startswith(b"\x00\x00\x00") and b"ftyp" in header)
        
        if is_heif_or_avif:
            try:
                import io
                from PIL import Image
                import pillow_heif
                
                # Register HEIF/AVIF opener with PIL
                pillow_heif.register_heif_opener()
                
                img = Image.open(file_path)
                img_io = io.BytesIO()
                img.convert("RGB").save(img_io, format="JPEG")
                encoded_string = base64.b64encode(img_io.getvalue()).decode("utf-8")
                return encoded_string, "image/jpeg"
            except Exception as heif_err:
                print(f"Warning: Failed to convert HEIF/AVIF image {file_path}: {heif_err}. Falling back to raw file.", file=sys.stderr)
        
        mime_type, _ = mimetypes.guess_type(file_path)
        if not mime_type:
            mime_type = "image/jpeg"
        # Standardize 'image/jpg' to 'image/jpeg' to prevent API rejection
        mime_type = mime_type.lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
            
        with open(file_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
        return encoded_string, mime_type

    def get_metrics(self) -> Dict[str, Any]:
        """Returns the accumulated operational metrics."""
        return self.metrics

    def call(self, system_prompt: str, user_prompt: str, image_paths: List[str]) -> str:
        """
        Executes a multimodal request with exponential backoff.
        """
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, image_paths)
        elif self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt, image_paths)
        else:
            raise ValueError(f"Unknown VLM provider: {self.provider}")

    def _call_gemini(self, system_prompt: str, user_prompt: str, image_paths: List[str]) -> str:
        if not self.gemini_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment.")

        # API endpoint: using v1beta for reliable JSON mode and newer Flash models
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.gemini_key}"
        
        # Prepare parts (user content)
        parts = [{"text": user_prompt}]
        for path in image_paths:
            try:
                base64_data, mime_type = self._encode_image(path)
                parts.append({
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": base64_data
                    }
                })
                self.metrics["images_processed"] += 1
            except Exception as e:
                print(f"Warning: Failed to load image {path}: {e}", file=sys.stderr)

        payload = {
            "contents": [{"parts": parts}],
            "systemInstruction": {
                "parts": [{"text": system_prompt}]
            },
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0  # Zero temperature for maximum determinism
            }
        }

        # Request headers and data
        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")

        # Call with retries
        start_time = time.time()
        response_text = ""
        max_retries = 5
        base_delay = 2.0

        for attempt in range(max_retries):
            try:
                self.metrics["model_calls"] += 1
                with urllib.request.urlopen(req, timeout=60) as response:
                    res_data = json.loads(response.read().decode("utf-8"))
                    
                    # Track tokens and latency
                    metadata = res_data.get("usageMetadata", {})
                    in_t = metadata.get("promptTokenCount", 0)
                    out_t = metadata.get("candidatesTokenCount", 0)
                    
                    self.metrics["input_tokens"] += in_t
                    self.metrics["output_tokens"] += out_t
                    self.metrics["total_cost"] += (in_t * self.input_price_per_token) + (out_t * self.output_price_per_token)
                    
                    # Extract response text
                    candidates = res_data.get("candidates", [])
                    if candidates:
                        content_parts = candidates[0].get("content", {}).get("parts", [])
                        if content_parts:
                            response_text = content_parts[0].get("text", "")
                    break
            except urllib.error.HTTPError as e:
                status = e.code
                err_content = e.read().decode("utf-8")
                print(f"HTTP Error {status} on attempt {attempt+1}: {err_content}", file=sys.stderr)
                if status in [429, 500, 503, 504]:
                    if attempt == max_retries - 1:
                        raise e
                    
                    import re
                    retry_after = None
                    # match value and unit explicitly to handle ms, s, m, etc. without group collisions
                    match = re.search(r'try again in (\d+(?:\.\d+)?)\s*(ms|millisecond|s|sec|second|m|min|minute|h|hour)s?', err_content, re.IGNORECASE)
                    if match:
                        val = float(match.group(1))
                        unit = match.group(2).lower()
                        if unit in ['ms', 'millisecond']:
                            retry_after = (val / 1000.0) + 2.0
                        elif unit in ['m', 'min', 'minute']:
                            retry_after = (val * 60.0) + 2.0
                        elif unit in ['h', 'hour']:
                            retry_after = (val * 3600.0) + 2.0
                        else:  # s, sec, second
                            retry_after = val + 2.0
                    else:
                        retry_after = base_delay * (2 ** attempt)
                        
                    print(f"Rate limited or server error. Waiting {retry_after:.1f}s...", file=sys.stderr)
                    time.sleep(retry_after)
                else:
                    raise e
            except Exception as e:
                print(f"Error on attempt {attempt+1}: {e}", file=sys.stderr)
                if attempt == max_retries - 1:
                    raise e
                time.sleep(base_delay * (2 ** attempt))

        latency = time.time() - start_time
        self.metrics["total_latency_seconds"] += latency
        return response_text

    def _call_openai(self, system_prompt: str, user_prompt: str, image_paths: List[str]) -> str:
        if not self.openai_key:
            raise ValueError("OPENAI_API_KEY is not set in environment.")

        url = "https://api.openai.com/v1/chat/completions"
        
        # Prepare contents
        content_parts = [{"type": "text", "text": user_prompt}]
        for path in image_paths:
            try:
                base64_data, mime_type = self._encode_image(path)
                content_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_data}",
                        "detail": "high"
                    }
                })
                self.metrics["images_processed"] += 1
            except Exception as e:
                print(f"Warning: Failed to load image {path}: {e}", file=sys.stderr)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_parts}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 1500
        }

        # Request headers and data
        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.openai_key}"
        }
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")

        start_time = time.time()
        response_text = ""
        max_retries = 5
        base_delay = 2.0

        for attempt in range(max_retries):
            try:
                self.metrics["model_calls"] += 1
                with urllib.request.urlopen(req, timeout=60) as response:
                    res_data = json.loads(response.read().decode("utf-8"))
                    
                    # Track tokens
                    usage = res_data.get("usage", {})
                    in_t = usage.get("prompt_tokens", 0)
                    out_t = usage.get("completion_tokens", 0)
                    
                    self.metrics["input_tokens"] += in_t
                    self.metrics["output_tokens"] += out_t
                    self.metrics["total_cost"] += (in_t * self.input_price_per_token) + (out_t * self.output_price_per_token)
                    
                    # Extract response text
                    choices = res_data.get("choices", [])
                    if choices:
                        response_text = choices[0].get("message", {}).get("content", "")
                    break
            except urllib.error.HTTPError as e:
                status = e.code
                err_content = e.read().decode("utf-8")
                print(f"HTTP Error {status} on attempt {attempt+1}: {err_content}", file=sys.stderr)
                if status in [429, 500, 503, 504]:
                    if attempt == max_retries - 1:
                        raise e
                    
                    import re
                    retry_after = None
                    # match value and unit explicitly to handle ms, s, m, etc. without group collisions
                    match = re.search(r'try again in (\d+(?:\.\d+)?)\s*(ms|millisecond|s|sec|second|m|min|minute|h|hour)s?', err_content, re.IGNORECASE)
                    if match:
                        val = float(match.group(1))
                        unit = match.group(2).lower()
                        if unit in ['ms', 'millisecond']:
                            retry_after = (val / 1000.0) + 2.0
                        elif unit in ['m', 'min', 'minute']:
                            retry_after = (val * 60.0) + 2.0
                        elif unit in ['h', 'hour']:
                            retry_after = (val * 3600.0) + 2.0
                        else:  # s, sec, second
                            retry_after = val + 2.0
                    else:
                        retry_after = base_delay * (2 ** attempt)
                        
                    print(f"Rate limited or server error. Waiting {retry_after:.1f}s...", file=sys.stderr)
                    time.sleep(retry_after)
                else:
                    raise e
            except Exception as e:
                print(f"Error on attempt {attempt+1}: {e}", file=sys.stderr)
                if attempt == max_retries - 1:
                    raise e
                time.sleep(base_delay * (2 ** attempt))

        latency = time.time() - start_time
        self.metrics["total_latency_seconds"] += latency
        return response_text
