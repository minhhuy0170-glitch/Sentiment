import json
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass


DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_DOCS_URL = "https://docs.ollama.com/quickstart"

STANDARD_SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {
            "type": "string",
            "enum": ["positive", "negative"],
        },
        "explanation": {
            "type": "string",
        },
    },
    "required": ["label", "explanation"],
}

def label_to_display(label: str) -> str:
    return "Positive" if label == "positive" else "Negative"


def build_vip_followup(label: str) -> dict:
    if label == "negative":
        return {
            "vip_primary_title": "Xin lỗi",
            "vip_primary_text": "Chúng tôi thành thật xin lỗi quý khách VIP vì trải nghiệm chưa như mong đợi.",
            "vip_secondary_title": "Khắc phục",
            "vip_secondary_text": "Chúng tôi sẽ ưu tiên kiểm tra vấn đề, rà soát nội dung liên quan và phản hồi sớm cho quý khách.",
        }

    return {
        "vip_primary_title": "Cảm ơn",
        "vip_primary_text": "Chúng tôi cảm ơn quý khách VIP đã chia sẻ trải nghiệm tích cực về dịch vụ ngân hàng.",
        "vip_secondary_title": "Chăm sóc tiếp theo",
        "vip_secondary_text": "Chúng tôi sẽ tiếp tục ưu tiên hỗ trợ và duy trì chất lượng phục vụ xứng tầm quý khách.",
    }


def normalize_host(host: str | None) -> str:
    resolved = (host or DEFAULT_OLLAMA_HOST).strip()
    if not resolved:
        resolved = DEFAULT_OLLAMA_HOST
    if not resolved.startswith(("http://", "https://")):
        resolved = f"http://{resolved}"
    return resolved.rstrip("/")


def _http_get_json(url: str, timeout: int = 5) -> dict:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict, timeout: int = 60) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def list_ollama_models(host: str | None = None) -> list[str]:
    resolved_host = normalize_host(host)
    payload = _http_get_json(f"{resolved_host}/api/tags")
    return [model.get("name", "") for model in payload.get("models", []) if model.get("name")]


def choose_model(installed_models: list[str], requested_model: str | None = None) -> str:
    candidate = (requested_model or os.getenv("OLLAMA_MODEL") or "").strip()
    if candidate:
        return candidate
    if installed_models:
        return installed_models[0]
    return DEFAULT_OLLAMA_MODEL


def build_status_message(cli_available: bool, installed_models: list[str], host: str) -> str:
    if installed_models:
        return f"Ollama đang hoạt động tại {host} với {len(installed_models)} model đã được cài."
    if cli_available:
        return (
            f"Ollama có vẻ đã được cài, nhưng chưa tìm thấy model nào tại {host}. "
            f"Hãy chạy `ollama pull {DEFAULT_OLLAMA_MODEL}` trước."
        )
    return (
        f"Ollama chưa khả dụng tại {host}. Hãy cài Ollama, khởi động nó, "
        f"rồi chạy `ollama pull {DEFAULT_OLLAMA_MODEL}`."
    )


def parse_model_response(response_text: str, customer_tier: str) -> dict:
    cleaned = response_text.strip()
    parsed = json.loads(cleaned)
    label = str(parsed.get("label", "")).strip().lower()
    explanation = str(parsed.get("explanation", "")).strip()

    if label not in {"positive", "negative"}:
        raise ValueError(f"Unexpected Ollama label: {label or '(empty)'}")

    result = {
        "label": label,
        "label_display": label_to_display(label),
        "explanation": explanation or "No explanation returned by the model.",
        "raw_output": cleaned,
    }

    if customer_tier == "vip":
        result.update(build_vip_followup(label))

    return result


@dataclass
class OllamaPrediction:
    label: str
    label_display: str
    explanation: str
    model: str
    host: str
    raw_output: str
    customer_tier: str
    vip_primary_title: str | None = None
    vip_primary_text: str | None = None
    vip_secondary_title: str | None = None
    vip_secondary_text: str | None = None


class OllamaSentimentService:
    def __init__(self, host: str | None = None):
        self.host = normalize_host(host)

    def get_meta(self) -> dict:
        cli_available = shutil.which("ollama") is not None
        try:
            installed_models = list_ollama_models(self.host)
            ollama_available = True
        except Exception:
            installed_models = []
            ollama_available = False

        default_model = choose_model(installed_models)
        return {
            "host": self.host,
            "docs_url": OLLAMA_DOCS_URL,
            "cli_available": cli_available,
            "ollama_available": ollama_available,
            "installed_models": installed_models,
            "installed_model_count": len(installed_models),
            "default_model": default_model,
            "status_message": build_status_message(cli_available, installed_models, self.host),
        }

    def classify(self, text: str, model: str | None = None, customer_tier: str = "standard") -> OllamaPrediction:
        message = text.strip()
        if not message:
            raise ValueError("Vui lòng nhập đánh giá cần phân tích.")

        resolved_tier = customer_tier.strip().lower() if customer_tier else "standard"
        if resolved_tier not in {"standard", "vip"}:
            raise ValueError("Loại khách hàng phải là 'standard' hoặc 'vip'.")

        try:
            installed_models = list_ollama_models(self.host)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Ollama returned HTTP {exc.code} while listing models: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Không thể kết nối tới Ollama. Hãy đảm bảo Ollama đã được cài và đang chạy tại "
                f"{self.host}."
            ) from exc

        resolved_model = choose_model(installed_models, requested_model=model)
        response_schema = STANDARD_SENTIMENT_SCHEMA
        system_prompt = (
            "Bạn là hệ thống phân tích cảm xúc đánh giá của khách hàng trong ngân hàng. "
            "Hãy trả về JSON hợp lệ, không thêm bất kỳ văn bản nào bên ngoài JSON. "
            "Nội dung explanation phải viết bằng tiếng Việt có dấu, tự nhiên, chuẩn UTF-8."
        )
        prompt = (
            "Phân tích đánh giá sau và xác định cảm xúc là positive hoặc negative.\n"
            f"Loại khách hàng: {resolved_tier}.\n"
            f"Đánh giá: {message}\n\n"
            "Yêu cầu:\n"
            "- explanation: giải thích ngắn gọn lý do phân loại trong 1 hoặc 2 câu.\n"
        )

        payload = {
            "model": resolved_model,
            "stream": False,
            "format": response_schema,
            "system": system_prompt,
            "prompt": prompt,
            "options": {
                "temperature": 0,
            },
        }

        try:
            response_payload = _http_post_json(f"{self.host}/api/generate", payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Không thể kết nối tới Ollama. Hãy đảm bảo Ollama đã được cài và đang chạy tại "
                f"{self.host}."
            ) from exc

        parsed = parse_model_response(str(response_payload.get("response", "")), resolved_tier)
        return OllamaPrediction(
            label=parsed["label"],
            label_display=parsed["label_display"],
            explanation=parsed["explanation"],
            model=resolved_model,
            host=self.host,
            raw_output=parsed["raw_output"],
            customer_tier=resolved_tier,
            vip_primary_title=parsed.get("vip_primary_title"),
            vip_primary_text=parsed.get("vip_primary_text"),
            vip_secondary_title=parsed.get("vip_secondary_title"),
            vip_secondary_text=parsed.get("vip_secondary_text"),
        )
