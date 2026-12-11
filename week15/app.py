
import base64
import json
import re

from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

client = OpenAI(
    base_url="https://krchoi.com/gemma4/v1",
    api_key="none"
)


def ask(prompt, image_bytes=None, mime="image/jpeg"):
    content = [{"type": "text", "text": prompt}]

    if image_bytes:
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        image_url = f"data:{mime};base64,{encoded}"

        content.append({
            "type": "image_url",
            "image_url": {"url": image_url}
        })

    response = client.chat.completions.create(
        model="gemma4",
        messages=[{"role": "user", "content": content}]
    )

    return response.choices[0].message.content


def parse_json(text):
    if not isinstance(text, str):
        return None

    try:
        cleaned = re.sub(r"```(?:json)?", "", text).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end < start:
            return None

        return json.loads(cleaned[start:end + 1])

    except (json.JSONDecodeError, TypeError):
        return None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "receipt" not in request.files:
        return jsonify({"error": "영수증 사진을 선택해주세요."}), 400

    file = request.files["receipt"]

    if not file.filename:
        return jsonify({"error": "파일을 선택해주세요."}), 400

    if file.mimetype not in ["image/jpeg", "image/png", "image/webp"]:
        return jsonify({"error": "JPG, PNG, WEBP 이미지 파일만 지원합니다."}), 400

    image_bytes = file.read()

    if not image_bytes:
        return jsonify({"error": "이미지 파일이 비어 있습니다."}), 400

    prompt = """
    영수증 사진을 읽고 메뉴 이름과 가격을 추출해줘.

    반드시 아래 JSON 형식으로만 답변해줘.
    설명이나 마크다운은 쓰지 마.

    {
      "items": [
        {"name": "메뉴 이름", "price": 10000}
      ],
      "total": 10000
    }

    가격과 총액은 숫자만 사용해.
    읽을 수 없는 메뉴는 추측하지 말고 제외해.
    total은 영수증에 표시된 최종 결제 금액이야.
    """

    try:
        result = ask(prompt, image_bytes, file.mimetype)
        data = parse_json(result)

        if not isinstance(data, dict):
            return jsonify({
                "error": "영수증 분석 결과를 읽지 못했습니다. 사진을 다시 촬영해주세요."
            }), 422

        raw_items = data.get("items")

        if not isinstance(raw_items, list):
            return jsonify({"error": "메뉴 정보를 찾지 못했습니다."}), 422

        items = []

        for item in raw_items:
            if not isinstance(item, dict):
                continue

            name = str(item.get("name", "")).strip()
            price = item.get("price")

            if not name or isinstance(price, bool):
                continue

            try:
                price = int(price)
            except (ValueError, TypeError):
                continue

            if price < 0:
                continue

            items.append({
                "name": name,
                "price": price
            })

        if not items:
            return jsonify({
                "error": "메뉴와 가격을 인식하지 못했습니다."
            }), 422

        total = data.get("total")

        try:
            if isinstance(total, bool):
                raise ValueError()
            total = int(total)
            if total < 0:
                raise ValueError()
        except (ValueError, TypeError):
            total = sum(item["price"] for item in items)

        return jsonify({
            "items": items,
            "total": total
        })

    except Exception as error:
        print("Gemma4 분석 오류:", error)
        return jsonify({
            "error": "AI 서버 연결에 실패했습니다. 잠시 후 다시 시도해주세요."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "이미지 용량은 10MB 이하로 업로드해주세요."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)
