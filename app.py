
import os
import base64
import json
import re
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)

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
        messages=[
            {"role": "user", "content": content}
        ]
    )

    return response.choices[0].message.content


def parse_json(text):
    try:
        text = re.sub(r"```json|```", "", text).strip()
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1:
            return None

        return json.loads(text[start:end + 1])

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

    image_bytes = file.read()

    if not image_bytes:
        return jsonify({"error": "이미지 파일이 비어 있습니다."}), 400

    mime = file.mimetype or "image/jpeg"

    prompt = """
    이 영수증 사진을 분석해서 메뉴 이름과 가격을 추출해줘.

    반드시 다음 JSON 형식으로만 답변해줘.
    다른 설명이나 마크다운은 작성하지 마.

    {
      "items": [
        {
          "name": "메뉴 이름",
          "price": 10000
        }
      ],
      "total": 10000
    }

    가격은 숫자만 사용해.
    메뉴와 가격을 정확히 읽을 수 없는 경우 임의로 추측하지 말고
    해당 항목을 제외해.
    total에는 영수증에 적힌 최종 결제 금액을 넣어줘.
    """

    try:
        result = ask(prompt, image_bytes, mime)
        data = parse_json(result)

        if not data or not isinstance(data.get("items"), list):
            return jsonify({
                "error": "영수증을 정확히 분석하지 못했습니다. 다시 촬영해주세요."
            }), 422

        items = []

        for item in data["items"]:
            if not isinstance(item, dict):
                continue

            name = str(item.get("name", "")).strip()

            try:
                price = int(item.get("price", 0))
            except (ValueError, TypeError):
                continue

            if name and price >= 0:
                items.append({
                    "name": name,
                    "price": price
                })

        if not items:
            return jsonify({
                "error": "메뉴와 가격을 찾지 못했습니다."
            }), 422

        try:
            total = int(data.get("total", sum(i["price"] for i in items)))
        except (ValueError, TypeError):
            total = sum(i["price"] for i in items)

        return jsonify({
            "items": items,
            "total": total
        })

    except Exception as e:
        print("Gemma4 오류:", e)
        return jsonify({
            "error": "AI 분석 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
