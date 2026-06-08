"""
Visual Question Answering (VQA) with OpenAI pretrained vision models.

This script loads a local image and answers one or more questions about it.
It avoids local model training and uses OpenAI's hosted pretrained models.

Examples:
    python run_visual_qa.py --image "images/street.jpg"
    python run_visual_qa.py --image "images/auditorium.png" --question "How many people are visible?"
    python run_visual_qa.py --image "images/scene.jpg" --question "Is there visible smoke?" --model "gpt-4o-mini"
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_QUESTIONS = [
    "How many bikes are visible?",
    "How many people are in the auditorium?",
    "Describe the environment.",
    "Is there visible smoke?",
]


def encode_image_as_data_url(image_path: Path) -> str:
    """Read a local image and convert it to a data URL for OpenAI vision input."""
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if mime_type is None:
        mime_type = "image/jpeg"

    image_bytes = image_path.read_bytes()
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{image_b64}"


def ask_image_questions(
    image_path: Path,
    questions: list[str],
    model: str,
) -> dict:
    """Ask multiple questions about a single image and return parsed JSON output."""
    client = OpenAI()
    image_data_url = encode_image_as_data_url(image_path)

    prompt = {
        "task": "Answer each question based only on the image.",
        "rules": [
            "If a count cannot be determined reliably, say 'Not clearly visible'.",
            "Do not invent details not visible in the image.",
            "Keep answers short and direct.",
        ],
        "questions": questions,
        "required_output": {
            "answers": [
                {
                    "question": "string",
                    "answer": "string",
                    "confidence": "high|medium|low",
                }
            ]
        },
    }

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are a careful visual question answering assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps(prompt)},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                    },
                ],
            },
        ],
    )

    raw_text = response.choices[0].message.content or "{}"
    return json.loads(raw_text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer questions from a local image using OpenAI vision model.",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the local image file (jpg/png/webp).",
    )
    parser.add_argument(
        "--question",
        action="append",
        help="Question to ask about the image. You can pass this multiple times.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model name with vision capability (default: gpt-4o-mini).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Add it in your .env file.")

    args = parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    questions = args.question if args.question else DEFAULT_QUESTIONS

    result = ask_image_questions(
        image_path=image_path,
        questions=questions,
        model=args.model,
    )

    print("\nVisual QA Result")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Model: {args.model}")
    print("-" * 60)

    answers = result.get("answers", [])
    for i, item in enumerate(answers, 1):
        print(f"{i}. Question   : {item.get('question', 'N/A')}")
        print(f"   Answer     : {item.get('answer', 'N/A')}")
        print(f"   Confidence : {item.get('confidence', 'N/A')}\n")


if __name__ == "__main__":
    main()