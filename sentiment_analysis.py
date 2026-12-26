import os
import re
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class SentimentAnalysisError(RuntimeError):
    pass


class Analyzer:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL")
        self.base_url = base_url or os.getenv(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        )

        if not self.api_key:
            raise SentimentAnalysisError(
                "GROQ_API_KEY is required. Copy .env.example to .env."
            )
        if not self.model:
            raise SentimentAnalysisError("GROQ_MODEL is required.")

        self.llm = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=2,
        )

        self.messages = [
            {
                "role": "system",
                "content": (
                    "Classify the sentiment of the user's text as exactly one word: "
                    "positive, negative, or neutral."
                ),
            },
            {"role": "user", "content": "I absolutely loved this restaurant!"},
            {"role": "assistant", "content": "positive"},
            {"role": "user", "content": "The wait time was way too long"},
            {"role": "assistant", "content": "negative"},
            {"role": "user", "content": "The experience was ok."},
            {"role": "assistant", "content": "neutral"},
        ]

    def sentiment_analysis(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > 10_000:
            raise ValueError("text must contain 10,000 characters or fewer")

        try:
            response = self.llm.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    *self.messages,
                    {"role": "user", "content": text.strip()},
                ],
            )
        except Exception as exc:
            raise SentimentAnalysisError("Sentiment analysis request failed") from exc

        content = response.choices[0].message.content
        if not content:
            raise SentimentAnalysisError("The model returned an empty response")

        match = re.search(r"\b(positive|negative|neutral)\b", content.lower())
        if not match:
            raise SentimentAnalysisError(
                f"The model returned an invalid sentiment: {content!r}"
            )
        return match.group(1)


def main():
    analyzer = Analyzer()
    print(analyzer.sentiment_analysis("the movie is ..."))


if __name__ == "__main__":
    main()
