from unittest.mock import Mock

import pytest

from sentiment_analysis import Analyzer, SentimentAnalysisError


def make_analyzer():
    return Analyzer(
        api_key="test-key",
        model="test-model",
        base_url="https://example.com/v1",
    )


@pytest.mark.parametrize("text", ["", "   ", None])
def test_rejects_empty_text(text):
    analyzer = make_analyzer()

    with pytest.raises(ValueError):
        analyzer.sentiment_analysis(text)


def test_normalizes_model_response():
    analyzer = make_analyzer()
    response = Mock()
    response.choices = [Mock(message=Mock(content="sentiment: POSITIVE"))]
    analyzer.llm = Mock()
    analyzer.llm.chat.completions.create.return_value = response

    assert analyzer.sentiment_analysis("I loved it") == "positive"


def test_rejects_invalid_model_response():
    analyzer = make_analyzer()
    response = Mock()
    response.choices = [Mock(message=Mock(content="maybe"))]
    analyzer.llm = Mock()
    analyzer.llm.chat.completions.create.return_value = response

    with pytest.raises(SentimentAnalysisError):
        analyzer.sentiment_analysis("I enjoyed it")
