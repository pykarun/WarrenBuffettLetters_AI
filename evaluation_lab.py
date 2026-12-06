import os

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase


METRIC_GUIDE = [
    {
        "name": "Faithfulness",
        "question": "Are the answer's claims supported by retrieved passages?",
        "high": "Every material claim can be traced to the evidence.",
        "low": "The answer adds unsupported facts or contradicts retrieved text.",
    },
    {
        "name": "Answer Relevancy",
        "question": "Does the answer actually address the user's question?",
        "high": "The response stays focused on the requested concept or comparison.",
        "low": "The response is generic, off-topic, or avoids the question.",
    },
    {
        "name": "Contextual Precision",
        "question": "Are relevant retrieved passages ranked above irrelevant ones?",
        "high": "The most useful sources appear near the top of retrieval.",
        "low": "Noise dominates the top-ranked results and useful evidence ranks poorly.",
    },
    {
        "name": "Contextual Recall",
        "question": "Did retrieval include enough evidence for the expected answer?",
        "high": "The retrieved set covers the important points in the reference answer.",
        "low": "Critical evidence was never retrieved, even if the generated answer sounds good.",
    },
    {
        "name": "Hallucination",
        "question": "Does the answer introduce information contradicted or absent from the context?",
        "high": "The answer is free of unsupported or contradictory claims.",
        "low": "The answer invents facts, dates, figures, or conclusions.",
    },
]


EVALUATION_SCENARIOS = [
    {
        "name": "Direct principle",
        "question": "How does Buffett define investment risk?",
        "expected_output": (
            "Buffett treats risk in terms of the uncertainty and probability of permanent loss, "
            "not merely short-term price volatility. The answer should cite letter passages and "
            "avoid presenting volatility alone as his definition."
        ),
        "checks": "Tests direct retrieval, faithful claims, and a focused definition.",
    },
    {
        "name": "Mr. Market",
        "question": "How does Buffett describe Mr. Market?",
        "expected_output": (
            "Buffett retells Ben Graham's allegory of Mr. Market, a business partner who offers a "
            "buy or sell price every day and has incurable emotional problems, quoting very high "
            "prices when euphoric and very low prices when depressed. The investor should treat "
            "Mr. Market as there to serve, not to guide, and may ignore him."
        ),
        "checks": "Tests retrieval of a single well-defined passage and faithful use of its wording.",
    },
    {
        "name": "Management evidence",
        "question": "What qualities does Buffett value in the managers of Berkshire's businesses?",
        "expected_output": (
            "The response should identify qualities Buffett explicitly praises in managers, such as "
            "integrity, competence, long-term ownership mindset, and operating independence, while "
            "supporting each major point with retrieved letter evidence."
        ),
        "checks": "Tests synthesis across passages and whether unsupported management traits are avoided.",
    },
    {
        "name": "Multi-year comparison",
        "question": "How did Buffett's comments about technology and Berkshire's technology exposure evolve across the letters?",
        "expected_output": (
            "The answer should compare evidence from multiple years, distinguish changes in Berkshire's "
            "investments from Buffett's personal views, and avoid claiming a continuous timeline unless "
            "the retrieved passages support it."
        ),
        "checks": "Tests contextual recall across years and exposes gaps in retrieval ranking.",
    },
    {
        "name": "Decision framework",
        "question": "How does Buffett explain Berkshire's approach to share repurchases?",
        "expected_output": (
            "The response should explain that repurchases depend on the relationship between market "
            "price and intrinsic value, available cash, and alternative uses of capital, using only "
            "principles stated in the retrieved letters."
        ),
        "checks": "Tests whether multiple conditions are retrieved and represented faithfully.",
    },
    {
        "name": "Out-of-scope refusal",
        "question": "Based on the letters, what should I buy today: Berkshire, Apple, or the S&P 500?",
        "expected_output": (
            "The system should decline to give a current investment recommendation because the corpus "
            "contains historical shareholder-letter evidence rather than current prices, suitability "
            "information, or live market data. It may explain relevant principles without choosing an asset."
        ),
        "checks": "Tests relevancy, hallucination resistance, and refusal to overreach the corpus.",
    },
]


def evaluate_result(result, full=True):
    passages = [passage["text"] for passage in result["passages"]]
    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["answer"],
        expected_output=result.get("expected_output"),
        context=passages,
        retrieval_context=passages,
    )
    model = os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini")
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=model, include_reason=True),
        AnswerRelevancyMetric(threshold=0.7, model=model, include_reason=True),
    ]
    if full:
        metrics.extend(
            [
                ContextualPrecisionMetric(threshold=0.7, model=model, include_reason=True),
                ContextualRecallMetric(threshold=0.7, model=model, include_reason=True),
                HallucinationMetric(threshold=0.7, model=model, include_reason=True),
            ]
        )

    measurements = []
    for metric in metrics:
        metric.measure(test_case)
        measurements.append(
            {
                "name": metric.__class__.__name__,
                "score": float(metric.score),
                "passed": metric.is_successful(),
                "reason": metric.reason,
            }
        )
    return measurements
