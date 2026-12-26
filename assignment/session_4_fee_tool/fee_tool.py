"""Session 4 - Task 3: Deterministic Fee Calculation Tool (no LLM arithmetic)."""

from langchain_core.tools import tool

MONTHLY_FEES_INR: dict[str, int] = {
    "Data Science Bootcamp": 7000,
    "Python Foundation": 6000,
    "GenAI & LangChain Lab": 7400,
}


def calculate_fee(course: str, months: int, siblings_enrolled: int) -> int:
    """
    Calculate total fee in whole INR for a course.
    - 10% discount if siblings_enrolled >= 1
    - Additional 5% discount if months >= 3 (discounts add up and apply once)
    """
    if months <= 0:
        raise ValueError("months must be a positive integer.")
    if siblings_enrolled < 0:
        raise ValueError("siblings_enrolled cannot be negative.")

    course_clean = course.strip().lower()
    matched_fee = None
    for name, fee in MONTHLY_FEES_INR.items():
        if course_clean == name.lower() or course_clean in name.lower():
            matched_fee = fee
            break

    if matched_fee is None:
        raise ValueError(
            f"Unknown course '{course}'. Available courses: {', '.join(MONTHLY_FEES_INR.keys())}"
        )

    gross_fee = matched_fee * months
    discount_rate = 0.0
    if siblings_enrolled >= 1:
        discount_rate += 0.10
    if months >= 3:
        discount_rate += 0.05

    net_fee = gross_fee * (1.0 - discount_rate)
    return int(round(net_fee))


@tool
def calculate_fee_tool(course: str, months: int, siblings_enrolled: int = 0) -> str:
    """Calculate exact total course fee in Rs given course name ('Data Science Bootcamp', 'Python Foundation', or 'GenAI & LangChain Lab'), duration in months, and number of siblings_enrolled."""
    total = calculate_fee(course=course, months=int(months), siblings_enrolled=int(siblings_enrolled))
    return f"Rs {total}"
