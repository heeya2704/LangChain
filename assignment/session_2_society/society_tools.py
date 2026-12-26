"""Session 2 - Task 3: LangChain tools for Gulmohar Greens Cooperative Housing Society."""

from pathlib import Path
from langchain_core.tools import tool

SOCIETY_NAME = "Gulmohar Greens Cooperative Housing Society"

SOCIETY_RULES: dict[str, str] = {
    "parking": "Resident vehicles must carry a society sticker in allotted covered slots; visitor parking is limited to 4 hours near Gate 2.",
    "water": "Municipal water supply runs daily from 6:30 AM to 9:30 AM and 6:00 PM to 8:30 PM; borewell backup activates automatically on low tank levels.",
    "visitors": "All visitors and delivery riders must register at the Gate 1 MyGate kiosk with flat verification and exit before 11:00 PM unless pre-approved.",
    "noise": "Renovation drilling is permitted Monday to Saturday from 9:30 AM to 5:30 PM; loud music is prohibited after 10:00 PM.",
    "pets": "Pets must be leashed in elevators and common gardens, and owners are responsible for immediate waste cleanup.",
    "waste": "Dry and wet household waste must be segregated into green and blue bins collected at doorsteps by 8:30 AM daily.",
    "terrace": "The rooftop terrace is open for residents from 6:00 AM to 9:00 PM; private gatherings require 72-hour committee approval.",
    "dues": "Monthly maintenance dues are payable by the 10th of each month; late payments attract Rs 150 per week penalty.",
}


@tool
def maintenance_calculator(operation: str, a: float, b: float) -> str:
    """Add or multiply two numbers for maintenance-dues calculations (operation must be 'add' or 'multiply')."""
    op = operation.strip().lower()
    if op == "add":
        result = a + b
    elif op == "multiply":
        result = a * b
    else:
        return f"Unsupported operation '{operation}'. Use 'add' or 'multiply'."
    if float(result).is_integer():
        return str(int(result))
    return f"{result:.2f}"


@tool
def rule_lookup(keyword: str) -> str:
    """Look up Gulmohar Greens housing society rules (parking, water, visitors, noise, pets, waste, terrace, dues) by keyword."""
    kw = keyword.strip().lower()
    matches = [
        f"[{topic.title()}] {rule}"
        for topic, rule in SOCIETY_RULES.items()
        if kw in topic.lower() or kw in rule.lower()
    ]
    if not matches:
        return f"No rule found matching '{keyword}'. Available topics: {', '.join(SOCIETY_RULES.keys())}."
    return "\n".join(matches)


def run_direct_tests() -> None:
    out_path = Path(__file__).resolve().parent / "tool_tests.txt"
    lines: list[str] = [f"=== {SOCIETY_NAME} — Direct Tool Tests ===", ""]

    calc_cases = [
        {"operation": "multiply", "a": 40, "b": 1500},
        {"operation": "add", "a": 2400, "b": 1850},
        {"operation": "multiply", "a": 18, "b": 650},
    ]
    lines.append("--- maintenance_calculator (3 direct inputs) ---")
    for idx, args in enumerate(calc_cases, start=1):
        res = maintenance_calculator.invoke(args)
        entry = f"Calc Test {idx}: {args} -> {res}"
        print(entry)
        lines.append(entry)

    rule_cases = ["parking", "water", "visitors"]
    lines.append("\n--- rule_lookup (3 direct inputs) ---")
    for idx, kw in enumerate(rule_cases, start=1):
        res = rule_lookup.invoke({"keyword": kw})
        entry = f"Rule Test {idx} (keyword='{kw}'):\n{res}\n"
        print(entry)
        lines.append(entry)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved tool test results to {out_path}")


if __name__ == "__main__":
    run_direct_tests()
