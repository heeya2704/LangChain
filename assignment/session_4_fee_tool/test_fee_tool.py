"""Session 4 - Task 3: Unit tests for calculate_fee()."""

from fee_tool import calculate_fee


def run_tests() -> None:
    # 1. 1 month, 0 siblings -> no discount: 6000 * 1 = 6000
    assert calculate_fee("Python Foundation", 1, 0) == 6000

    # 2. 2 months, 1 sibling -> 10% sibling discount: 6000 * 2 * 0.90 = 10800
    assert calculate_fee("Python Foundation", 2, 1) == 10800

    # 3. 3 months, 0 siblings -> 5% duration discount: 7000 * 3 * 0.95 = 19950
    assert calculate_fee("Data Science Bootcamp", 3, 0) == 19950

    # 4. 4 months, 1 sibling -> additive 15% discount: 7000 * 4 * 0.85 = 23800
    assert calculate_fee("Data Science Bootcamp", 4, 1) == 23800

    # 5. 6 months, 2 siblings -> additive 15% discount: 7400 * 6 * 0.85 = 37740
    assert calculate_fee("GenAI & LangChain Lab", 6, 2) == 37740

    print("All 5 calculate_fee assert tests PASSED.")


if __name__ == "__main__":
    run_tests()
