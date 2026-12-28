from app.services.cost import estimate

def test_cost_and_price_date():
    result = estimate("gpt-4o-mini", 1000, 1000)
    assert result["valid"] and result["price_date"] == "2026-12-28"
    assert result["estimated_cost_usd"] == 0.00075

def test_context_limit():
    result = estimate("gpt-4o-mini", 127000, 2000)
    assert not result["valid"] and result["errors"]

def test_output_limit():
    result = estimate("gpt-4o-mini", 100, 20000)
    assert not result["valid"]
