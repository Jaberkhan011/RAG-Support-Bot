from pathlib import Path


CUSTOMER_APP = (
    Path(__file__).parents[1] / "frontend" / "src" / "customer-app.tsx"
)


def test_customer_ui_has_no_retrieval_testing_controls():
    source = CUSTOMER_APP.read_text(encoding="utf-8")
    assert "retrieval evaluation" not in source.lower()
    assert "retrieval testing" not in source.lower()
    assert "run evaluation" not in source.lower()
