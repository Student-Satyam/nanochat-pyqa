from src.eval_pyqa import extract_python_code, is_valid_python


def test_extract_and_validate_python():
    raw = "<user>Add two nums<assistant>```python\ndef add(a, b):\n    return a + b\n```<eos>"
    code = extract_python_code(raw)
    assert "def add" in code
    assert is_valid_python(code) is True
    assert is_valid_python("def broken(:") is False
