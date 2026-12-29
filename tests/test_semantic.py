from fgst.semantic import (
    canonicalize_extracted_answer,
    parse_extraction_output,
    verify_extracted_answer,
)


def test_parse_extraction_output_handles_json_and_fences():
    assert parse_extraction_output('{"answer": "C"}') == (True, "C", True)
    assert parse_extraction_output('```json\n{"answer": "New York"}\n```') == (True, "New York", True)
    assert parse_extraction_output('{"answer": ""}') == (True, "", False)


def test_canonicalize_extracted_answer_by_source():
    assert canonicalize_extracted_answer("openbookqa", "The correct answer is B.") == "B"
    assert canonicalize_extracted_answer("sciq", "Option D") == "D"
    assert canonicalize_extracted_answer("boolq", "Final answer: Yes") == "yes"
    assert canonicalize_extracted_answer("fever", "Not enough info") == "nei"
    assert canonicalize_extracted_answer("gsm8k", "Total = 1,240.") == "1240"
    assert canonicalize_extracted_answer("drop", "New York.") == "New York"


def test_verify_extracted_answer():
    assert verify_extracted_answer("openbookqa", "Option C", {"answer": "C"}) == (True, True)
    assert verify_extracted_answer("drop", "The answer is New York.", {"answer": "New York", "aliases": []}) == (True, True)
    assert verify_extracted_answer("sciq", "", {"answer": "A"}) == (False, False)
