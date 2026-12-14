from ds_system.critic import parse_critic_response


def test_critic_parser_accepts_structured_review():
    response = '{"summary":"Good baseline","risks":["small sample"],"recommendations":["collect more data"]}'
    assert parse_critic_response(response)["summary"] == "Good baseline"


def test_critic_parser_rejects_unstructured_or_incomplete_output():
    assert parse_critic_response("not json") is None
    assert parse_critic_response('{"summary":"missing arrays"}') is None
