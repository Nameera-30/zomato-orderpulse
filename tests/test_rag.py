import re

from orderpulse.rag.chunker import load_all_chunks

ID = re.compile(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?")


def test_policy_chunks() -> None:
    chunks = load_all_chunks()
    by_id = {c.clause_id: c for c in chunks}
    assert 40 <= len(chunks) <= 60
    assert all(ID.fullmatch(c.clause_id) for c in chunks)
    assert by_id["CX-REF-2.3"].max_credit_inr == 150
    assert by_id["GOLD-1.4"].max_credit_inr == 250
    assert by_id["GOLD-1.4"].section == "gold"