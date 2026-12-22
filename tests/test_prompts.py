from company_supportbot.generation.prompts import RAG_SYSTEM_PROMPT


def test_rag_prompt_keeps_page_citations_out_of_answer():
    assert "(p." not in RAG_SYSTEM_PROMPT
    assert "Source citations are shown separately" in RAG_SYSTEM_PROMPT
