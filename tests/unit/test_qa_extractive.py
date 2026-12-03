from backend.app.retrieval.qa_extractive import best_evidence_span


def test_picks_segment_covering_question_words():
    evidences = ["htv tin tuc 60 giay. nhiet do hom nay 35 do c", "chào mừng quý vị"]
    assert best_evidence_span("Nhiệt độ hôm nay là bao nhiêu?", evidences) == "nhiet do hom nay 35 do c"


def test_quantity_questions_prefer_segments_with_digits():
    evidences = ["giá xăng tăng mạnh", "giá xăng ron 95 là 24000 đồng"]
    assert "24000" in best_evidence_span("Giá xăng là bao nhiêu?", evidences)


def test_looks_beyond_the_first_evidence_field():
    evidences = ["logo kênh", "", "", "ông nguyễn văn a phát biểu tại hội nghị"]
    assert best_evidence_span("Ai phát biểu tại hội nghị?", evidences).startswith("ông nguyễn văn a")


def test_long_segments_are_trimmed_around_the_match():
    filler = "x " * 80
    evidence = filler + "biển số 79h-6072 của xe tải"
    answer = best_evidence_span("Biển số xe tải là gì?", [evidence], max_chars=40)
    assert len(answer) <= 40 and "79h-6072" in answer


def test_no_evidence_returns_empty():
    assert best_evidence_span("Ai?", ["", "  "]) == ""


def test_periods_inside_numbers_do_not_split_the_span():
    from backend.app.retrieval.qa_extractive import best_evidence_span

    assert best_evidence_span("Giá xăng là bao nhiêu?", ["Giá xăng là 24.000 đồng. Tin khác."]) == "Giá xăng là 24.000 đồng"


def test_unrelated_digits_do_not_beat_a_relevant_segment():
    from backend.app.retrieval.qa_extractive import best_evidence_span

    answer = best_evidence_span("Giá xăng là bao nhiêu?", ["HTV 60 giây", "giá xăng hai mươi nghìn đồng"])
    assert answer == "giá xăng hai mươi nghìn đồng"
