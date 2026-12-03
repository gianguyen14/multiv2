from backend.app.retrieval.text_bm25 import TextEvidenceIndex, text_terms
from backend.app.retrieval.vi_text import syllables


def _index(*texts):
    return TextEvidenceIndex(syllables(text) for text in texts)


def _score(index, query, doc_id):
    return index.search(syllables(query)).get(doc_id, 0.0)


def test_terms_include_bigrams_and_digit_joins():
    terms = text_terms(["biển", "số", "79h", "6072"])
    assert "biển số" in terms and "79h6072" in terms
    assert "số79h" not in terms


def test_accented_query_matches_text_without_diacritics_but_not_other_accents():
    index = _index("htvo hd 06:30:11 giay", "bạn đọc")
    assert _score(index, "60 giây", 0) > 0.0
    assert _score(index, "bán", 1) == 0.0


def test_unaccented_query_matches_accented_text():
    index = _index("biển số xe", "trời mưa")
    assert _score(index, "bien so xe", 0) > 0.0


def test_long_true_caption_beats_short_junk():
    caption = ("cảnh sát giao thông kiểm tra xe tải mang biển số 79h-6072 "
               "trên quốc lộ 1a đoạn qua tỉnh khánh hòa chiều nay")
    index = _index(caption, "xe 1", "số 5", "thời tiết hôm nay")
    query = "biển số xe 79H-6072"
    assert _score(index, query, 0) > 2 * max(_score(index, query, 1), _score(index, query, 2))


def test_plate_matches_however_ocr_split_it():
    index = _index("biển số 79h-6072", "biển số 79h6072", "biển số 51g 1234")
    hits = index.search(syllables("79H6072"))
    assert hits.get(0, 0) > 0 and hits.get(1, 0) > 0 and 2 not in hits


def test_overlay_text_is_down_weighted_by_idf():
    overlay = "htv tin tức 60 giây"
    index = _index(*([overlay] * 20), "htv cháy rừng ở lâm đồng")
    weak = _score(index, "htv", 0)
    strong = _score(index, "cháy rừng", 20)
    assert strong > weak


def test_negation_is_a_search_term():
    index = _index("người không đội mũ bảo hiểm", "người đội mũ bảo hiểm", "trời nắng")
    hits = index.search(syllables("người không đội mũ bảo hiểm"))
    assert hits[0] > hits[1]


def test_scores_are_bounded_and_partial_matches_stay_low():
    index = _index("biển số xe 79h 6072", "xe máy", "trời nắng")
    hits = index.search(syllables("biển số xe 79h 6072"))
    assert all(0.0 < value <= 1.0 for value in hits.values())
    assert hits[1] < 0.3 < hits[0]


def test_empty_inputs():
    assert TextEvidenceIndex([]).search(["x"]) == {}
    assert _index("a").search([]) == {}


def test_index_of_empty_texts_does_not_divide_by_zero():
    index = TextEvidenceIndex([[], []])
    assert index.search(["x"]) == {}


def test_plate_split_into_three_fragments_still_matches_the_joined_query():
    from backend.app.retrieval.text_bm25 import TextEvidenceIndex

    index = TextEvidenceIndex([["50h", "052", "03"], ["tin", "khac"]])
    assert 0 in index.search(["50h05203"])
