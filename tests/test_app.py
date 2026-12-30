import os, glob
import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["app.py"] + sorted(glob.glob(os.path.join(ROOT, "pages", "*.py")))


@pytest.mark.parametrize("page", PAGES)
def test_page_loads(page, sample_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PPL_EXPERIMENTS", str(tmp_path / "exp"))
    at = AppTest.from_file(os.path.join(ROOT, page) if not os.path.isabs(page) else page, default_timeout=120)
    at.session_state["data_dir"] = sample_dir
    at.run()
    assert not at.exception, at.exception


def test_backtest_button(sample_dir, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "2_전략_백테스트.py"), default_timeout=300)
    at.session_state["data_dir"] = sample_dir
    at.run()
    btn = [b for b in at.button if "백테스트 실행" in b.label][0]
    btn.click().run()
    assert not at.exception, at.exception
    assert "last" in at.session_state


def test_auto_sample_when_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PPL_AUTO_MARCAP", "0")          # CI에서 marcap 다운로드 생략
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    at.session_state["data_dir"] = str(tmp_path / "empty")
    at.run()
    assert not at.exception, at.exception
    assert os.path.isfile(tmp_path / "empty" / "sample" / "C.parquet")


def test_robustness_page_buttons(sample_dir, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "5_강건성_계좌결합.py"), default_timeout=600)
    at.session_state["data_dir"] = sample_dir
    at.run()
    for lab in ("배수 찾기", "스트레스 실행", "계좌 결합 실행"):
        btn = [b for b in at.button if lab in b.label][0]
        btn.click().run()
        assert not at.exception, (lab, at.exception)
    for k in ("fair", "stress", "combo"):
        assert k in at.session_state


def test_live_page(sample_dir, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "6_실전_신호.py"), default_timeout=600)
    at.session_state["data_dir"] = sample_dir
    at.run()
    [b for b in at.button if "오늘 신호 계산" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert "live" in at.session_state
    [b for b in at.button if "보유 종목 판정" in b.label][0].click().run()
    assert not at.exception, at.exception


def test_taa_page(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "7_자산배분_TAA.py"), default_timeout=600)
    at.run()
    [b for b in at.button if "가상 예시" in b.label][0].click().run()
    assert not at.exception, at.exception
    [b for b in at.button if b.label == "▶ 실행"][0].click().run()
    assert not at.exception, at.exception
    assert "taa_res" in at.session_state


def test_saved_strategy_with_preset_name_loads_saved_version(sample_dir, monkeypatch, tmp_path):
    """기본 프리셋 이름 그대로 저장한 전략을 불러오면 저장본이 나와야 한다 (프리셋으로 덮이면 안 됨)."""
    import ppl.presets as pr
    monkeypatch.setattr(pr, "STRAT_DIR", str(tmp_path))
    sp = pr.BUILTIN["v3 추세추종 (최종안)"]()
    sp["portfolio"]["max_pos"] = 7
    # 예전 버전처럼 프리셋 이름 그대로 저장된 파일
    import json, os
    with open(os.path.join(tmp_path, "v3 추세추종 (최종안).json"), "w", encoding="utf-8") as f:
        json.dump(sp, f, ensure_ascii=False)
    assert pr.load_strategy("v3 추세추종 (최종안)", user=True)["portfolio"]["max_pos"] == 7
    assert pr.load_strategy("v3 추세추종 (최종안)")["portfolio"]["max_pos"] == 30
    # 새로 저장하면 이름이 겹치지 않게 바뀐다
    saved = pr.save_strategy(sp)
    assert saved == "v3 추세추종 (최종안) (수정본)" and sp["name"] == saved
    assert pr.load_strategy(saved, user=True)["portfolio"]["max_pos"] == 7
    # 화면에서: [저장] 항목을 고르고 불러오기
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "2_전략_백테스트.py"), default_timeout=600)
    at.session_state["data_dir"] = sample_dir
    at.run()
    at.selectbox(key="pick_strategy").set_value("[저장] v3 추세추종 (최종안)").run()
    [b for b in at.button if b.label == "불러오기"][0].click().run()
    assert not at.exception and at.session_state["spec"]["portfolio"]["max_pos"] == 7


def test_sensitivity_tab(sample_dir, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "5_강건성_계좌결합.py"), default_timeout=900)
    at.session_state["data_dir"] = sample_dir
    at.run()
    [b for b in at.button if "민감도 점검" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert "sens" in at.session_state


def test_editor_highlights(sample_dir, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "2_전략_백테스트.py"), default_timeout=600)
    at.session_state["data_dir"] = sample_dir
    at.run()
    labels = [e.label for e in at.expander]
    assert any(l.startswith("★ 핵심 조건") for l in labels) and any("① 유니버스" in l and "★★" in l for l in labels)
    assert any("★★ 핵심" in c.label for c in at.checkbox)


def test_regime_combo_page(sample_dir, monkeypatch):
    """계좌 결합에서 '국면에 따라 비중 바꾸기'를 켜고 실행."""
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "5_강건성_계좌결합.py"), default_timeout=600)
    at.session_state["data_dir"] = sample_dir
    at.run()
    at.toggle(key="cw_reg").set_value(True).run()
    at.number_input(key="cwd.Jarvis v2 · Quality").set_value(0.0).run()
    [b for b in at.button if "계좌 결합 실행" in b.label][0].click().run()
    assert not at.exception, at.exception
    cb = at.session_state["combo"]
    assert cb["reg"] is not None and "국면" in cb["comb"].columns


def test_themes_page_add_and_save(sample_dir, monkeypatch, tmp_path):
    """테마 페이지: 종목 추가 → 저장(토큰 없으면 서버 임시 파일) → 현황 계산."""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("PPL_STRATEGY_TOKEN", raising=False)
    at = AppTest.from_file(os.path.join(ROOT, "pages", "8_테마_섹터.py"), default_timeout=300)
    at.session_state["data_dir"] = sample_dir
    at.run()
    assert not at.exception, at.exception
    at.text_input(key="th_new").set_value("시험테마").run()
    ms = at.multiselect(key="th_stocks")
    ms.set_value(ms.options[:3]).run()
    [b for b in at.button if b.label == "추가"][0].click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["themes_df"]) == 3
    [b for b in at.button if "테마 저장" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert os.path.isfile(os.path.join(sample_dir, "themes.csv"))


def test_themes_page_strategy_tab(sample_dir, monkeypatch):
    """테마 전략 탭: 테마 10개로 A·B 바스켓·백테스트, C(꾸준한 우상향) 신호 계산이 오류 없이 돈다."""
    import pandas as pd
    from ppl.data import load_dataset
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("PPL_STRATEGY_TOKEN", raising=False)
    ds = load_dataset("sample", sample_dir) if os.path.isdir(os.path.join(sample_dir, "sample")) else None
    codes = list(pd.read_parquet(os.path.join(sample_dir, os.listdir(sample_dir)[0], "c.parquet")).columns) if ds is None else list(ds.C.columns)
    rows = [{"테마": f"T{i}", "종목코드": c, "종목명": "", "편입일": "", "제외일": "", "비고": ""}
            for i in range(10) for c in codes[i * 4:(i + 1) * 4]]
    at = AppTest.from_file(os.path.join(ROOT, "pages", "8_테마_섹터.py"), default_timeout=300)
    at.session_state["data_dir"] = sample_dir
    at.run()
    at.session_state["themes_df"] = pd.DataFrame(rows)
    at.run()
    assert not at.exception, at.exception
    for k in ("A", "B"):
        at.radio(key="ts_kind").set_value(k).run()
        assert not at.exception, at.exception
    at.toggle(key="tw_only").set_value(False).run()
    assert not at.exception, at.exception
    at.selectbox(key="tw_pick").set_value("T3").run()
    assert not at.exception, at.exception
    at.radio(key="ts_kind").set_value("C").run()
    [b for b in at.button if b.label == "오늘 신호 계산"][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["ts_c_key"] is not None
