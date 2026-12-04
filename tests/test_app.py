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
