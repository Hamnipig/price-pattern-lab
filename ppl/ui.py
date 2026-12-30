"""Streamlit 공용 위젯·상태 관리."""
from __future__ import annotations
import copy, os, time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .data import list_datasets, load_dataset, make_sample_dataset, save_dataset, DATA_DIR
from .features import FeatureStore
from .strategy import GATES, TRIGGERS, RANK_FACTORS, EXITS, MARKETS, default_spec, BREADTH_KINDS, DEFAULT_BREADTH
from .presets import BUILTIN, delete_strategy, list_user_strategies, load_strategy

ACCENT = "#2f6fdf"
GREY = "#8a8f98"
FMT_PCT = {"CAGR", "변동성", "MDD", "벤치 CAGR", "연 알파", "평균 노출", "승률", "평균 이익", "평균 손실",
           "P80 노출", "최대 노출", "100% 초과일", "노출 환산 CAGR"}


# ---------------------------------------------------------------- 상태
def init_state():
    ss = st.session_state
    ss.setdefault("data_dir", DATA_DIR)
    ss.setdefault("dataset", None)
    ss.setdefault("spec", BUILTIN["v3 추세추종 (최종안)"]())
    ss.setdefault("spec_ver", 0)


def set_spec(spec):
    st.session_state["spec"] = copy.deepcopy(spec)
    st.session_state["spec_ver"] += 1


def _free_memory():
    """데이터셋을 새로 만들기 전에 캐시된 데이터·지표를 비운다 (웹 메모리 한도 초과로 앱이 멈추는 것 방지)."""
    import gc
    st.cache_resource.clear()
    st.cache_data.clear()
    gc.collect()


def _auto_snapshot_refresh(data_dir, name) -> bool:
    """비공개 저장소의 기준 파일이 새로 올라왔으면(매일 KRX 원본으로 다시 만듦) 받아서 바꾼다. 한 시간에 한 번 확인 (API 1건).
    바꿨거나 확인 결과 최신이면 True — 그때는 KRX OPEN API 직접 보충을 하지 않는다."""
    if name != "krx_marcap":
        return False
    from .datastore import fingerprint, get_token, remote_manifest, snapshot_info
    if not get_token():
        return False
    p = os.path.join(data_dir, name)
    mark = os.path.join(p, "_snapshot_checked")
    local = snapshot_info(p) or {}
    try:
        if os.path.exists(mark) and time.time() - os.path.getmtime(mark) < 3600:
            return "KRX OPEN API" in str(local.get("source", ""))
        man = remote_manifest(name)
        open(mark, "w").close()
        if fingerprint(man) == local.get("fingerprint"):
            return "KRX OPEN API" in str(local.get("source", ""))
        _free_memory()
        from .data import release_memory
        release_memory()
        from .marcap import ensure_web_dataset
        with st.spinner(f"새 기준 파일({man.get('end')}까지) 받는 중…"):
            ensure_web_dataset(data_dir, name, refresh=True, log=lambda *a: None)
        open(os.path.join(p, "_snapshot_checked"), "w").close()
        st.toast(f"데이터를 {man.get('end')}까지로 갱신했습니다.")
        return True
    except Exception as e:
        try:
            open(mark, "w").close()
        except OSError:
            pass
        st.warning(f"기준 파일 확인 실패({type(e).__name__}): {e}")
        return False


def _auto_krx_api(data_dir, name):
    """KRX OPEN API 인증키가 있으면, marcap에 아직 없는 최근 거래일을 한 시간에 한 번 확인해 덧붙인다."""
    if name not in ("krx_marcap", "kospi_marcap") or os.environ.get("PPL_AUTO_MARCAP", "1") == "0":
        return
    from .krx_api import get_key, append_days, _expected_days
    if not get_key():
        return
    p = os.path.join(data_dir, name)
    mark = os.path.join(p, "_krx_api_checked")
    try:
        if os.path.exists(mark) and time.time() - os.path.getmtime(mark) < 3600:
            return
        C_last = pd.read_parquet(os.path.join(p, "index.parquet")).index.max()
        if not _expected_days(pd.Timestamp(C_last)):
            open(mark, "w").close()
            return
        _free_memory()
        from .data import release_memory
        release_memory()
        with st.spinner("KRX OPEN API로 최근 거래일 자료를 확인하는 중…"):
            got = append_days(data_dir, name, log=lambda *a: None)
        open(mark, "w").close()
        if got:
            st.toast(f"KRX OPEN API로 {', '.join(got)} 자료를 채웠습니다 (기준 파일 이후 임시 자료).")
    except Exception as e:
        open(mark, "w").close()
        st.warning(f"KRX OPEN API 확인 실패({type(e).__name__}): {e}")


CACHE_SCHEMA = 3          # Dataset·FeatureStore 구조가 바뀌면 올린다 (서버에 남은 예전 캐시 무효화)


def _data_signature(data_dir: str, name: str) -> tuple:
    """데이터 폴더 파일 이름·수정 시각 — 데이터를 다시 만들면 캐시도 새로 만든다."""
    p = os.path.join(data_dir, name)
    try:
        return tuple(sorted((f, int(os.path.getmtime(os.path.join(p, f)))) for f in os.listdir(p) if f.endswith(".parquet")))
    except OSError:
        return ()


@st.cache_resource(show_spinner="데이터와 지표 캐시를 준비하는 중…", max_entries=1)   # 메모리 보호: 한 번에 데이터셋 1개만
def _store(data_dir: str, name: str, sig: tuple, schema: int) -> FeatureStore:
    return FeatureStore(load_dataset(name, data_dir))


def get_store(data_dir: str, name: str) -> FeatureStore:
    fs = _store(data_dir, name, _data_signature(data_dir, name), CACHE_SCHEMA)
    if type(fs) is not FeatureStore:
        # 코드가 다시 읽힌 뒤(_hotreload), 아직 예전 코드로 돌던 다른 세션이 예전 클래스 객체를 캐시에 다시 넣은 경우
        _store.clear()
        import gc
        gc.collect()
        fs = _store(data_dir, name, _data_signature(data_dir, name), CACHE_SCHEMA)
    return fs


def _no_token_hint():
    from .datastore import get_token
    return ("'데이터' 페이지에서 다시 시도하세요." if get_token() else
            "Streamlit secrets에 PPL_DATA_TOKEN(비공개 데이터 저장소 읽기 토큰)이 없습니다. '데이터' 페이지의 안내를 보세요.")


def sidebar_dataset():
    init_state()
    ss = st.session_state
    with st.sidebar:
        st.markdown("### 데이터셋")
        ss["data_dir"] = st.text_input("데이터 폴더", ss["data_dir"], help="환경변수 PPL_DATA로 기본값 지정")
        names = list_datasets(ss["data_dir"])
        web = os.path.join(ss["data_dir"], "krx_marcap")
        from .marcap import needs_rebuild
        if "krx_marcap" in names and os.environ.get("PPL_AUTO_MARCAP", "1") != "0" and needs_rebuild(web):
            # 예전 형식 웹 데이터셋 → 새 형식으로 다시 만든다 (marcap.FORMAT_VERSION)
            try:
                from .marcap import ensure_web_dataset
                _free_memory()
                with st.spinner("데이터 형식이 바뀌어 marcap 데이터셋을 다시 만드는 중… (한 번만, 1~2분)"):
                    ensure_web_dataset(ss["data_dir"], log=lambda *a: None)
            except Exception as e:
                st.warning(f"데이터셋 갱신 실패({type(e).__name__}). 시가총액·시점별 시장 없이 계속합니다.")
        if names == ["sample"] and os.environ.get("PPL_AUTO_MARCAP", "1") != "0" and not ss.get("_auto_retry_done"):
            # 예전에 자동 수집이 실패해 합성 샘플만 남은 경우: 세션마다 한 번 실제 데이터 생성을 다시 시도
            ss["_auto_retry_done"] = True
            try:
                from .marcap import ensure_web_dataset
                _free_memory()
                with st.spinner("실제 시장 데이터를 받는 중… (비공개 저장소 기준 파일, 1분 안팎)"):
                    ensure_web_dataset(ss["data_dir"], log=lambda *a: None)
                names = list_datasets(ss["data_dir"])
                ss["dataset"] = "krx_marcap"
            except Exception as e:
                st.warning(f"실제 데이터 받기 실패({type(e).__name__}). " + _no_token_hint())
        if not names:
            # 데이터가 없을 때(웹 첫 실행·잠자기 후 재시작): 공개 marcap으로 KOSPI 데이터셋을 자동 생성
            try:
                if os.environ.get("PPL_AUTO_MARCAP", "1") == "0":
                    raise RuntimeError("자동 수집 꺼짐(PPL_AUTO_MARCAP=0)")
                from .marcap import ensure_web_dataset
                _free_memory()
                with st.spinner("실제 시장 데이터를 받는 중… (비공개 저장소 기준 파일, 1분 안팎)"):
                    ensure_web_dataset(ss["data_dir"], log=lambda *a: None)
            except Exception as e:                       # 네트워크 불가 등 → 합성 샘플
                st.warning(f"실제 데이터 받기 실패({type(e).__name__}). 합성 샘플 데이터로 대신합니다. " + _no_token_hint())
                try:
                    save_dataset(make_sample_dataset(), ss["data_dir"])
                except OSError:
                    pass
            names = list_datasets(ss["data_dir"])
        if not names:
            st.warning("데이터셋이 없습니다. '데이터' 페이지에서 데이터셋 zip을 올리세요.")
            return None
        if ss["dataset"] not in names:
            real = [n for n in names if n != "sample"]
            ss["dataset"] = "krx_marcap" if "krx_marcap" in names else (real or names)[0]
        ss["dataset"] = st.selectbox("사용할 데이터셋", names, index=names.index(ss["dataset"]))
        if not _auto_snapshot_refresh(ss["data_dir"], ss["dataset"]):
            _auto_krx_api(ss["data_dir"], ss["dataset"])
        if ss["dataset"] == "sample":
            st.error("⚠️ 합성 샘플 데이터입니다 (가상 종목 180개, 실제 시장 아님). 결과를 투자 판단에 쓰지 마세요. "
                     "'데이터' 페이지에서 marcap 데이터셋을 만들고 위에서 krx_marcap을 고르세요.")
        st.caption(f"현재 전략: **{ss['spec']['name']}**")
        from .data import low_memory_mode
        if low_memory_mode():
            st.caption("저메모리 모드(float32): 메모리 한도가 작은 서버라 지표를 절반 크기로 저장합니다. "
                       "PC 결과와 연 수익률이 ±0.2%p 정도 다를 수 있습니다.")
    if ss["dataset"] == "sample":
        st.warning("⚠️ 지금 데이터셋은 **합성 샘플**(실제 시장이 아닌 가상 데이터)입니다. 왼쪽 '사용할 데이터셋'에서 krx_marcap을 고르세요.")
    return get_store(ss["data_dir"], ss["dataset"])


def require_store():
    fs = sidebar_dataset()
    if fs is None:
        st.stop()
    return fs


# ---------------------------------------------------------------- 입력 위젯
def _num(label, val, meta, key, help=None):
    if len(meta) < 4:
        return st.checkbox(label, bool(val), key=key, help=help)
    _, lo, hi, step = meta
    if isinstance(step, int) and not isinstance(step, bool):
        v = int(round(val)) if val is not None else int(lo)
        return int(st.number_input(label, int(lo), int(max(hi, v)), v, int(step), key=key, help=help))
    v = float(val) if val is not None else float(lo)
    return float(st.number_input(label, float(min(lo, v)), float(max(hi, v)), v, float(step), key=key, help=help,
                                 format="%.4f" if step < 0.01 else "%.2f"))


def _block_params(params_meta, blk, kp):
    cols = st.columns(max(1, len(params_meta)))
    for j, (p, meta) in enumerate(params_meta.items()):
        with cols[j]:
            blk[p] = _num(p, blk.get(p, meta[0]), meta, f"{kp}.{p}")


def strategy_editor(spec: dict, markets: list[str]):
    """스펙 dict를 그 자리에서 수정한다."""
    v = st.session_state["spec_ver"]
    k = lambda s: f"e{v}.{s}"
    spec["name"] = st.text_input("전략 이름", spec["name"], key=k("name"))
    from .insights import KEY, strategy_kind, key_paths
    kind = strategy_kind(spec)
    kp = key_paths(spec)

    def star(*paths, prefix=None):
        lv = max([kp[p][0] for p in kp if p in paths or (prefix and p.startswith(prefix))] or [0])
        return {3: "  ★★", 2: "  ★"}.get(lv, "")

    def badge(path):
        if path not in kp:
            return ""
        return ":orange-background[★★ 핵심] " if kp[path][0] == 3 else ":blue-background[★ 중요] "

    with st.expander(f"★ 핵심 조건 — {'추세추종' if kind == 'trend' else '역추세'} 전략에서 CAGR·MDD를 크게 바꾸는 것", expanded=False):
        st.caption("학술 연구 · 강의 자료 · 이 대시보드의 실데이터 점검을 종합해 골랐습니다. 편집기에서 ★★(핵심)·★(중요)로 표시됩니다. "
                   "현재 전략에서 실제 영향은 '강건성 · 계좌 결합 → ④ 핵심 조건 민감도'로 확인하세요.")
        for it in sorted(KEY[kind], key=lambda x: -x["level"]):
            st.markdown(f"{'★★' if it['level'] == 3 else '★'} **{it['area']}** — {it['what']}  \n"
                        f"<small>영향: {it['effect']} · {it['why']}<br>근거: {it['src']}</small>", unsafe_allow_html=True)

    with st.expander("① 유니버스 · 시장 국면" + star("regime", "universe"), expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        spec["universe"]["tv_min_eok"] = c1.number_input("20일 평균 거래대금 하한(억원)", 0.0, 10000.0,
                                                        float(spec["universe"]["tv_min_eok"]), 10.0, key=k("tv"))
        spec["universe"]["common_only"] = c2.checkbox("보통주만 (코드 끝자리 0)", spec["universe"]["common_only"], key=k("common"))
        spec["universe"]["markets"] = st.multiselect(badge("universe") + "대상 시장", markets, default=[m for m in (spec["universe"].get("markets") or markets) if m in markets],
                                                     key=k("mkts")) or None
        spec["universe"]["exclude_admin"] = c2.checkbox("관리종목·투자주의환기 제외", spec["universe"].get("exclude_admin", True),
                                                        key=k("admin"), help="데이터셋에 admin.parquet가 있을 때만 적용")
        u = spec["universe"]
        c5, c6, c7 = st.columns(3)
        u["top_cap"] = int(c5.number_input("전일 시가총액 상위 N (0=미사용)", 0, 3000, int(u.get("top_cap") or 0), 50, key=k("tcap"),
                                           help="t−1 시가총액 순위. 시가총액 자료(CAP)가 있는 데이터셋에서만 적용"))
        u["top_tv"] = int(c6.number_input("전일 20일 평균 거래대금 상위 N (0=미사용)", 0, 3000, int(u.get("top_tv") or 0), 50, key=k("ttv"),
                                          help="두 순위를 모두 쓰면 교집합 (강의: 시총300 ∩ 거래대금300)"))
        ex_txt = c7.text_input("제외 종목코드 (쉼표 구분)", ", ".join(u.get("exclude") or []), key=k("excl"),
                               help="강건성 점검용: 특정 종목을 유니버스에서 뺀다 (예: A006740)")
        u["exclude"] = [x.strip() for x in ex_txt.split(",") if x.strip()]
        spec["regime"]["on"] = c3.checkbox(badge("regime") + "국면 필터 사용", spec["regime"]["on"], key=k("reg_on"),
                                           help="지수 종가 > N일 이동평균일 때만 신규 매수")
        spec["regime"]["ma"] = int(c4.number_input("국면 이동평균(일)", 20, 400, int(spec["regime"]["ma"]), 10, key=k("reg_ma")))
        src = ["own", "KOSPI"]
        spec["regime"]["source"] = st.radio("국면 판정 지수", src, index=src.index(spec["regime"].get("source", "own")),
                                            format_func=lambda x: "시장별 자기 지수 (KOSPI200 / KOSDAQ150)" if x == "own" else "모든 종목에 KOSPI 지수",
                                            horizontal=True, key=k("reg_src"))
        spec["regime"]["exit_all"] = st.checkbox("국면 이탈 시 보유 종목도 전량 매도", bool(spec["regime"].get("exit_all", False)),
                                                 key=k("reg_exit"), disabled=not spec["regime"]["on"],
                                                 help="끄면 국면 필터는 신규 매수만 막는다. 켜면 지수가 이동평균 아래로 내려간 다음 날 보유 종목을 모두 판다.")

    with st.expander("①-2 시장 폭 (Breadth) — 국면 필터 / 노출 조절" + star("breadth"), expanded=False):
        b = spec.setdefault("breadth", dict(DEFAULT_BREADTH))
        for kk, vv in DEFAULT_BREADTH.items():
            b.setdefault(kk, vv)
        b["on"] = st.checkbox(badge("breadth") + "시장 폭 사용", b["on"], key=k("b_on"),
                              help="종목을 한 표씩 세는 bottom-up 지표. 강의 4강·시장폭 리서치의 정의를 따릅니다.")
        if b["on"]:
            kinds = list(BREADTH_KINDS)
            b["kind"] = st.selectbox("지표", kinds, index=kinds.index(b["kind"]), format_func=lambda x: BREADTH_KINDS[x],
                                     key=k("b_kind"))
            c = st.columns(4)
            if b["kind"] in ("trend", "trend_pos"):
                b["fast"] = int(c[0].number_input("MA 빠름", 5, 120, int(b["fast"]), 5, key=k("b_f")))
                b["slow"] = int(c[1].number_input("MA 느림", 10, 250, int(b["slow"]), 5, key=k("b_s")))
            elif b["kind"] == "above_ma":
                b["ma_n"] = int(c[0].number_input("N일선", 10, 300, int(b["ma_n"]), 10, key=k("b_man")))
            elif b["kind"] == "hi_lo":
                b["hl_n"] = int(c[0].number_input("신고가·신저가 기간(일)", 20, 252, int(b["hl_n"]), 10, key=k("b_hl")))
            b["smooth"] = int(c[2].number_input("평활 이동평균(일, 1=없음)", 1, 60, int(b["smooth"]), 1, key=k("b_sm")))
            b["universe"] = c[3].radio("집계 대상", ["all", "liquid"], index=["all", "liquid"].index(b["universe"]),
                                       format_func=lambda x: "보통주 전체" if x == "all" else "전략 유니버스 (시장·시총·거래대금 조건 포함)",
                                       key=k("b_u"))
            b["source"] = st.radio("어느 시장의 폭으로 판정?", ["own", "KOSPI"], index=["own", "KOSPI"].index(b.get("source", "own")),
                                   format_func=lambda x: "종목이 속한 시장" if x == "own" else "모두 KOSPI 폭", horizontal=True, key=k("b_src"))
            b["mode"] = st.radio("사용 방식", ["gate", "scale"], index=["gate", "scale"].index(b["mode"]),
                                 format_func=lambda x: "국면 필터 (폭이 나쁘면 신규 매수 중단)" if x == "gate" else "노출 조절 (폭 분위수에 비례해 총 노출 한도 축소)",
                                 horizontal=True, key=k("b_mode"))
            c = st.columns(4)
            if b["mode"] == "gate":
                b["rule"] = c[0].radio("임계값 기준", ["quantile", "level"], index=["quantile", "level"].index(b["rule"]),
                                       format_func=lambda x: "확장 윈도우 분위수" if x == "quantile" else "절대 수준(%)", key=k("b_rule"))
                q = b["rule"] == "quantile"
                if q and abs(b["off_below"]) > 1:
                    b["off_below"], b["on_above"] = 0.2, 0.2
                b["off_below"] = c[1].number_input("이 값 이하면 꺼짐", -100.0, 100.0, float(b["off_below"]), 0.05 if q else 5.0, key=k("b_off"),
                                                   help="분위수 기준이면 0~1 (예: 0.2 = 하위 20%)")
                b["on_above"] = c[2].number_input("꺼진 뒤 이 값 이상이면 다시 켜짐", -100.0, 100.0, float(b["on_above"]), 0.05 if q else 5.0,
                                                  key=k("b_on_th"), help="꺼짐 기준보다 크게 두면 히스테리시스로 휩쏘를 줄입니다")
                b["exit_all"] = c[3].checkbox("꺼지면 보유 종목도 매도", b["exit_all"], key=k("b_exit"))
            else:
                b["scale_lo"] = c[0].number_input("노출 0%가 되는 분위수", 0.0, 1.0, float(b["scale_lo"]), 0.05, key=k("b_lo"))
                b["scale_hi"] = c[1].number_input("노출 100%가 되는 분위수", 0.0, 1.0, float(b["scale_hi"]), 0.05, key=k("b_hi"))
                b["scale_floor"] = c[2].number_input("최소 노출", 0.0, 1.0, float(b.get("scale_floor", 0.0)), 0.05, key=k("b_fl"))
                b["trim"] = st.checkbox("보유분도 한도까지 줄이기", bool(b.get("trim")), key=k("b_trim"),
                                        help="끄면 신규·추가 매수 한도만 줄입니다. 켜면 총 노출이 한도를 넘는 만큼 보유 종목을 같은 비율로 "
                                             "다음 날 일부 매도합니다 (고노출 상태에서의 급락 위험을 직접 줄이는 장치).")
            b["min_obs"] = int(c[3].number_input("분위수 계산 최소 관측일", 60, 1000, int(b["min_obs"]), 21, key=k("b_mo")))

    with st.expander("② 필수 관문 (Gate) — 모두 만족해야 후보" + star(prefix="gates."), expanded=True):
        scopes = ["ALL"] + [m for m in MARKETS if m in markets]
        tabs = st.tabs(["공통" if s == "ALL" else f"{s} 전용" for s in scopes])
        for tab, scope in zip(tabs, scopes):
            with tab:
                spec["gates"].setdefault(scope, {})
                for gk, meta in GATES.items():
                    blk = spec["gates"][scope].get(gk) or {"on": False, **{p: m[0] for p, m in meta["params"].items()}}
                    on = st.checkbox(f"{badge('gates.' + gk)}**{meta['label']}** — {meta['desc']}", blk.get("on", False),
                                     key=k(f"g.{scope}.{gk}"), help=kp.get("gates." + gk, (0, None))[1])
                    blk["on"] = on
                    if on:
                        _block_params(meta["params"], blk, k(f"g.{scope}.{gk}"))
                    if on or gk in spec["gates"][scope]:
                        spec["gates"][scope][gk] = blk

    with st.expander("③ 진입 트리거 (시장별)" + star("trigger"), expanded=True):
        cols = st.columns(len([m for m in MARKETS if m in markets]) or 1)
        for col, m in zip(cols, [m for m in MARKETS if m in markets]):
            with col:
                t = spec["trigger"][m]
                types = list(TRIGGERS)
                typ = st.selectbox(f"{m} 트리거", types, index=types.index(t["type"]),
                                   format_func=lambda x: TRIGGERS[x]["label"], key=k(f"t.{m}.type"))
                if typ != t["type"]:
                    t = {"type": typ, **{p: mm[0] for p, mm in TRIGGERS[typ]["params"].items()}}
                st.caption(TRIGGERS[typ]["desc"])
                for p, meta in TRIGGERS[typ]["params"].items():
                    t[p] = _num(p, t.get(p, meta[0]), meta, k(f"t.{m}.{typ}.{p}"))
                spec["trigger"][m] = t

    with st.expander("④ 동시 신호 순위 (요인 백분위 가중합)", expanded=False):
        w = spec["rank"]["weights"]
        cols = st.columns(4)
        for j, (fk, meta) in enumerate(RANK_FACTORS.items()):
            with cols[j % 4]:
                w[fk] = float(st.number_input(meta["label"], 0.0, 5.0, float(w.get(fk, 0.0)), 0.1, key=k(f"r.{fk}")))
                if meta["n"]:
                    spec["rank"]["params"][fk] = int(st.number_input(f"{fk} 기간", 1, 252,
                                                                     int(spec["rank"]["params"].get(fk, meta["n"])), 1,
                                                                     key=k(f"rp.{fk}")))
        spec["rank"]["weights"] = {a: b for a, b in w.items() if b}

    with st.expander("⑤ 청산 (하나라도 해당하면 다음 날 매도)" + star(prefix="exits"), expanded=True):
        for ek, meta in EXITS.items():
            blk = spec["exits"][ek]
            xb = badge("exits." + ek) or (badge("exits.trailing_atr") if ek in ("ma_break", "trend_break") and kind == "trend" else "") \
                or (badge("exits.ma_revert") if ek == "time_stop" and kind == "mean_reversion" else "")
            blk["on"] = st.checkbox(f"{xb}**{meta['label']}** — {meta['desc']}", blk["on"], key=k(f"x.{ek}"),
                                    help=kp.get("exits." + ek, (0, None))[1])
            if blk["on"]:
                _block_params(meta["params"], blk, k(f"x.{ek}"))

    with st.expander("⑥ 비중 · 포트폴리오 한도" + star("sizing"), expanded=False):
        s, p = spec["sizing"], spec["portfolio"]
        methods = ["risk", "atr_inverse", "equal", "nav_pct"]
        lab = {"risk": "위험예산 (손절폭 기준)", "atr_inverse": "ATR 역가중 (모델2 공식)", "equal": "동일 비중",
               "nav_pct": "NAV 대비 고정 진입 (강의 Q·P·I)"}
        s["method"] = st.radio("비중 방식", methods, index=methods.index(s["method"]), format_func=lab.get,
                               horizontal=True, key=k("sz"))
        c = st.columns(4)
        if s["method"] == "risk":
            s["risk_per_trade"] = c[0].number_input("종목당 위험예산(NAV 비율)", 0.0005, 0.05, float(s["risk_per_trade"]), 0.0005, format="%.4f", key=k("rpt"),
                                                    help="w = min(상한, 위험예산 ÷ (k·ATR/P)). k는 추적손절 k (꺼져 있으면 아래 값)")
            s["stop_k"] = c[1].number_input("손절폭 k (추적손절 꺼짐 시)", 0.5, 10.0, float(s.get("stop_k", 2.5)), 0.25, key=k("stopk"))
        elif s["method"] == "atr_inverse":
            s["atr_target"] = c[0].number_input("목표값 (w = 목표 ÷ ATR/P)", 0.0005, 0.05, float(s["atr_target"]), 0.0005, format="%.4f", key=k("atrt"))
        elif s["method"] == "nav_pct":
            s["nav_pct"] = c[0].number_input("1건당 진입 비중 (NAV 대비)", 0.005, 1.0, float(s.get("nav_pct", 0.04)), 0.0001, format="%.4f", key=k("navp"),
                                             help="Jarvis v2 (강의 6·7강 사양): Quality 24.76% · Power 19.57% · Impulse 17.51%")
        else:
            s["w_equal"] = c[0].number_input("종목 비중", 0.005, 0.5, float(s["w_equal"]), 0.005, key=k("weq"))
        if s["method"] != "nav_pct":
            s["w_cap"] = c[2].number_input("종목 비중 상한", 0.005, 0.5, float(s["w_cap"]), 0.005, key=k("wcap"))
        s["scale"] = c[3].number_input("진입 비중 배수", 0.1, 5.0, float(s.get("scale", 1.0)), 0.01, key=k("scale"),
                                       help="모든 진입 비중에 곱한다. '노출 맞추기' 도구가 이 값을 찾아 준다")
        c = st.columns(4)
        p["max_pos"] = int(c[0].number_input("최대 종목 수", 1, 200, int(p["max_pos"]), 1, key=k("mp")))
        p["max_gross"] = c[1].number_input("총 노출 상한 (신규 매수 기준)", 0.1, 3.0, float(p["max_gross"]), 0.05, key=k("mg"),
                                           help="1 초과면 차입 허용 (음수 현금에 차입금리 부과). 강의: 한도 200%")
        p["kosdaq_cap"] = c[2].number_input("KOSDAQ 합계 상한", 0.0, 3.0, float(p.get("kosdaq_cap", 1.0)), 0.05, key=k("kq"))
        sm = c[3].number_input("업종당 최대 종목 (0=제한 없음)", 0, 50, int(p.get("sector_max") or 0), 1, key=k("sm"))
        p["sector_max"] = int(sm) or None
        pc = st.number_input("종목당 비중 상한 (0=없음) — 넘으면 다음 날 상한까지 일부 매도", 0.0, 1.0, float(p.get("pos_cap") or 0.0), 0.05,
                             key=k("pcap"), help="상승으로 커진 종목의 집중을 막는다. 공모펀드 규제(동일종목 10%, 조건부 25%) 대응 점검용")
        p["pos_cap"] = float(pc) or 0.0
        py = spec.setdefault("pyramid", {"on": False, "min_days": 10, "lookback": 10, "use_high": True, "add_frac": 0.5, "max_adds": 1})
        py["on"] = st.checkbox("**피라미딩** (7·8강) — 보유 n일 이상 & 종가가 직전 m일 고가 돌파 시 원 진입의 일정 비율 추가", py.get("on", False), key=k("py"))
        if py["on"]:
            c = st.columns(5)
            py["min_days"] = int(c[0].number_input("최소 보유일", 1, 120, int(py["min_days"]), 1, key=k("py_d")))
            py["lookback"] = int(c[1].number_input("돌파 기준 기간", 2, 120, int(py["lookback"]), 1, key=k("py_l")))
            py["use_high"] = c[2].checkbox("고가 기준 (끄면 종가)", py.get("use_high", True), key=k("py_h"))
            py["add_frac"] = c[3].number_input("추가 비율 (원 진입 대비)", 0.1, 2.0, float(py["add_frac"]), 0.1, key=k("py_f"))
            py["max_adds"] = int(c[4].number_input("최대 추가 횟수", 1, 5, int(py.get("max_adds", 1)), 1, key=k("py_n")))
            py["require_profit"] = st.checkbox("수익 중일 때만 추가 (종가 > 평균 매입가)", bool(py.get("require_profit")), key=k("py_p"),
                                               help="손실 중인 포지션에 물타기가 되는 것을 막는 구조적 조건")
            st.caption("강의 설정: 10거래일 · 직전 10일 고가 · 50% · 1회, 평균 노출 유지를 위해 진입 비중 배수 0.87")
            _ex = spec.get("exits", {})
            _quick = [lab for key, lab in (("ma_revert", "n일선 회복 청산"), ("rsi_above", "RSI 상향 청산"), ("take_profit_pct", "목표 수익 청산"))
                      if _ex.get(key, {}).get("on")]
            _ts = _ex.get("time_stop", {})
            if _quick:
                st.warning(f"이 전략의 {', '.join(_quick)}은(는) 주가가 반등하면 바로 매도 신호를 냅니다. 추가매수 조건(직전 고가 돌파)이 "
                           "맞는 날에는 이미 매도 신호가 먼저 나 있어 **피라미딩이 작동하지 않습니다** (눌림매수형 전략은 추가매수 0건).")
            elif _ts.get("on") and int(_ts.get("days", 999)) <= int(py.get("min_days", 10)):
                st.warning(f"보유 기간 상한({int(_ts['days'])}일)이 추가매수 최소 보유일({int(py.get('min_days', 10))}일)보다 짧거나 같아 "
                           "추가매수가 거의 일어나지 않습니다.")

        from .strategy import DEFAULT_INDEX_SHORT, INDEX_SHORT_CONFIRM, INDEX_SHORT_MODES, INDEX_SHORT_RULES
        hs = spec.setdefault("index_short", dict(DEFAULT_INDEX_SHORT))
        for _k, _v in DEFAULT_INDEX_SHORT.items():
            hs.setdefault(_k, _v if _k != "mode" else "low_exposure")    # 예전에 저장한 전략은 노출 기준 방식
        hs["on"] = st.checkbox("**지수 숏 (롱숏)** — 조건을 만족한 다음 날부터 지수를 NAV의 일정 비율 숏", bool(hs.get("on")), key=k("hs"),
                               help="지수 선물·인버스 ETF처럼 매일 재조정되는 숏으로 계산. 롱 종목 비중은 그대로 두고 숏 손익만 더한다.")
        if hs["on"]:
            modes = list(INDEX_SHORT_MODES)
            hs["mode"] = st.radio("숏을 거는 때", modes, modes.index(hs.get("mode", "trend")), format_func=INDEX_SHORT_MODES.get,
                                  horizontal=True, key=k("hs_m"))
            c = st.columns(3)
            if hs["mode"] == "trend":
                rules = [r for r in INDEX_SHORT_RULES if r != "none"]
                hs["rule"] = c[0].selectbox("지수 하락 추세 조건", rules, rules.index(hs.get("rule", "ma60_down")) if hs.get("rule") in rules else 0,
                                            format_func=INDEX_SHORT_RULES.get, key=k("hs_r"))
                hs["min_exposure"] = float(c[1].number_input("롱 노출이 이 이상일 때만", 0.0, 2.0, float(hs.get("min_exposure", 0.5)), 0.05,
                                                             key=k("hs_e"), help="0이면 롱 노출과 무관하게 지수 추세만 본다"))
            else:
                hs["below"] = float(c[0].number_input("롱 노출이 이보다 낮으면", 0.05, 1.0, float(hs.get("below", 0.3)), 0.05, key=k("hs_b")))
                opts = list(INDEX_SHORT_CONFIRM)
                hs["confirm"] = c[1].selectbox("추가 조건", opts, opts.index(hs.get("confirm", "none")) if hs.get("confirm") in opts else 0,
                                               format_func=INDEX_SHORT_CONFIRM.get, key=k("hs_c"))
            hs["size"] = float(c[2].number_input("숏 크기 (NAV 대비)", 0.05, 1.0, float(hs.get("size", 0.2)), 0.05, key=k("hs_s")))
            c2 = st.columns(3)
            hs["index"] = c2[0].selectbox("숏 지수", ["KOSPI", "KOSDAQ"], 0 if hs.get("index", "KOSPI") == "KOSPI" else 1,
                                          format_func={"KOSPI": "코스피 200", "KOSDAQ": "코스닥 150"}.get, key=k("hs_i"))
            hs["fee_year"] = float(c2[1].number_input("숏 유지 비용 (연)", 0.0, 0.05, float(hs.get("fee_year", 0.01)), 0.0025,
                                                      format="%.4f", key=k("hs_f"), help="인버스 ETF 보수·선물 롤 비용 근사"))
            hs["trade_cost"] = float(c2[2].number_input("숏 크기 변경 비용 (편도)", 0.0, 0.01, float(hs.get("trade_cost", 0.0005)), 0.0001,
                                                        format="%.4f", key=k("hs_t")))
            st.caption("검증(Quality+보완, KRX 2017~2026): 지수 이평선 하락만 보고 숏하면 손해(조건 중 지수가 오히려 반등). "
                       "롱을 들고 있을 때(노출 ≥ 50%)로 한정한 '60일선 아래 & 60일선 하락'은 표본 내·외 모두 소폭 개선. "
                       "'롱 노출이 낮을 때' 방식은 성과를 낮췄다.")

    with st.expander("⑦ 체결 · 비용 · 기간" + star("costs"), expanded=False):
        x, co, per = spec["execution"], spec["costs"], spec["period"]
        c = st.columns(3)
        x["price"] = c[0].radio("체결가 (t+1)", ["O", "HLC3"], index=["O", "HLC3"].index(x["price"]),
                                format_func=lambda a: "시가" if a == "O" else "(고+저+종)/3", horizontal=True, key=k("px"),
                                help="시가 자료가 없는 데이터셋은 자동으로 HLC3")
        gap_on = c[1].checkbox("갭 추격 금지", x.get("gap_max") is not None, key=k("gapon"))
        x["gap_max"] = c[2].number_input("허용 갭(신호 종가 대비)", 0.0, 0.3, float(x.get("gap_max") or 0.07), 0.01, key=k("gap")) if gap_on else None
        c = st.columns(5)
        co["commission"] = c[0].number_input("수수료(편도)", 0.0, 0.01, float(co["commission"]), 0.00005, format="%.5f", key=k("com"))
        co["tax_KOSPI"] = c[1].number_input("매도세 KOSPI", 0.0, 0.01, float(co["tax_KOSPI"]), 0.0001, format="%.4f", key=k("tk"))
        co["tax_KOSDAQ"] = c[2].number_input("매도세 KOSDAQ", 0.0, 0.01, float(co["tax_KOSDAQ"]), 0.0001, format="%.4f", key=k("tq"))
        co["slip_KOSPI"] = c[3].number_input("슬리피지 KOSPI(편도)", 0.0, 0.02, float(co["slip_KOSPI"]), 0.00025, format="%.5f", key=k("sk"))
        co["slip_KOSDAQ"] = c[4].number_input("슬리피지 KOSDAQ(편도)", 0.0, 0.02, float(co["slip_KOSDAQ"]), 0.00025, format="%.5f", key=k("sq"))
        co["borrow_rate"] = st.number_input("차입금리 (연, 총 노출 100% 초과분)", 0.0, 0.2, float(co.get("borrow_rate", 0.04)), 0.005,
                                            format="%.3f", key=k("brw"))
        c = st.columns(3)
        per["start"] = str(c[0].date_input("시작일", pd.Timestamp(per["start"]), key=k("st")))
        end_on = c[1].checkbox("종료일 지정", per.get("end") is not None, key=k("endon"))
        per["end"] = str(c[1].date_input("종료일", pd.Timestamp(per["end"] or "2026-12-31"), key=k("en"))) if end_on else None
        per["is_end"] = str(c[2].date_input("표본 내(IS) 마지막 날", pd.Timestamp(per["is_end"]), key=k("ise"),
                                            help="이 날까지 = 표본 내(선택용), 이후 = 표본 외(확인용)"))
    return spec


def strategy_picker():
    opts = list(BUILTIN) + [f"[저장] {n}" for n in list_user_strategies()]
    c1, c2, c3 = st.columns([3, 1, 1])
    pick = c1.selectbox("불러올 전략", opts, key="pick_strategy")
    user = pick.startswith("[저장] ")
    name = pick[len("[저장] "):] if user else pick
    if c2.button("불러오기", width="stretch"):
        set_spec(load_strategy(name, user=user))
        st.rerun()
    if c3.button("🗑 삭제", width="stretch", disabled=not user,
                 help="직접 저장한 전략([저장])만 지울 수 있습니다. 기본 제공 전략은 목록에서 빼려면 요청해 주세요(코드 수정)."):
        st.session_state["_del_pick"] = name
    if st.session_state.get("_del_pick") and st.session_state["_del_pick"] == name and user:
        st.warning(f"저장한 전략 **{name}** 을(를) 지웁니다. 비공개 저장소에 보관 중이면 저장소 이력에서만 복원할 수 있습니다 "
                   "(필요하면 먼저 불러와서 'JSON 내려받기'로 보관).")
        d1, d2 = st.columns(2)
        if d1.button("삭제 확인", type="primary", width="stretch"):
            delete_strategy(name)
            from .presets import REMOTE
            if REMOTE["error"]:
                st.session_state["_save_msg"] = f"⚠ 비공개 저장소에서 지우지 못했습니다({REMOTE['error']})."
            st.session_state.pop("_del_pick", None)
            st.session_state.pop("pick_strategy", None)
            st.toast(f"'{name}' 삭제됨")
            st.rerun()
        if d2.button("취소", width="stretch"):
            st.session_state.pop("_del_pick", None)
            st.rerun()


# ---------------------------------------------------------------- 출력
def fmt_metrics(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[k] = "–"
        elif k in FMT_PCT:
            out[k] = f"{v:.1%}"
        else:
            out[k] = f"{v:,.2f}"
    return out


def metric_cards(st_: dict, bench_st: dict | None = None):
    cols = st.columns(7)
    items = [("CAGR", "연평균 수익률"), ("Sharpe", "Sharpe"), ("MDD", "최대낙폭"), ("연 알파", "연 알파"),
             ("베타", "베타"), ("평균 노출", "평균 노출"), ("P80 노출", "P80 노출")]
    f = fmt_metrics(st_)
    fb = fmt_metrics(bench_st or {})
    for c, (key, lab) in zip(cols, items):
        c.metric(lab, f.get(key, "–"), help=f"벤치마크: {fb.get(key, '–')}" if bench_st else None)


def equity_chart(nav: pd.Series, bench: pd.Series | None, gross: pd.Series | None = None, is_end=None, others: dict | None = None):
    fig = make_subplots(rows=3 if gross is not None else 2, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2] if gross is not None else [0.7, 0.3], vertical_spacing=0.04)
    n = nav / nav.iloc[0]
    if bench is not None:
        b = bench.reindex(nav.index).ffill()
        b = b / b.iloc[0]
        fig.add_trace(go.Scatter(x=b.index, y=b, name="벤치마크", line=dict(color=GREY, width=1.4)), 1, 1)
        fig.add_trace(go.Scatter(x=b.index, y=b / b.cummax() - 1, name="벤치 낙폭", line=dict(color=GREY, width=1),
                                 showlegend=False), 2, 1)
    for lab, s in (others or {}).items():
        s = s / s.iloc[0]
        fig.add_trace(go.Scatter(x=s.index, y=s, name=lab, line=dict(width=1.2)), 1, 1)
    fig.add_trace(go.Scatter(x=n.index, y=n, name="전략", line=dict(color=ACCENT, width=2.4)), 1, 1)
    fig.add_trace(go.Scatter(x=n.index, y=n / n.cummax() - 1, name="전략 낙폭", fill="tozeroy",
                             line=dict(color=ACCENT, width=1), showlegend=False), 2, 1)
    if gross is not None:
        fig.add_trace(go.Scatter(x=gross.index, y=gross, name="노출", line=dict(color=ACCENT, width=1), fill="tozeroy",
                                 showlegend=False), 3, 1)
        fig.update_yaxes(title_text="노출", tickformat=".0%", row=3, col=1)
    if is_end:
        for r in range(1, 3):
            fig.add_vline(x=pd.Timestamp(is_end), line=dict(color=GREY, dash="dash", width=1), row=r, col=1)
    fig.update_yaxes(title_text="누적(시작=1)", row=1, col=1)
    fig.update_yaxes(title_text="낙폭", tickformat=".0%", row=2, col=1)
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.04),
                      hovermode="x unified")
    return fig


def pct_table(df: pd.DataFrame):
    return df.style.format(lambda v: "–" if pd.isna(v) else (f"{v:.1%}" if isinstance(v, (float, np.floating)) and abs(v) < 5 else f"{v:,.2f}"))


def stats_table(d: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(d)
    out = df.astype(object).copy()
    for i in df.index:
        for c in df.columns:
            out.loc[i, c] = fmt_metrics({i: df.loc[i, c]})[i]
    return out
