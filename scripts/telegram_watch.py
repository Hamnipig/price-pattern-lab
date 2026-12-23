"""고른 전략의 '오늘 신호 계산' 감시 목록을 텔레그램으로 보낸다.

ppl-data의 매일 수집 작업이 새 기준 파일을 올린 직후 실행한다(비공개 저장소 실행 기록에만 남도록).
토큰·대화방 번호는 환경 변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID로만 받는다.

예) python scripts/telegram_watch.py --data-dir snap --strategy "코스닥 중소형 RS 리더 · 눌림매수 (시총 1천억+)"
    --dry-run 이면 보내지 않고 메시지만 출력한다."""
from __future__ import annotations
import argparse, html, json, os, sys, time, urllib.parse, urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LIMIT = 3900          # 텔레그램 메시지 한 통 최대 4,096자 — 여유를 둔다


def _pct(v, sign=True):
    try:
        return f"{v * 100:+.1f}%" if sign else f"{v * 100:.1f}%"
    except (TypeError, ValueError):
        return "–"


def _num(v):
    try:
        v = float(v)
        return "–" if v != v else f"{v:.0f}"
    except (TypeError, ValueError):
        return "–"


def _won(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return f"{v / 10000:.1f}조" if v >= 10000 else f"{v:,.0f}억"


def build_message(strategy: str, asof: str, watch, drops=None, new_codes=None, base_asof=None) -> list[str]:
    new_codes = set(new_codes or [])
    chg = ""
    if base_asof:
        chg = f"\n{base_asof} 대비: 신규 {len(new_codes)} · 퇴출 {0 if drops is None else len(drops)}"
    head = (f"📋 <b>감시 목록</b> · {html.escape(strategy)}\n"
            f"기준: {asof} 종가 · {len(watch)}종목{chg}\n"
            "관문은 모두 통과했고 진입 신호(눌림 등)만 남은 종목입니다. 순위 점수 순, 🆕 = 새로 들어온 종목.")
    lines = []
    for i, d in enumerate(watch.to_dict("records"), 1):
        name = html.escape(str(d.get("종목명", "")))
        code = str(d.get("종목코드", "")).lstrip("A")
        close = d.get("종가")
        close_s = f"{close:,.0f}" if close == close and close is not None else "–"
        mark = "🆕 " if d.get("종목코드") in new_codes else ""
        lines.append(f"{i}. {mark}<b>{name}</b> ({code}, {d.get('시장', '')})\n"
                     f"   종가 {close_s} ({_pct(d.get('당일 등락률'))}) · 시총 {_won(d.get('시가총액(억)'))}\n"
                     f"   시장 대비 60일 {_pct(d.get('시장 대비 60일 초과'))} · RS선 고점 대비 {_pct(d.get('상대강도선 60일 고점 대비'))}"
                     f" · RSI(2) {_num(d.get('RSI(2)'))}")
    if watch is None or len(watch) == 0:
        lines.append("오늘은 감시 목록에 해당하는 종목이 없습니다.")
    if drops is not None and len(drops):
        lines.append(f"\n🚪 <b>퇴출 목록</b> ({base_asof} 목록에서 빠진 {len(drops)}종목)")
        for d in drops.to_dict("records"):
            close = d.get("종가")
            close_s = f"{close:,.0f}" if close == close and close is not None else "–"
            lines.append(f"• <b>{html.escape(str(d.get('종목명', '')))}</b> ({str(d.get('종목코드', '')).lstrip('A')})"
                         f" — {html.escape(str(d.get('사유', '')))}\n"
                         f"   종가 {close_s} ({_pct(d.get('당일 등락률'))}) · 시장 대비 60일 {_pct(d.get('시장 대비 60일 초과'))}"
                         f" · RS선 고점 대비 {_pct(d.get('상대강도선 60일 고점 대비'))}")
    msgs, cur = [], head + "\n"
    for ln in lines:
        if len(cur) + len(ln) + 2 > LIMIT:
            msgs.append(cur.rstrip()); cur = "(이어서)\n"
        cur += "\n" + ln
    msgs.append(cur.rstrip())
    return msgs


def send(token: str, chat_id: str, text: str, tries: int = 3):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"}).encode()
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=30) as r:
                body = json.loads(r.read().decode())
            if body.get("ok"):
                return
            last = body.get("description")
        except urllib.error.HTTPError as e:            # 토큰이 든 URL은 출력하지 않는다
            try:
                last = json.loads(e.read().decode()).get("description")
            except Exception:
                last = f"HTTP {e.code}"
        except Exception as e:
            last = type(e).__name__
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"텔레그램 전송 실패: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="기준 파일 폴더의 상위 폴더 (그 안에 krx_marcap/)")
    ap.add_argument("--name", default="krx_marcap")
    ap.add_argument("--strategy", required=True, help="기본 제공 전략 이름")
    ap.add_argument("--state", default="", help="지난번 보낸 목록을 기억하는 JSON 파일 (퇴출 목록 계산용)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from ppl.data import load_dataset
    from ppl.features import FeatureStore
    from ppl.presets import BUILTIN
    from ppl.live import live_orders, watch_dropouts
    if a.strategy not in BUILTIN:
        print(f"알 수 없는 전략: {a.strategy}"); return 2
    ds = load_dataset(a.name, a.data_dir)
    fs = FeatureStore(ds)
    spec = BUILTIN[a.strategy]()
    out = live_orders(fs, spec)
    asof = str(ds.C.index[-1].date())
    watch = out["watch"]
    codes = list(watch["종목코드"]) if len(watch) else []
    st = {}
    if a.state and os.path.isfile(a.state):
        st = json.load(open(a.state, encoding="utf-8"))
        if st.get("strategy") != a.strategy:
            st = {}
    if st.get("asof") and st["asof"] != asof:          # 새 기준일: 지난번 보낸 목록과 비교
        base_asof, base = st["asof"], st.get("codes", [])
    else:                                              # 같은 기준일 재전송: 그때 비교한 목록을 그대로
        base_asof, base = st.get("base_asof"), st.get("base_codes", [])
    drops = new = None
    if base_asof:
        drops = watch_dropouts(fs, spec, out, base)
        new = [c for c in codes if c not in set(base)]
    msgs = build_message(a.strategy, asof, watch, drops, new, base_asof)
    print(f"기준일 {asof}, 감시 목록 {len(codes)}종목, 비교 기준 {base_asof}, "
          f"신규 {len(new or [])}, 퇴출 {0 if drops is None else len(drops)}, 메시지 {len(msgs)}통")
    new_state = {"strategy": a.strategy, "asof": asof, "codes": codes, "base_asof": base_asof, "base_codes": base or []}
    if a.dry_run:
        for m in msgs:
            print("-----\n" + m)
        return 0
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 시크릿이 없습니다."); return 2
    for m in msgs:
        send(token, chat, m)
    print("전송 완료")
    if a.state:
        os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
        json.dump(new_state, open(a.state, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
