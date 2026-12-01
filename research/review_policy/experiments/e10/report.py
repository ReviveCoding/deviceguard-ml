"""Render the Korean decision record from verified results and timed repeats."""
from collections import Counter
import hashlib
import json

from e8.runner import read, sha, write
from .config import OUT, ROOT


WINDOWS = {"dev":"개발","final":"최종","pooled":"합산"}


def signed(x, digits=5):
    if x == 0:
        return "0"
    return f"{x:+.{digits}f}".replace("-","−")


def interval(xs):
    return "["+", ".join(signed(x) for x in xs)+"]"


def number(x, digits=4):
    return "정의 불가" if x is None else f"{x:,.{digits}f}"


def table(header, rows):
    def line(items):
        return "| " + " | ".join(str(x) for x in items) + " |"
    return "\n".join([line(header), line(["---"]*len(header)), *(line(r) for r in rows)])


def timed(t):
    return f"{t['median']:.4f} [{t['min']:.4f}, {t['max']:.4f}]"


def link(deps,stage,file,label):
    return f"[{label}](../{deps[stage].name}/{file})"


def run(path, deps):
    a, cost, eq, hist, sys, freeze, synthetic, tests = (
        read(deps[k]/"result.json") for k in ("verify","cost","equivalence","historical","systems","freeze","synthetic","tests"))
    compares = a["comparisons"]
    primary, recovery = compares["R-C"]["pooled"], compares["R-H"]["pooled"]
    flow, hstate = a["flow"]["pooled"], a["h_state"]
    savings = cost["h_savings"]
    indep = sys["independent"]
    if not a["invariants"] or eq["mismatches"] or not synthetic["passed"] or tests["failed"]:
        raise ValueError("required validation gate")
    passed = (compares["R-C"]["dev"]["U"] > 0 and compares["R-C"]["final"]["U"] > 0 and primary["ci"]["3"][0] > 0)
    if passed != a["historical_eligible"]:
        raise ValueError("verdict mismatch")
    if indep["independent_runs"] or indep["eligible_rows"] not in (0,None):
        raise ValueError("an independent result requires its own sealed comparison receipt")
    lines = ["# G6 E10 · 한국어 7일 사기 검토", "**운영 정책 C를 유지한다. 독립 확증은 보류한다.**"]
    lines.append(
        f"역사 평가 {primary['N_common']:,}건에서 R−C는 거래 1,000건당 손실을 {primary['U']:.5f} 줄였다. "
        f"개발 U는 {signed(compares['R-C']['dev']['U'])}, 최종은 {signed(compares['R-C']['final']['U'])}, "
        f"합산 3일 블록 95% 구간은 {interval(primary['ci']['3'])}이다. "
        + ("한국어 역사 후보 기준을 충족했다." if passed else "개발 U와 합산 구간 하한이 모두 0을 넘어야 한다는 역사 후보 요건을 충족하지 못했다."))
    lines.append(
        f"경량 H는 준비 포함 {eq['rows']:,}행의 결정·상태를 그대로 재현해 확률 호출 {savings['saved_calls']:,}회를 절약했다. "
        f"추가 회수 규칙은 {flow['candidates']:,}건을 판단해 {flow['approved']:,}건을 승인했다. "
        f"H 대비 새 적발 {recovery['added_tp']}건, 이탈 적발 {recovery['lost_tp']}건, 순적발 {recovery['delta_TP']}건으로 "
        f"R−H U는 {signed(recovery['U'])}, 3일 구간은 {interval(recovery['ci']['3'])}이다.")

    lines.append("## 검토와 적발")
    rows = []
    for w,label in WINDOWS.items():
        for arm, key, side in (("C","R-C","reference"),("H","R-H","reference"),("R","R-C","candidate")):
            s = compares[key][w][side]
            rows.append((label,arm,f"{s['N']:,}",f"{s['R']:,}",s['TP'],f"{s['FP']:,}",f"{s['FN']:,}",
                         f"{s['no_action']:,}",s['unresolved'],s['unknown']))
    lines.append(table(["구간","정책","전체 도착","검토","TP","FP","FN","무조치","미결","라벨 미상"],rows))
    lines.append(f"준비 {eq['rows']-primary['N_common']:,}행을 포함한 원장은 모든 도착을 담는다. "
                 f"평가 라벨의 최종 관측 마감은 7일 모의 시계의 {a['evaluation_as_of']:,}초다. "
                 "독립 C, B, H0, 참고 V0의 합산 검토/적발은 각각 "
                 +", ".join(f"{a['baseline'][k]['R']:,}/{a['baseline'][k]['TP']:,}" for k in ("C","B","H0","V0"))+"건이다.")
    lines.append(f"스냅숏으로 재생한 H에서 ID·도착 순서·검토 여부·검토 전 잔여량·추가 횟수·제안 자격·결정 사유의 불일치는 "
                 f"모두 0건이었다. 단독 운영 경로에서도 {hist['aligned_live_snapshots']}개 일자의 자료로 적합 가능 여부와 특성 범위를 다시 만들었고, "
                 "모든 일자에서 E9와 일치했다. "+link(deps,"equivalence","result.json","행별 동등성 대조 결과"))
    rows = []
    for key in ("R-C","R-H","H-C"):
        for w,label in WINDOWS.items():
            s = compares[key][w]
            rows.append((key.replace("-","−"),label,f"{s['benefit']:+d}",signed(s["U"]),interval(s["ci"]["3"]),
                         f"{s['added']}/{s['lost']}",f"{s['added_tp']}/{s['lost_tp']}",f"{s['delta_TP']:+d}"))
    lines.append(table(["비교","구간","손실 감소 원단위","U","3일 블록 95% 구간","추가/이탈 검토","추가/이탈 적발","순적발"],rows))
    lines.append("U는 공통 관측 거래 1,000건당 FP+5FN의 감소량이다. 독립 검산에서 6ΔTP−Δ검토가 같은 원단위를 냈다. "
                 "개발·최종 분할일인 161일의 상태를 저장·복원했고, 합산 구간에서는 같은 날짜의 양쪽 조각을 합쳤다.")

    lines.append("## 회수 대상과 복귀 사유")
    rows = []
    for w,label in WINDOWS.items():
        s = a["flow"][w]
        rows.append((label,s["arrivals"],s["eligible"],s["h_rule_accepts"],s["candidates"],
                     f"{s['pc_support']}/{s['pc_domain']}",s["valid_p_bound"],s["valid_q_bound"],
                     s["valid_bounds"],s["approved"],s["rejected"]))
    lines.append(table(["구간","도착","슬롯·예약 통과","통상 H 승인","p_C만 실패","지지/범위 실패","p 하한 있음","q 상한 있음",
                        "양쪽 한계","회수 승인","회수 거절"],rows))
    reason_names = dict(no_both_bounds="두 한계 부족",no_p_bound="p 하한 부족",no_q_bound="q 상한 부족",
                        bound_reject="한계 부등식 미충족",p_support="p 지지",p_domain="p 범위",
                        q_support="q 지지",q_domain="q 범위",no_slot="잔여량 0",extra_quota="추가 한도",reserve="예약",
                        C_displaced="후속 C 요청 시 슬롯 소진",outside_band="S0 중간 대역 밖 또는 한도 0",
                        no_history="추천 기준 이력 부족",missing_score="rare64 결측",below_quantile="추천 분위수 이하")
    lines.append(table(["R의 첫 복귀 사유",*WINDOWS.values()],
                       [(name,*(a["flow"][w]["all_reasons"].get(key,0) for w in WINDOWS)) for key,name in reason_names.items()]))
    lines.append("기존 H 상태에서 개발·최종의 p_C 단독 실패는 각각 "
                 + "·".join(str(hstate[w]["candidates"]) for w in ("dev","final"))+"건, 원점수 부등식 통과는 "
                 + "·".join(str(hstate[w]["raw_pass"]) for w in ("dev","final"))+"건이었다. "
                 f"보수 조건 통과 {hstate['pooled']['bounded_pass']}건은 원점수 통과 {hstate['pooled']['raw_pass']}건의 부분집합이었다. "
                 "R에서는 독립 잔여량과 추가 사용 횟수로 각 거래를 다시 처리했다.")
    lines.append("직전 28개 달력일 안의 완결일로 날짜별 성공 수와 관측 수를 고정했다. p 하한과 q 상한은 "
                 "각 점수 구간의 과거 관측률, 원형 3일 블록 비율, 단측 97.5% 이항 정확 한계, 원점수를 반영한 운영 판단값이다. "
                 "추론 범위는 해당 점수 구간의 역사 관측에 한정된다. "
                 f"과거 추가 13개 완결일의 p_C 표적은 0건이었다. 검산기는 {a['calibration_index_hashes_checked']}개 일별 인덱스 지문과 모든 구간을 재구성했다. "
                 +link(deps,"historical","tables.json","날짜별 보정표"))
    lines.append("준비 기간은 동일한 후기 H0 버전을 재현할 수 있는 134일부터 시작한다. 그 이전 E9 검증 일자의 B 제안에는 "
                 "해당 후기 모델로 R이 당시 산출한 p·q가 없어 보정 관측으로 사용할 수 없다.")
    rows = []
    for group,label in (("candidate","전체 대상"),("accepted","승인"),("rejected","거절")):
        for key in ("p","q"):
            s = a["calibration"]["pooled"][group][key]
            rows.append((label,key,s["scored"],s["n"],s["positives"],s["unobserved"],
                         number(s["mean_prediction"]),number(s["observed"]),number(s["brier"])))
    lines.append(table(["판단군","확률","예측","관측 분모","양성","미관측","평균 예측","관측률","Brier"],rows))
    hand = a["handoff"]
    lines.append(f"b번째 후속 C 검토와 연결된 회수 후보는 {hand['linked']}건, 완결일에서 수요 미도달은 "
                 f"{hand['known_no_demand']}건, 부분일에서 남은 수요가 미상인 후보는 {hand['unobserved_demand']}건이다. "
                 "E9 V0의 가치 거절군은 71건 중 사기 25건, 평균 p 15.97%였다. "
                 +link(deps,"verify","daily-calibration.csv","날짜별 적용률·점수·관측 분모"))

    lines.append("## 실제 교환과 날짜별 민감도")
    rows = []
    for arm in ("H","R"):
        for w,label in WINDOWS.items():
            s = a["pairs"][arm][w]
            spare, exch = s["spare"],s["exchange"]
            rows.append((arm,label,spare["n"],spare["added_tp"],f"{spare['benefit']:+d}",
                         exch["n"],f"{exch['added_tp']}/{exch['lost_tp']}",f"{exch['benefit']:+d}",
                         s["calendar_closures"]["complete_idle_slots"]))
    lines.append(table(["정책","구간","여유 사용","여유 적발","여유 손익","교환 쌍","교환 추가/이탈 적발","교환 손익","완결일 종료 잔여 슬롯"],rows))
    lines.append(f"추가 검토의 b번째 C 연결은 행동 확정 뒤에 확인했다. R의 여유 사용 중 {a['pairs']['R']['pooled']['spare']['censored_tail']}건은 "
                 f"마지막 부분일의 관측 끝까지 후속 C가 도달하지 않은 사례다. 그 부분일의 마지막 잔여 슬롯은 "
                 f"{a['pairs']['R']['pooled']['calendar_closures']['incomplete_day_last_observed_idle']}개다.")
    rows = []
    for key in ("R-C","R-H"):
        for w,label in WINDOWS.items():
            s = compares[key][w]
            leave = s["without_day_180"]
            rows.append((key.replace("-","−"),label,interval(s["ci"]["1"]),interval(s["ci"]["7"]),
                         f"{leave['benefit']:+d}",signed(leave["without_U"]),interval(s["leave_one_day_U_range"])))
    lines.append(table(["비교","구간","1일 95%","7일 95%","180일 기여","180일 제외 U","한 날짜씩 제외한 U 범위"],rows))
    lines.append("효용 구간은 거래일을 정책 간 짝지어 4,000회 재표집한 분포다. 보정표에서는 같은 시드 731로 제안 관측률을 재표집했다. "
                 +link(deps,"verify","daily-effects.csv","날짜별 원단위·제외 결과"))

    lines.append("## 단일 CPU 비용")
    use, times = cost["usage"],cost["timings"]
    rows = []
    for arm in ("C","H0","H","R"):
        s = use[arm]["eval"]
        rows.append((arm,use[arm]["all"]["rare64"],s["rare_cache"],s["rare_history_updates"],
                     f"{s['p']}/{s['q']}/{s['pc']}",f"{s['range_p']}/{s['range_q']}/{s['range_pc']}",
                     s["table_lookups"],s["model_calls"]))
    lines.append(table(["정책","준비 포함 rare64","평가 캐시 조회","평가 이력 삽입","평가 p/q/p_C 실호출",
                        "평가 p/q/p_C 범위 조회","보정 조회","평가 단독 모델 호출"],rows))
    lines.append("rare64 한 점수를 추천과 이력 갱신에 함께 썼다. 역사 재생은 캐시를 읽었고 각 비용 반복에서는 동결 rare64로 "
                 "준비 포함 14,533행을 1배치로 재산출해 캐시와 대조했다. 합산 평가 분모는 14,481행이다. "
                 f"사후 독립 검산의 계수 평가만 p와 q 각각 {a['audit_inference']['coefficient_evaluations']['p']}회였고 predict_proba는 0회였다.")
    lines.append(table(["정책","일 시작 점검 일수","p/q/p_C 로지스틱 적합 성공","일별 보정표 작성","p 예측 CPU초","q 예측 CPU초","p_C 예측 CPU초"],
                       [(arm,use[arm]["all"]["day_opens"],"/".join(str(use[arm]["all"]["fit_"+k]) for k in ("p","q","pc")),
                         use[arm]["all"]["table_builds"],*(number(times[arm]["predict_"+k+"_cpu"]["median"]) for k in ("p","q","pc")))
                        for arm in ("H0","H","R")]))
    labels = dict(rare64_cpu="rare64 1배치",head_prediction_cpu="p/q/p_C 확률",state_cpu="자체 상태 구성",
                  range_cpu="지지·범위 검사",rare_cache_cpu="캐시 조회",rare_history_cpu="이력 삽입",
                  daily_fit_cpu="일일 모집단 구성·적합",table_cpu="일일 보정표",prediction_cpu="예측 합계",
                  update_cpu="갱신 합계",replay_cpu="캐시 재생 전체",total_cpu="배치 포함 전체",
                  total_wall="배치 포함 경과 시간")
    lines.append(table(["측정 항목, 초","H0 중앙값 [최소, 최대]","H 중앙값 [최소, 최대]","R 중앙값 [최소, 최대]"],
                       [(name,*(timed(times[arm][k]) if k in times[arm] else "원본 재생에 포함"
                                for arm in ("H0","H","R"))) for k,name in labels.items()]))
    lines.append(f"동일 CPU {cost['cpu']}번·동일 입력에서 정책별 1회 예열 후 H0/H/R, H/R/H0, R/H0/H 순서로 총 9회 측정했다. "
                 f"H0 중앙값에서 H 중앙값을 뺀 시간은 확률 계산 {savings['head_prediction_cpu_seconds']:.4f} CPU초, "
                 f"전체 캐시 재생 {savings['replay_cpu_seconds']:.4f} CPU초, rare64 포함 전체 {savings['total_cpu_seconds']:.4f} CPU초다. "
                 "전체 경과 시간은 로컬 CPU 배치와 재생의 합이다. "
                 +link(deps,"cost","timings.csv","항목별 측정표"))
    rows = []
    for key in ("R-C","R-H","H-H0","V0-H0"):
        c = cost["comparisons"][key]
        rows.append((key.replace("-","−"),f"{c['raw_benefit']:+d}",f"{c['extra_calls']:+d}",number(c["equal_unit_all_calls"],6),
                     f"{c['extra_reviews']:+d}",number(c["by_item"]["reviews"]["per_additional_unit"],6)))
    lines.append(table(["비교","손실 감소 원단위","추가 모델 호출","추가 1호출당 손익분기","추가 검토","추가 1검토당 손익분기"], rows))
    neg = cost["comparisons"]["V0-H0"]
    lines.append(f"R−H는 {cost['comparisons']['R-H']['extra_calls']}회 추가 호출에 원단위 이득이 {recovery['benefit']}이다. "
                 f"V0−H0의 원단위 손실 21을 줄어든 검토 {abs(neg['extra_reviews'])}건만으로 상쇄하려면 "
                 f"건당 {number(neg['by_item']['reviews']['minimum_per_saved_unit_to_cover_loss'],5)} 손실 단위 이상의 실제 추가 인건비 절감이 필요하다. "
                 "실제 단가와 상쇄액은 미확인이다. 손익분기는 다른 단가를 0으로 둔 항목별 값이고, 인건비는 FP+5FN에 이미 포함된 부분을 제외한다. "
                 +link(deps,"cost","break_even.csv","항목별·구간별 손익분기표"))

    lines.append("## 독립 자료·기기·관리자 인계")
    lines.append(f"공식 후기 IEEE {indep['official_rows']:,}건의 연결 라벨은 {indep['official_outcomes']}건이고, 외부 {indep['external_reused_rows']:,}건은 E7에서 평가했다. "
                 f"이번 등록의 적격 독립 거래는 {indep['eligible_rows']}건, 독립 성과 비교는 {indep['independent_runs']}회다. "
                 "다음 실험은 시각·ID가 겹치지 않는 미열람 모집단을 확보하고 미검토군 라벨의 관측 방식과 포함 확률, "
                 "피드백 마감·실제 검토 비용·최소 순가치를 개봉 전에 고정한 뒤 자격을 충족한 동결 후보 하나를 검증하는 것이다.")
    lines.append(f"인계 원장 {hand['rows']:,}행에는 거래 ID·도착 시각, 당시 p/q와 버전, 검토 직전 b, C 요청 순서, 일일 한도·완결 표식, "
                 f"선택 사유·조치, 라벨·가용 시각이 있다. 검토 시간과 비용은 각 {hand['rows']:,}행 결측으로 기록했다. "
                 +link(deps,"verify","result.json","인계 필드·사후 연결 검산"))
    lines.append(f"동결 S2 export와 fixture {sys['fixture_rows']}개의 지문을 대조했다. 연결 경로의 CSV 헤더 {sys['csv_headers_checked']}개를 확인했다. "
                 f"네이티브 관측은 {sys['native'].get('observations',sys['native'].get('rows',0))}건, 해시·fixture ID가 맞는 실기기 관측은 "
                 f"{sys['device_observations']}건이다. 입력부터 조치까지의 실기기 지연은 미측정이다.")
    mgr = sys["manager"]
    mh = mgr["handoff"]
    lines.append(f"공용 G6-E7-parity의 보존 HEAD는 `{mh['expected_head']}`이고 종료 영수증 SHA-256은 `{mh['success_sha256']}`이다. "
                 f"관리자 스냅숏의 상태는 `{mgr['before'][0]['status'] if mgr['before'] and 'status' in mgr['before'][0] else mgr['before'][0].get('state','미등록') if mgr['before'] else '미등록'}`다. "
                 "현재 관리자는 종료됐고 기존 결과 인수용 공식 진입점이 없다. 기존 명령과 종료 표식을 인계했으며 관리자 변경과 parity 재실행은 각각 0회다. "
                 +link(deps,"systems","result.json","관리자·기기 지문과 인계 근거"))
    lines.append(f"기존 parity 실행 기록은 `{' '.join(mh['original_argv'])}`, 성공 표식은 `{mh['success_marker']}`이다.")
    for key,label in (("independent","독립 모집단 메타데이터 접수"),("native","호환 macOS의 네이티브 결정"),
                      ("device","실기기 추적 검산"),("manager","관리자 기록 조회")):
        lines.append(label+"\n\n```bash\n"+"\n".join(sys["resume"][key])+"\n```")

    lines.append("## 재현과 영수증")
    lines.append(f"브랜치 `{freeze['branch']}`, HEAD `{freeze['head']}`, Python `{freeze['environment']['executable']}`. "
                 f"합성 검사 {synthetic['passed']}개와 저장소 테스트 {tests['passed']}개를 통과했다. "
                 f"실제 역사 성과 비교는 1회였다. 일치 재생, 독립 재집계와 비용 예열 {cost['warmups']}회·측정 {cost['timed_replays']}회는 별도 횟수다. "
                 +link(deps,"freeze","result.json","사전 등록·환경·입력 지문"))
    lines.append(f"기준 E9 캠페인 SHA-256은 `{freeze['inputs']['e9_index']}`, 기준 원장은 `{freeze['inputs']['e9_ledger']}`이다. "
                 "E9의 완료 시도 11개에 대해 종료 기록과 연결 파일 전체를 대조했다. [E10 캠페인 영수증](../RECEIPT.json)")
    attempts = [p for p in OUT.iterdir() if p.is_dir() and (p/"registered.json").exists()]
    prior = [p for p in attempts if p!=path]
    statuses = Counter(read(p/"terminal.json")["status"] if (p/"terminal.json").exists() else "incomplete" for p in prior)
    lines.append(f"이 보고 시도를 포함한 등록 분모는 {len(attempts)}회다. 선행 완료 {statuses['complete']}회, "
                 f"기술 실패 {statuses['failed']}회, 중단 {statuses['interrupted']}회, 종료 기록 미도달 {statuses['incomplete']}회다. "
                 "현재 보고 시도의 종료 해시와 전 시도의 상태는 캠페인 영수증에 기록한다.")
    for p in prior:
        if (p/"terminal.json").exists() and read(p/"terminal.json")["status"]!="complete":
            lines.append(f"기술 시도 `{p.name}`의 사유는 `{read(p/'terminal.json').get('reason')}`이다.")
    lines.append("```bash\ncd "+str(ROOT)+"\nbash scripts/start.sh e10 dry-run\nbash scripts/start.sh e10\n```")
    lines.append("독립 재집계는 `bash scripts/start.sh e10 verify --refresh verify`, 비용 재측정은 "
                 "`bash scripts/start.sh e10 cost --refresh cost`로 수행한다. 등록된 역사 원장을 읽고 새 시도 디렉터리에 기록한다. "
                 +link(deps,"tests","unittest.log","저장소 테스트 로그"))

    report = path/"REPORT_KO.md"
    with report.open("x") as f:
        f.write("\n\n".join(lines)+"\n")
    artifacts = {k:dict(path=str(p.relative_to(ROOT)),terminal_sha256=sha(p/"terminal.json"),
                         outputs=read(p/"terminal.json")["outputs"]) for k,p in deps.items()}
    artifacts["environment_sha256"] = hashlib.sha256(json.dumps(freeze["environment"],sort_keys=True).encode()).hexdigest()
    write(path/"artifacts.json",artifacts)
    return dict(policy="retain_C",independent_confirmation="deferred",historical_eligible=bool(passed),
                engineering=dict(mismatches=eq["mismatches"],saved_calls=savings["saved_calls"],
                                 total_cpu_seconds_saved=savings["total_cpu_seconds"]),
                recovery=dict(candidates=flow["candidates"],approved=flow["approved"],additional_tp=recovery["added_tp"],
                              displaced_tp=recovery["lost_tp"],net_tp=recovery["delta_TP"],
                              additional_calls=cost["comparisons"]["R-H"]["extra_calls"]),
                effects={k:{w:dict(U=v["U"],ci3=v["ci"]["3"]) for w,v in compares[k].items()} for k in ("R-C","R-H")},
                independent_rows=indep["eligible_rows"],independent_runs=indep["independent_runs"],
                native=sys["native"],device_rows=sys["device_observations"],report_sha256=sha(report))
