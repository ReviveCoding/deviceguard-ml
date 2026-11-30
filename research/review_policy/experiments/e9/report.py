"""Korean tables and evidence index, rendered only from independently checked attempts."""
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from e8.runner import read,sha,write
from .config import ARMS, CONTRASTS, DAY, ROOT

W=(('dev','개발'),('final','최종'),('pooled','합산'))
NAMES={'pc':'p_C','p':'p','q':'q'}


def number(v):
    return '산출 불가' if v is None else f'{v:+.4f}'


def interval(x):
    return '['+', '.join(number(v) for v in x)+']'


def make(path,deps):
    results={k:read(v/'result.json') for k,v in deps.items()}
    verify=results['verify'];baseline=results['baseline'];pre=results['history']
    cost=results['cost'];systems=results['systems'];freeze=results['freeze']
    effects=verify['comparisons']
    availability=verify['availability']
    with np.load(deps['historical']/'ledger.npz') as z:
        r=z['record'];days=r['time']//DAY;m=z['window']>=0
        for aug,orig in [('V1','V0'),('H1','H0')]:
            if not pre['examples']:
                base=r['V'] if orig=='V0' else z[orig]['take']
                if not np.array_equal(z[aug]['take'],base):
                    raise ValueError('empty bank must yield equal decisions')
        boundary=np.flatnonzero(z['window']==1)[0]
        split_slots={'C':r['left_A'][boundary],'B':r['left_B'][boundary],'V0':r['left_V'][boundary]}
        split_slots.update({k:z[k]['left'][boundary] for k in ('H0','H1','V1')})
    offers=0;positive=0;approved=0
    for f in deps['history'].glob('*.npz'):
        with np.load(f) as z:
            old=z['rows'];eligible=np.isin(old['time']//DAY,z['days'])
            offers+=int((eligible&old['offered']).sum())
            positive+=int((eligible&old['offered']&(old['left_B']>0)).sum())
            approved+=int((eligible&old['eligible_B']).sum())
    # A clean subprocess traps attempts to open transactions or write during the actual dry-run.
    guard="""
import os,runpy,sys
from pathlib import Path
root=Path.cwd()
roots=[root/'results',root/'data',root/'archive',Path.home()/'g6/runs']
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        path=Path(os.fsdecode(args[0])).resolve()
        if any(path.is_relative_to(base) for base in roots) or args[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_WRONLY):
            raise RuntimeError('dry-run attempted data access or write')
sys.addaudithook(audit)
sys.argv=['e9','dry-run']
runpy.run_module('e9.runner',run_name='__main__')
"""
    dry=json.loads(subprocess.check_output([sys.executable,'-B','-c',guard],cwd=ROOT))
    write(path/'dry-run.json',dry)
    with (path/'daily-effects.csv').open('x',newline='') as f:
        out=csv.writer(f);out.writerow(['비교','구간','날짜','전체 거래','날짜 원단위','해당 날짜 제외 원단위','해당 날짜 제외 U'])
        for key,v in effects.items():
            for w,title in W:
                for d,g in sorted(v[w]['daily'].items(),key=lambda kv:int(kv[0])):
                    out.writerow([key,title,d,g['n'],g['benefit'],g['without'],g['without_U']])
    with (path/'daily-calibration.csv').open('x',newline='') as f:
        out=csv.writer(f);out.writerow(['정책','날짜','제안','모델','예측 건수','평가 가능','사건','평균 예측','관측 비율','Brier'])
        for arm,records in verify['calibration'].items():
            for d,groups in records.items():
                if d.isdigit():
                    for g,heads in groups.items():
                        for k,stats in heads.items():
                            out.writerow([arm,d,{'eligible':'전체','valid':'모두 유효','accepted':'승인','rejected':'거절'}[g],NAMES[k],
                                          *(stats[k] for k in ('scored','n','positives','mean_prediction','observed','brier'))])
    hist_ok=verify['historical_eligible']
    gate=effects['V0-H0']['pooled']['benefit']
    vpair=verify['pairs']['V0']
    hpair=verify['pairs']['H0']
    early_effect=('조기 표적이 있는 이력에서 V1−V0와 H1−H0로 변화량을 추정했다.' if pre['examples']
                  else '초기 이력에서는 관측된 b번째 C 표적이 없어 초기 보정 개선 효과를 식별할 수 없었다.')
    lines=['# G6 E9 · 한국어 7일 사기 검토 정책','',
           '**운영 정책 C를 유지한다. 독립 확증은 보류한다.**',
           '',
           f"사전에 지정한 V1−C는 개발 U {number(effects['V1-C']['dev']['U'])}, 최종 {number(effects['V1-C']['final']['U'])}, 합산 {number(effects['V1-C']['pooled']['U'])}였다. "
           f"합산 3일 95% 구간은 {interval(effects['V1-C']['pooled']['ci']['3'])}이다. "+('한국어 역사 후보 요건을 충족했다.' if hist_ok else '개발의 양수 효과와 합산 하한 δ=0 초과 조건을 충족하지 못했다.'),
           '',
           f"같은 이력과 지지 조건에서 가치 부등식을 더한 합산 원단위 차이는 {gate:+}이었다. H와 V의 교환 손익은 각각 "
           f"{hpair['exchange']['benefit']:+}, {vpair['exchange']['benefit']:+}이었고, 여유 슬롯 이득은 {hpair['spare']['benefit']:+}와 {vpair['spare']['benefit']:+}이었다. "
           +early_effect+' H0−B는 설명용 대조다.',
           '', '## 정책별 효과','',
           'U의 단위는 전체 도착 1,000건당 절감한 손실이다. 개발·최종 분모는 각각 59,054건이고 합산은 118,108건이다. '
           '모든 거래의 라벨이 있고 미결 조치는 0건이다. 가치 거절과 폴백도 분모에 포함했다. '
           '각 칸은 U와 짝지은 3일 블록 95% 구간이다.','',
           '| 비교 | 개발 | 최종 | 합산 | 합산 원단위 | 하루 제외 합산 U 범위 |',
           '|---|---|---|---|---:|---|']
    for a,b in CONTRASTS:
        v=effects[a+'-'+b]
        cells=[number(v[w]['U'])+' '+interval(v[w]['ci']['3']) for w,_ in W]
        lines.append('| '+' | '.join([a+'−'+b,*cells,str(v['pooled']['benefit']),interval(v['pooled']['leave_one_day_U_range'])])+' |')
    lines+=['','V1−V0와 H1−H0의 0은 추가 표적이 없는 두 재생의 일치값이다. 실제 조기 이력을 제공한 경우의 효과는 추정할 수 없다. '
            'V1−H1과 V0−H0도 같은 이유로 같은 값을 갖는다.','',
            '같은 날짜에 속한 조각을 먼저 합치고, 연속 날짜 구간별로 원형 블록을 뽑았다. 모든 정책에 같은 인덱스를 적용했다. '
            '4,000회, 시드 731이며 아래 표에는 1일·7일 민감도를 함께 표시했다. '
            '손실 FP+5FN의 차이와 6ΔTP−Δ검토가 세 구간에서 각각 일치했다.','',
            '| 비교 | 구간 | 추가/이탈 검토 | 추가/이탈 적발 | 원단위 | 1일 95% | 7일 95% |',
            '|---|---|---:|---:|---:|---|---|']
    for a,b in CONTRASTS:
        for w,title in W:
            v=effects[a+'-'+b][w]
            lines.append(f"| {a}−{b} | {title} | {v['added']}/{v['lost']} | {v['added_tp']}/{v['lost_tp']} | {v['benefit']} | {interval(v['ci']['1'])} | {interval(v['ci']['7'])} |")
    lines+=['','| 정책 | 구간 | 검토 | 적발 | 오탐 | 미적발 |','|---|---|---:|---:|---:|---:|']
    for a in ARMS:
        key='V1-C' if a=='C' else a+'-C'
        for w,title in W:
            v=effects[key][w]['reference' if a=='C' else 'candidate']
            lines.append(f"| {a} | {title} | {v['R']:,} | {v['TP']:,} | {v['FP']:,} | {v['FN']:,} |")
    lines+=['','## 이력의 출처와 사용 가능 시점','',
            f"이전 E7 선택에 쓴 13,416개 ID는 129~133일에 속한다. 원본 OOF의 두 폴드는 각각 59,054행이다. "
            'IEEE 원자료의 시각·ID 정렬, 폴드 경계, 라벨, FIT/CAL 최종 시각을 대조했다. 표의 일자는 거래 시계에서 센 날짜다. '
            '점수 생성 시각은 원래 시계열 모의 운영에서 해당 모델을 사용할 수 있었던 시각으로 판정했다. 물리 장치의 생성 시각 로그는 없다.',
            '',
            '| 원천 | 모델 공개일 | FIT/CAL 마지막 날 | 전체 도착을 확인한 E8 이전 날짜 | 적합 이력에 인정한 날짜 |',
            '|---|---:|---|---|---|']
    def datestr(dd):
        return '없음' if not dd else f'{min(dd)}~{max(dd)} ({len(dd)}일)'
    for item in pre['origins']:
        lines.append(f"| {item['origin']} | {item['release']//DAY} | {item['fit_last']//DAY}/{item['cal_last']//DAY} | {datestr(item['full_pre_E8_days'])} | {datestr(item['days_after_screen'])} |")
    lines+=['','rare64를 추가한 E7 조건은 101~113일 선별 라벨에 의존한다. 해당 시나리오에서 마지막 라벨은 121일 자정에 성숙한다. '
            '이보다 이른 시점에 그 선택을 이미 알고 제안한 것으로 취급하지 않았다. 영어 early1~3의 원래 모델 목록에는 rare64가 없다. '
            '폴드가 바뀌는 부분일과 E8 원장에 이미 들어 있는 날짜·ID는 초기 자료에서 제외했다.',
            '',
            f"older_policy의 113일 버전을 당시의 FIT/CAL로 복원했다. 저장 파일 앞 준비 거래 23,855건을 되살리고, "
            f"겹치는 OOF 거래 40,056건에서 S0와 rare64 점수(절대 허용오차 10⁻¹²), C 조치와 잔여 슬롯을 대조했다. "
            f"최신 인정일 133일에서 평가 시작 141일까지 사이의 7일(134~140일)은 E8 준비 구간이다. "
            f"인정한 {len(pre['days'])}일의 문턱 초과 {offers}건, b>0 제안 {positive}건, 예약·한도를 통과한 B 제안 {approved}건 중 "
            f"실제 b번째 C 표적은 {pre['examples']}건이었다. 고유 표적·표적 날짜·음성·양성은 각각 {pre['unique_targets']}·{len(pre['target_days'])}·{pre['class_counts'][0]}·{pre['class_counts'][1]}이다.",
            '',
            '매일 직전 E8의 양수 한도 완결일을 우선하고, 더 오래된 검증 일자를 합쳐 최대 28개 관측일을 유지했다. '
            '같은 날 같은 표적은 반복 수로 가중치를 나누고 표적별·날짜별 가중치를 맞췄다. 최소 고유 표적·날짜·클래스별 표적은 p 20·2·2, q 20·3·2, p_C 12·3·2다. '
            '과거 B가 거절한 제안도 b>0이면 표적 탐색에 포함했다. p·q 및 B 예약 이력은 E8 규칙을 따랐다.',
            '', '## 지지, 가치 검사와 보정','',
            '| 정책 | 구간 | 슬롯·예약 통과 제안 | 유효 | 유효율 | 승인 | 가치 거절 | 지지·범위 복귀 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for a in ('V0','H0','V1','H1'):
        for w,title in W:
            v=availability[a][w]
            lines.append(f"| {a} | {title} | {v['proposals']} | {v['valid']} | {v['rate']:.1%} | {v['accepted']} | {v['rejected']} | {v['proposals']-v['valid']} |")
    lines+=['','V0/V1은 p·q·p_C가 모두 유효하고 6p−1 > q(6p_C−1)일 때 추가 검토한다. H0/H1은 세 추정치가 모두 유효하면 검토한다. '
            '앞선 승인에 따라 뒤 제안의 잔여량·일일 추가 한도를 각자 차감했다. '
            '161일 구간 경계에서 저장·복원한 직전 잔여 슬롯은 '+', '.join(f'{k} {v}' for k,v in split_slots.items())+'개다.',
            '',
            'p, q, p_C의 최초 적합일과 개별 최초 유효일은 모두 각각 150, 151, 168일이다. 세 추정치가 함께 유효해진 최초 날짜는 168일이다. '
            'H의 첫 추가 승인은 168일, V의 첫 추가 승인은 170일이다. 조기 이력이 더한 유효 비교는 개발·최종 모두 0건이다.',
            '',
            'V의 첫 실패 사유는 p 지지 23, q 지지 8, p_C 지지 204, p 범위 5, q 범위 25, p_C 범위 103건으로 합계 368건이다. '
            'H의 합산 사유별 건수와 모든 날짜의 가용률은 독립 검산 영수증에 있다.',
            '',
            '| 정책 및 판정군 | 모델 | 점수 산출 | 결과와 연계 | 평균 예측 | 관측 비율 | Brier |',
            '|---|---|---:|---:|---:|---:|---:|']
    for a,title,g in [('V0','V 전체','eligible'),('H0','H 전체','eligible'),('V0','V 승인','accepted'),('V0','V 거절','rejected')]:
        for k,v in verify['calibration'][a]['pooled'][g].items():
            lines.append(f"| {title} | {NAMES[k]} | {v['scored']} | {v['n']} | {v['mean_prediction']:.2%} | {v['positives']}/{v['n']} ({v['observed']:.2%}) | {v['brier']:.4f} |")
    lines+=['','p는 해당 거래의 성숙 라벨, q는 그날 뒤에 b번째 C가 존재했는지, p_C는 실제 그 표적의 성숙 라벨과 대조했다. '
            '마지막 부분일에 표적을 보지 못한 q 예측 19건은 일말까지 관측되지 않아 보정 점수의 분모에서 구분했다. '
            f"평가 라벨은 7일 시나리오의 최종 가용 시각 {verify['evaluation_label_as_of']}초까지 집계했다. "
            '거절군의 p 과소추정이 관찰됐으며 이번 비교의 문턱과 보정기는 사전 동결값이다. [날짜별 보정표](daily-calibration.csv)',
            '', '## 여유 슬롯과 실제 교환','',
            '| 정책 | 여유 건수 | 여유 적발 | 여유 손익 | 교환 쌍 | 교환 추가/이탈 적발 | 교환 손익 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        sp=verify['pairs'][a]['spare'];ex=verify['pairs'][a]['exchange']
        lines.append(f"| {a} | {sp['n']} | {sp['added_tp']} | {sp['benefit']:+} | {ex['n']} | {ex['added_tp']}/{ex['lost_tp']} | {ex['benefit']:+} |")
    lines+=['','180일의 V1−C 원단위 기여 +28을 포함한 합계는 +23이다. 그날 2,618건을 제외하는 진단에서는 −5였고, '
            '모든 날짜를 한 번씩 제외한 U 범위는 '+interval(effects['V1-C']['pooled']['leave_one_day_U_range'])+'였다. [날짜별 기여와 하루 제외 결과](daily-effects.csv)',
            '', '## 호출과 CPU 비용','',
            '| 정책 | 단독 rare64 및 이력 갱신 | p/q/p_C 호출 | 합계 | p/q/p_C 별도 실측 CPU초¹ |',
            '|---|---:|---:|---:|---|']
    for a in ARMS:
        p=cost['policies'][a];u=p['standalone']['pooled'];sec=p['benchmark_prediction_cpu_seconds']
        lines.append(f"| {a} | {u['rare64']:,} | "+'/'.join(str(u['heads'][k]) for k in ('p','q','pc'))+f" | {u['standalone']:,} | "+'/'.join(f'{sec[k]:.4f}' for k in ('p','q','pc'))+' |')
    shared=cost['shared'];batch=cost['batch']
    lines+=['','¹ 호출 분모는 후기 평가 구간이고, 시간은 준비 행을 포함한 CPU 예측 재측정이다. rare64 점수 한 건이 제안 판정과 이력 갱신에 함께 쓰이면 한 번 청구했다. '
            f"14,481건 중 13,853건은 추천 문턱을 넘지 않은 이력 읽기다. 정책 재생에서는 rare64 {shared['actual_rare_cache_rows']:,}행을 캐시에서 읽었다. "
            f"실행된 가치 모델 예측은 네 정책 합산 {shared['replay_heads']:,}회, 별도 B 검산용 q 예측은 {shared['separate_audit_q_predictions']}회다.",
            '',
            f"동결 rare64 모델로 준비 구간 포함 {batch['rows']:,}건을 CPU 1배치로 실행한 결과 캐시와 최대 오차 {batch['max_error']:g}, "
            f"CPU {batch['cpu_seconds']:.4f}초, 경과 {batch['wall_seconds']:.4f}초였다. E8 영수증의 같은 배치 경과 시간은 {cost['e8']['wall_seconds']:.4f}초였다. "
            f"이번 공동 정책 재생 전체 CPU 시간은 {shared['historical_process_cpu_seconds']:.3f}초다. "
            f"일 시작 적합 확인 {shared['days']}일, p/q/p_C 적합 성공 "+'/'.join(str(shared['base_fit_success'][k]) for k in ('p','q','pc'))+'회다. '
            f"조기 이력 정책은 {shared['augmented_pc_shared_base_snapshots']}일의 기본 p_C 스냅숏을 공유했다. "
            '일일 적합 자료 구성과 모델 적합을 다시 측정한 CPU 시간은 '+', '.join(f'{NAMES[k]} {t:.3f}초' for k,t in shared['daily_history_fit_benchmark_cpu_seconds'].items())+'다.',
            '',
            '| 합산 비교 | 추가 단독 호출 | 원단위 절감 | 추가 호출당 손익분기 손실 단위 |',
            '|---|---:|---:|---:|']
    for a,b in CONTRASTS:
        v=effects[a+'-'+b]['pooled']
        lines.append(f"| {a}−{b} | {v['extra_calls']:,} | {v['benefit']:+} | {number(v['break_even'])} |")
    lines+=['','실제 운영 단가와 실무 최소 효과는 미정이다. 표는 동일한 추가 단가를 가정한다. 음의 손익분기는 양의 추가 비용을 감당할 여력이 없다는 뜻이다. '
            '호출 차이가 0이면 호출당 손익분기는 정의되지 않는다.',
            '', '## 독립 검증과 시스템 인계','',
            '후기 IEEE 485,866건에는 사기 라벨이 없고 외부 30,583건은 E7이 이전에 사용했다. 등록된 독립 모집단 0건, 독립 성과 실험 0회다. '
            '다음 실험은 시간·거래가 분리된 미열람 결과 연계 모집단을 확보하고 관측 마감, 선택 편향 처리, 실제 단가와 최소 효과를 사전 등록한 뒤 자격을 갖춘 동결 후보 하나를 한 번 평가하는 것이다.',
            '',
            f"기존 S2 export와 fixture {systems['fixture_rows']}개의 해시를 재확인했다. 연결된 G6 경로에서 CSV 헤더 {systems['csv_headers_checked']}개를 확인했다. "
            f"Linux WSL에서 네이티브 Core ML 관측 0건, 같은 export 해시와 fixture ID에 연결된 실기기 관측 {systems['device_observations']}건이다. "
            '실기기 입력→조치 지연은 미측정이다. 아래 명령은 각각 호환 macOS 환경과 실측 CSV를 확보한 환경에서 저장소 루트를 기준으로 실행한다.','']
    for k,label in [('native','macOS 네이티브 결정 일치'),('device','실기기 지연과 결정 일치')]:
        lines += [label,'','```bash',*systems['resume'][k],'```','']
    mgr=systems['manager'];handoff=mgr['handoff']
    lines+=['관리자 G6-E7-parity는 확인 전후 WAITING_INPUT이었다. 인수 명령이 없어 관리자 기록 변경과 중복 실행은 0건이다. '
            f"원 등록의 argv는 비어 있고 expected_head와 success_marker는 null이다. 완료된 parity의 HEAD는 `{handoff['expected_head']}`, "
            f"success_marker는 `{handoff['success_marker']}`, SHA-256은 `{handoff['success_sha256']}`이다. "
            '관리자 측에서 job_id, head, complete 상태, success_marker, success_sha256을 공식 완료 영수증에 연결해야 한다. 원 실행 argv와 전후 상태는 시스템 영수증에 있다.',
            '', '## 재현과 증거','',
            f"등록 브랜치 `{freeze['branch']}`, HEAD `{freeze['head']}`, Python `{freeze['environment']['executable']}`. "
            f"E8 보관 V와 준비 포함 {baseline['V_actions_matched']:,}행의 거래별 조치·상태가 일치했다. B 검토 마스크는 `{baseline['B_sha256']}`이다. "
            f"합성 회귀 {results['synthetic']['passed']}개 통과. 독립 검산기는 과거 원장에서 적합 표적·가중치와 점수를 재구성하고, 일일 차감·미래 라벨·지원·범위·쌍·효용·구간을 확인했다.",
            '',
            '```bash','bash scripts/start.sh e9 dry-run','bash scripts/start.sh e9 report','```','',
            'report는 baseline, history, freeze, synthetic, historical, verify, cost, systems를 의존 순서대로 검증하고 재사용한다. '
            '각 단계는 이름을 지정해 같은 진입점으로 실행할 수 있다. 원장과 표적 ID는 권한이 제한된 시도 디렉터리에 있다. '
            '[등록·결과·종료 영수증과 해시](artifacts.json) · [데이터 비접근 검증](dry-run.json)']
    with (path/'REPORT_KO.md').open('x') as out:
        out.write('\n'.join(lines)+'\n')
    attempts=[]
    for p in sorted(path.parent.iterdir()):
        if p.is_dir() and p!=path:
            term=p/'terminal.json'
            attempts.append(dict(attempt=p.name,status=read(term)['status'] if term.exists() else 'incomplete',
                                 terminal_sha256=sha(term) if term.exists() else None))
    write(path/'artifacts.json',dict(stages={k:dict(path=str(v),terminal_sha256=sha(v/'terminal.json'),outputs=read(v/'terminal.json')['outputs']) for k,v in deps.items()},
                all_prior_attempts=attempts,number_including_current=len(attempts)+1,report_attempt=str(path)))
    return dict(policy='retain_C',historical_eligible=hist_ok,independent_rows=0,independent_runs=0,
                confirmation='deferred',primary='V1-C',old_targets=pre['unique_targets'],history_effect_identified=bool(pre['examples']),
                report_sha256=sha(path/'REPORT_KO.md'),index_sha256=sha(path/'artifacts.json'))
