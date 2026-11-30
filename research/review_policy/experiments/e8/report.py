"""Publish Korean results and local reproduction instructions from verified evidence."""
from .config import ROOT
from .runner import completed,read,sha,write,STAGES


def num(v):
    return '미산출' if v is None else f'{v:+.4f}'


def make_report(path,deps):
    root=path.parent
    phases={s:completed(root,s) for s in STAGES if s!='report'}
    verify=read(phases['verify']/'result.json');freeze=read(phases['freeze']/'result.json')
    syn=read(phases['synthetic']/'result.json');baseline=read(phases['baseline']/'result.json')
    cost=read(phases['cost']/'result.json');fits=read(phases['historical']/'fits.json')
    index={}
    for s,p in phases.items():
        index[s]=dict(attempt=str(p),terminal_sha256=sha(p/'terminal.json'),outputs=read(p/'terminal.json')['outputs'])
    failures=[dict(attempt=str(t.parent),**read(t)) for t in root.parent.rglob('terminal.json') if read(t)['status']!='complete']
    write(path/'artifacts.json',dict(stages=index,earlier_incomplete=failures))
    table=verify['comparisons']
    lines=['# E8 한국어 7일 슬롯 가치 실험','', '**운영 판정은 정책 C 유지다.** 독립 확증에 사용할 미열람 결과 연계 모집단은 0건이다. 역사적 후보 자격은 '+('충족했다.' if verify['historical_eligible'] else '충족하지 못했다.'),'',
           '동일한 거래 순서와 일일 한도에서 A는 독립 C, B는 rare64 추천과 예약, V는 여기에 슬롯 가치 검사를 적용한다. 개발·최종 경계에서 각 정책의 잔여 슬롯과 추가 검토 수를 이어갔다.','',
           '| 비교 | 구간 | 전체 N | 검토 R 대조→후보 | 적발 TP | 오탐 FP | 미적발 FN | 추가/이탈 검토 | 추가/이탈 적발 | 손실 절감 원단위 | U | 95% 구간 3일 | 1일 / 7일 민감도 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for name in ('V-A','V-B','B-A'):
        for w,window in [('dev','개발'),('final','최종'),('pooled','합산')]:
            r=table[name][w];a=r['reference'];b=r['candidate']
            series=[f"{a[k]:,}→{b[k]:,}" for k in ('R','TP','FP','FN')]
            ci={k:'['+', '.join(num(n) for n in val)+']' for k,val in r['ci'].items()}
            lines.append(' | '.join(['| '+name,window,f"{b['N']:,}",*series,f"{r['added']}/{r['lost']}",f"{r['added_tp']}/{r['lost_tp']}",str(r['benefit']),num(r['U']),ci.get('3','—'),ci.get('1','—')+' / '+ci.get('7','—')+' |']))
    lines+=['','## 교환과 폴백','']
    for arm in ('B','V'):
        s=verify['pairs'][arm]['spare'];x=verify['pairs'][arm]['exchange'];q=verify['collision_calibration'][arm]
        rate=q['scored_collisions']/q['covered'] if q['covered'] else None
        lines.append(f"- {arm}의 여유 슬롯 {s['count']}건에서 사기 {s['added_tp']}건, 효용 {s['benefit']}이었다. 교환 {x['count']}쌍에서 추가·이탈 적발 {x['added_tp']}/{x['lost_tp']}건, 효용 {x['benefit']}이었다. 교환은 {x['days']}일에 걸쳤고 직전 7일 같은 시각의 수요를 당일 한도로 환산·올림했을 때 충돌 전례가 없었던 쌍은 {x['no_prior_collision']}개였다. q 가용 {q['covered']}/{q['N']}건에서 평균 예측 {num(q['mean_q'])}, 실제 충돌률 {num(rate)}이었다.")
    flow=verify['V_minus_B_flow']['pooled']
    for k,title in [('C_only_V','V가 보존한 C 검토'),('extra_only_B','V가 포기한 B 추가 검토'),('extra_only_V','V에서 새로 생긴 추가 검토'),('C_only_B','V에서 추가로 이탈한 C 검토')]:
        f=flow[k];lines.append(f"- {title}는 {f['rows']}건, 이 중 사기 {f['frauds']}건으로 V−B 손익은 {f['V_minus_B_benefit']}이었다.")
    lines+=['', '모델 지지와 폴백은 날짜별로 고정했다. 괄호 안 수치는 최솟값인 고유 거래·날짜·클래스별 거래 수다. p는 20·2·2, q는 20·3·2, p_C는 12·3·2를 사용했다. 각 날짜에 동일 질량을 주고 같은 날 같은 표적의 중복을 나누었다. 28개 직전 완결일 이내 자료를 사용했고 각 입력이 해당 모델의 학습 최솟값·최댓값을 벗어나면 C로 복귀했다.','',
           '| 구간 | V 검사 제안 통과 | 유효 가치 비교 | 가치 승인 / 거부 | 지지·범위 폴백 | 미결 / 미확인 라벨 |',
           '|---|---:|---:|---:|---:|---:|']
    for w in ('dev','final','pooled'):
        r=table['V-A'][w];v=r['valid_value_checks'];fallback=r['fallback_eligible'];why=verify['reasons'][w];b=r['candidate']
        lines.append(f"| {w} | {v+fallback} | {v} | {why.get('value_accept',0)} / {why.get('value_reject',0)} | {fallback} | {b['unresolved']} / {b['unknown']} |")
    lines+=['','합산 폴백 사유와 발생 건수는 '+', '.join(f'{k} {v}' for k,v in verify['reasons']['pooled'].items() if k.endswith(('_support','_domain')))+'이다. 모든 날짜의 적합 시각·최대 학습 시각·라벨 가용 시각·계수·고유 지지는 [적합 기록](../'+phases['historical'].name+'/fits.json)에 있다.','', '## 추론 비용','']
    for arm,u in verify['costs']['pooled'].items():
        lines.append(f"- {arm} 단독 rare64 {u['rare_standalone']:,}회, 가치 모델 p/q/p_C {u['heads']['p']:,}/{u['heads']['q']:,}/{u['heads']['pc']:,}회. 가치 예측 세 모델의 CPU 실측 합계는 {sum(u['measured_prediction_seconds'].values()):.6f}초다. 충돌 검산용 별도 q 호출 {u['diagnostic_q_extra']}회는 정책 비용에서 분리했다.")
    for name in ('V-A','V-B','B-A'):
        r=table[name]['pooled'];room=r['positive_cost_room']
        lines.append(f"- {name}의 추가 호출 분모 {r['extra_calls']:,}회, 동일 단가 가정 손익분기 {num(r['break_even_per_call'])}. "+('분모 0으로 호출당 단가를 정의할 수 없다.' if r['extra_calls']==0 else '양의 비용 여력이 없다.' if room==0 else f'감당 가능한 호출당 손실 단위는 {num(room)}다.'))
    lines+=[f"- 재생 중 rare64 점수는 캐시에서 읽었다. 별도 CPU 실측에서는 같은 동결 모델·입력 {cost['rows']:,}건을 한 배치로 점수화했다. {cost['wall_seconds']:.6f}초, 행당 {1e6*cost['seconds_per_row']:.2f}μs, 캐시와 최대 절대 오차 {cost['max_error']:.3g}이다. 배치 시간은 장치의 단건 지연을 측정하지 않는다.",'',
        '## 재현과 증거','',f"합성 검사 {syn['passed']}개 통과, {syn['failed']}개 실패. 동결 B 검토 목록 SHA-256은 `{baseline['action_sha256']}`다. 최초 추천 가능일은 {baseline['first_eligible_day']}일이다. 주 구간은 날짜 3일 원형 블록 4,000회, seed 731이다. 적합 seed는 307이다.",'',
        '저장소 루트에서 아래 명령을 순서대로 사용한다. 완료된 단계는 영수증과 해시를 검증해 재사용한다. 단계별 시도·전체 해시와 실패 기록은 [산출물 색인](artifacts.json)에 있다.','',
        '```bash','bash scripts/start.sh e8 freeze','bash scripts/start.sh e8 dry-run','bash scripts/start.sh e8 synthetic','bash scripts/start.sh e8 baseline','bash scripts/start.sh e8 historical','bash scripts/start.sh e8 verify','bash scripts/start.sh e8 cost','bash scripts/start.sh e8 report','```','',
        '설정·동결 입력·코드·환경·시드·브랜치와 미커밋 파일 지문은 [동결 영수증](../'+phases['freeze'].name+'/result.json)에 있다. 개별 거래 ID가 있는 교환 자료는 비공개 시도 디렉터리에 보존했다. [독립 검산](../'+phases['verify'].name+'/result.json).','',
        '공식 후기 IEEE는 무라벨 485,866건이고 외부 모집단은 이전 연구에서 이미 사용했다. 독립 확증 보류이며 실제 운영은 C를 유지한다. 다음에 필요한 근거는 시간·거래가 분리된 새 결과 연계 모집단, 피드백 관측 마감과 사전 확정한 추론 단가·최소 효과다.']
    with (path/'REPORT_KO.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    return dict(policy='retain_C',historical_eligible=verify['historical_eligible'],confirmed=False,
                confirmation='deferred_no_qualified_linked_population',qualified_rows=0,
                criteria=dict(historical_delta=0,independent=freeze['confirmation']),synthetic=syn['passed'],
                failed_attempts=len(failures),index_sha256=sha(path/'artifacts.json'),report_sha256=sha(path/'REPORT_KO.md'))
