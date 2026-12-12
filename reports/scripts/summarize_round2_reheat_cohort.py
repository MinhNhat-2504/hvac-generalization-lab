"""Deterministic grouped reporting of the fully audited response collection."""
import json
import numpy as np
from run_round2_reheat_cohort import OUT,REPO,sha,write


def main():
    review_path=OUT/'verified_review.json';dataset_path=OUT/'dataset/schema_and_hashes.json';figure_path=OUT/'figure_review.json'
    review=json.loads(review_path.read_text());dataset=json.loads(dataset_path.read_text());figure=json.loads(figure_path.read_text())
    if review['status']!='complete_verified' or dataset['parent_review_sha256']!=sha(review_path) or figure['parent_review_sha256']!=sha(review_path):raise ValueError('Full collection provenance differs')
    for name,digest in dataset['artifacts'].items():
        if sha(OUT/'dataset'/name)!=digest:raise ValueError('Packed data differs')
    groups={}
    for group_key in ('building','climate','window'):
        groups[group_key]=[]
        values=sorted({r[group_key] for r in review['states']})
        if group_key=='building':values=sorted({r[group_key] for r in review['cases']},key=lambda s:int(s.rsplit('_',1)[1]))
        if group_key=='climate':values=sorted({r[group_key] for r in review['cases']})
        if group_key=='window':values=['unoccupied','arrival']
        for value in values:
            rows=[s for s in review['states'] if s[group_key]==value];effects=[s['closure_effect_5min_K'] for s in rows]
            possible=6 if group_key=='building' else 12 if group_key=='climate' else 18
            groups[group_key].append(dict(group=value,selected=len(rows),possible=possible,isolated=sum(s['closure_isolated'] for s in rows),informative=sum(s['closure_informative'] for s in rows),flat_states=sum(bool(s['flat_adjacent_segments']) for s in rows),
                closure_median_K=float(np.median(effects)) if effects else None,closure_min_K=min(effects) if effects else None,closure_max_K=max(effects) if effects else None))
    branches=[b for s in review['states'] for b in s['branches']]
    pressures=[];public_flows=[]
    for case in review['cases']:
        case_path=OUT/(case['case']+'.json')
        if sha(case_path)!=review['inputs'][case['case']]:raise ValueError('Case changed after audit')
        raw=json.loads(case_path.read_text())
        for state in raw['states']:
            values=state['public_origin']['raw_flow_valve_supply_water_pressure'][state['target']]
            pressures.append(values[4]);public_flows.append(values[0])
    statistics=dict(summary=review['summary'],groups=groups,
        selected_public_pressure_range_bar=[min(pressures),max(pressures)] if pressures else None,
        selected_public_airflow_proxy_range_m3s=[min(public_flows),max(public_flows)] if public_flows else None,
        max_delayed_sensor_physical_gap_K=max((b['delayed_public_vs_physical_max_gap_K'] for b in branches),default=0),
        max_nontarget_first_effect_K=max((b['nontarget_first_effect_max_K'] for b in branches),default=0),
        max_flow_drift_10to30min_m3s=max((max(b['flow_drift_m3s'][1:6]) for b in branches),default=0),
        max_supply_drift_10to30min_K=max((max(b['sat_drift_K'][1:6]) for b in branches),default=0),
        max_water_drift_10to30min_K=max((max(b['water_drift_K'][1:6]) for b in branches),default=0),
        packed_rows=dataset['rows'],packed_intervention_rows=dataset['intervention_rows'])
    lines=['# Đợt đo đáp ứng reheat mở rộng trên sáu tòa nhà','',
        'Đã hoàn tất thu dữ liệu, kiểm chứng, đóng gói và hình cơ chế. Đây là tập can thiệp có đối chứng trên **training đã công bố**, không phải xác nhận hiệu năng trên tòa nhà chưa thấy.','',
        '## Thiết kế khóa trước khi chạy','',
        'Sáu building_train_1/2/4/5/7/8 × Denver/Fairbanks/Phoenix, đủ 18 scenario. Mỗi scenario phát lại 882 bước V12 nguyên trạng, kiểm tra từng scalar và lệnh đối chứng. Trong mỗi cửa sổ ngoài giờ [432,864) và arrival [864,882), chọn frame công khai phù hợp sớm nhất; VAV hợp lệ có số nhỏ nhất. Ngoài giờ yêu cầu headcount=0, arrival yêu cầu headcount>0; airflow, valve, water>SAT và pump phải có sẵn. Không ép bật, không thay trạng thái thiếu sau khi xem outcome.','',
        'Mỗi checkpoint: reference, sham và valve fraction 0/.05/.10/.25/.50/1; chỉ một van thay đổi, mọi lệnh khác giữ nguyên. Cùng state nhiệt/boiler/clock và RNG Python/NumPy/Numba. Bảy bước mỗi nhánh để có đủ nhãn cảm biến đến trễ cho sáu mốc vật lý 5–30 phút. Telemetry solver/coil là chẩn đoán riêng, không phải đầu vào học.','',
        '## Coverage và đối chứng','']
    s=statistics['summary']
    lines.append(f"Đủ **{s['cases']}/18 scenario**, **{s['selected_checkpoints']}/{s['possible_checkpoints']} checkpoint**; {s['native_prefix_steps']:,} bước prefix và {s['branch_steps']:,} bước nhánh. Đóng van có thay đổi coil và cô lập flow/SAT/water bước đầu ở {s['informative_closure']}/{s['selected_checkpoints']} trạng thái. Các trạng thái yếu/không cô lập vẫn giữ nguyên.")
    for key,title in (('building','Theo tòa nhà'),('climate','Theo khí hậu'),('window','Theo cửa sổ')):
        lines+=['',f'### {title}','','| Nhóm | Chọn / tối đa | Cô lập | Có tín hiệu closure | Có đoạn plateau | Median closure 5 phút (K) |','|---|---:|---:|---:|---:|---:|']
        for row in groups[key]:
            value='không có' if row['closure_median_K'] is None else f"{row['closure_median_K']:.6f}"
            lines.append(f"| {row['group']} | {row['selected']}/{row['possible']} | {row['isolated']} | {row['informative']} | {row['flat_states']} | {value} |")
    lines+=['','### Ca thiếu support được giữ lại','','| Scenario | Số checkpoint | Cửa sổ thiếu |','|---|---:|---|']
    for case in review['cases']:lines.append(f"| {case['case']} | {case['states']} | {', '.join(case['absent_windows']) or 'không'} |")
    lines+=['','## Cơ chế và timing có thể kết luận','',
        f"Closure effect vật lý 5 phút nằm trong **{s['closure_5min_range_K']} K**; {s['monotone_temperature_states']}/{s['selected_checkpoints']} state có ladder nhiệt độ đơn điệu và {s['states_with_flat_ladder']}/{s['selected_checkpoints']} có ít nhất một đoạn phẳng theo ngưỡng đã khóa. Không biến các tỷ lệ này thành ước lượng cho mọi phòng/tòa nhà.",
        '',f"Sai lệch lớn nhất giữa paired public sensor effect ở observation 2–7 và paired physical effect bước 1–6: **{statistics['max_delayed_sensor_physical_gap_K']:.9g} K**. Nhãn effect 5–30 phút chỉ quan sát được sau 10–35 phút kể từ lệnh; thời điểm sẵn có được ghi thành một cột riêng.",
        '',f"Bước đầu, thay đổi nhiệt lớn nhất ở phòng không phải mục tiêu là **{statistics['max_nontarget_first_effect_K']:.6f} K**. Giữ lệnh các phòng khác không khóa nhiệt coil/hydraulics của chúng. Hiệu ứng là can thiệp một van trong mạng HVAC, không nhận dạng độc lập một coil.",
        '',f"Trong 10–30 phút, drift tối đa flow/SAT/water lần lượt **{statistics['max_flow_drift_10to30min_m3s']:.6g} m³/s / {statistics['max_supply_drift_10to30min_K']:.6f} K / {statistics['max_water_drift_10to30min_K']:.6f} K**. Vì vậy tách kết luận first-step đã audit khỏi đường dài có feedback mixed-air/boiler.",
        '','## Bộ dữ liệu cho bước học tiếp theo','',
        f"Đã đóng gói **{dataset['rows']} hàng** gồm **{dataset['intervention_rows']} hàng sáu mức can thiệp**, còn reference/sham giữ để audit. Mỗi checkpoint có nhiều nhánh/horizon tương quan; không coi số hàng là số quan sát độc lập.",
        '',
        '- `dataset/public/`: features công khai tại origin, hai trend nhận được từ quá khứ, nhãn effect công khai đến trễ, thời điểm label sẵn có, action role và metadata/geometry công khai có hash.',
        '- `dataset/private_diagnostics/`: nhãn nhiệt vật lý riêng cho kiểm chứng; không đưa vào model features hoặc trộn thành nhãn công khai.',
        '- `dataset/schema_and_hashes.json`: schema, đơn vị, phạm vi và hash từng artifact; không có gain/Kv/wall/mass/coil/reward riêng trong public features.',
        '','Sáu test pass: bốn test ladder/selection và hai test đóng gói chống dữ liệu riêng/tương lai đi vào features, đúng horizon và delay. Review tái dựng lựa chọn sớm nhất, đối chứng sham, clock/headcount, delivery từng valve và hash input. Prefix V12 phải khớp đầy đủ trước khi case được chấp nhận.','',
        f"Độ phân giải dương nhỏ nhất của ladder là 5%; không xác định được chính xác knee dưới mức này. Áp suất công khai tại checkpoint nằm trong {statistics['selected_public_pressure_range_bar']} bar; pressure/SAT/airflow không được can thiệp riêng trong đợt này. Không suy ra gain áp suất hoặc luật coil tổng quát từ plateau van.",'',
        '## Quyết định','',
        'Đã có dữ liệu có đối chứng rộng hơn chuỗi bốn prefix trước. Đợt này **không fit controller mới và chưa có V13/notebook để nộp**. Bước kế tiếp có thể học/kiểm tra mô hình response từ public features và public delayed labels theo split nhóm tòa nhà được khóa trước; muốn kết luận cải thiện comfort/Kaggle vẫn cần closed-loop và một cohort mới chưa dùng. Không chọn curve/threshold từ plot rồi gọi đó là kiểm chứng độc lập.','',
        'Paper chỉ bổ sung cục bộ; giữ nguyên R1, dữ liệu cũ và các nhánh thất bại, không push GitHub hoặc sửa OpenReview.','']
    report=REPO/'reports/ROUND2_REHEAT_COHORT_20261203.md';report.write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'expanded_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(review_path),dataset_schema_sha256=sha(dataset_path),figure_review_sha256=sha(figure_path),report_sha256=sha(report),statistics=statistics))
    print('EXPANDED_REHEAT_REPORT_COMPLETE',json.dumps(s))


if __name__=='__main__':main()
