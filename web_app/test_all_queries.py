# -*- coding: utf-8 -*-
import sys
sys.path.append('web_app')
import clinical_brain

test_cases = [
    "tôi bị bỏng bô xe máy phồng rộp da đau rát quá",
    "em ăn cá bị hóc xương đau chói họng không nuốt được",
    "tôi bị đau dạ dày cồn cào sau khi uống cà phê",
    "sáng nay ngủ dậy bị đau vai gáy vẹo cả cổ không quay được",
    "nửa đêm hay bị chuột rút bắp chân đau điếng người",
    "hôm qua uống nhiều rượu say bí tỉ sáng nay đau đầu buồn nôn",
    "bị ong vò vẽ đốt sưng vù bàn tay buốt quá",
    "bị chó nhà hàng xóm cắn vào bắp chân chảy máu",
    "tôi bị sốt xuất huyết ngày thứ 4 người mệt lả",
    "dạo này hay bị chóng mặt nhà cửa quay cuồng khi đứng dậy",
    "dạo này tôi hay bị đau nhức ở mạn sườn phải khi chạy bộ mệt mỏi",
    "em bé bị sốt và nổi nốt đỏ ngứa ngáy vùng lưng bụng"
]

for q in test_cases:
    res = clinical_brain.process_query(q)
    print("Q:", q[:45], "...")
    print("   -> Diag:", res["diagnosis_name"])
    print("   -> Triage:", res["triage"])
    print("   -> Chips:", res["chips"][:2])
    print()
