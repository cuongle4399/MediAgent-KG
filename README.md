# MediAgent-KG: He Thong Tac Tu Doi Thoai Y Te Da Buoc Tu Chu & Kiem Chung Tri Thuc Do Thi

**Hoc phan:** Tuong tac Nguoi - May (HCI) - Truong Dai hoc Quy Nhon  
**Giang vien huong dan:** TS. Le Quang Hung  
**Sinh vien thuc hien:** Le Quoc Cuong (MSSV: 4651050031) - Lop: CNTT K46  

---

## 1. Gioi thieu De tai
MediAgent-KG la he thong tac tu doi thoai y te tu chu nham khac phuc triet de hai hiem hoa lon nhat cua cac mo hinh ngon ngu lon (LLM) trong y te:
1. **Ao giac y khoa (Medical Hallucination):** Tu y ke don thuoc trai phac do hoac vi pham di ung tien su.
2. **Ao giac so hoc (Arithmetic Hallucination):** Sai sot khi tinh toan thang diem lam sang (CURB-65) va muc loc cau than (eGFR).

He thong giai quyet bang kien truc da tang ket hop:
- **Hoi benh chu dong giam Entropy Shannon:** Thu hep khong gian benh sau trung binh 2.38 luot hoi.
- **Chot chan Do thi Tri thuc Neo4j:** Kiem tra bat buoc nhom duoc ly va chan dung nguy co soc phan ve.
- **Module tinh toan tat dinh:** Tinh toan chinh xac 100% chi so lam sang bang ham toan hoc.
- **Chot chan Cap cuu do 115:** Tu dong ngat hoi thoai khi phat hien dau hieu nguy kich (nhu hoi chung vanh cap).

---

## 2. Cau truc Thu muc Du an
```text
MediAgent-KG/
|-- web_app/              # Ma nguon Web Platform (HTML, CSS, JS, server.py, clinical_brain.py)
|-- data/                 # Du lieu thuc nghiem (8 benchmark cases, 10.250 ngu lieu, DrugBank KG, ICD-10)
|-- ui_design/            # Ban thiet ke giao dien (Screenshots, dac ta HCI)
|-- experiments/          # Script danh gia thuc nghiem tu dong
|-- docs/                 # Slide thuyet trinh va bao cao tieu luan (PDF/PPTX/DOCX)
|-- run_mediagent.bat     # File khoi dong nhanh ung dung tren Windows
|-- .gitignore            # Bo qua tep tam
`-- README.md             # Huong dan va thong tin de tai
```

---

## 3. Ket qua Thuc nghiem Kiem chuan
He thong duoc kiem thu doi chung tren 8 ca benh an lam sang phuc tap:
- **Do chinh xac chan doan:** 100% (so voi Passive LLM: 37.5%, CoT: 75.0%).
- **Ty le thu thap trieu chung:** 100% nho co che Interactive Quick Chips.
- **Do an toan ke don:** 100% (triet tieu hoan toan vi pham di ung).
- **Tinh toan so hoc:** 100% (nho module Python tat dinh).
- **Diem danh gia SUS (System Usability Scale):** 84.5 / 100 (Hang A - Xuat sac).

---

## 4. Huong dan Cai dat & Chay He thong
Yeu cau moi truong: Python 3.10 tro len. He thong thiet ke theo kien truc Zero-dependency (khong can cai them framework ngoai).

### Cach 1: Chay truc tiep bang tep bat (Windows)
Nhay dup vao tep `run_mediagent.bat` o thu muc goc. Trinh duyet se tu dong mo dia chi: `http://localhost:8080/index.html`.

### Cach 2: Chay bang dong lenh Terminal
```bash
python web_app/server.py
```
Sau do mo trinh duyet truy cap `http://localhost:8080/index.html`.

### Chay script kiem chuan thuc nghiem:
```bash
python experiments/run_benchmark_eval.py
```
