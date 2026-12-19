# Báo cáo mô hình tái lập

Bài báo tiếng Việt theo bố cục IEEE conference A4, giữ sáu phần của bảng phân công T4.2.
PR [#13](https://github.com/duckling2211/ml-nlp-project/pull/13) đã được approve và merge
vào `develop` ngày 19/12/2026. Kết quả đối chiếu rubric gốc `ml-model_3.pdf` được ghi
trong `rubric_status.json`: nội dung hoàn tất, còn các hạng mục nhỏ deferred.
Metadata build được giữ nguyên theo bản đã merge; không coi các mục deferred là đã
được xử lý chỉ vì change được archive.

Từ thư mục gốc, Python 3.12 (Windows, Linux hoặc macOS):

```sh
python -m pip install -r requirements.txt -r report/requirements.txt
python -m report.build_report --validate-only
python -m report.build_report
python -m pytest -q
```

Compiler Typst và trình đọc PDF được khóa phiên bản trong `requirements.txt`.
Font TeX Gyre Termes 2.004 (tương thích Times, hỗ trợ tiếng Việt) cùng giấy phép
được đóng gói, khóa SHA-256 trong
`font_hashes.json`. Compiler không tìm font hệ thống, không dùng package
Typst từ mạng; timestamp cố định. Cài dependency cần mạng, nhưng build sau
khi cài không cần mạng, GPU hay trọng số. Không chạy script training/evaluate.

Bố cục hai cột, thân bài 10 pt, tiêu đề 22 pt, Tóm tắt (hoặc Abstract) và Index Terms, mục
đánh số La Mã, tiểu mục A/B/C, bảng đánh số La Mã và tài liệu tham khảo IEEE.
Kích thước vùng chữ tham chiếu IEEEtran 1.8b conference: rộng 43 pc, khe cột
1 pc, cao khoảng 9.25 inch, lề trên 0.75 inch. Mẫu được dựng bằng Typst;
không dùng lớp LaTeX IEEEtran. Ghi chú build/trạng thái review nằm ngoài bài báo.

`main.typ` là nguồn sửa được; `references.bib` chứa tài liệu tham khảo.
`src/reporting/evidence.py` xác minh nguồn rồi sinh `generated/data.json`.
Các panel SVG learning curves được dựng từ CSV đã pin, không chạy mô hình;
font từng phần tử được bind trực tiếp vào tệp font đóng gói.
`build_manifest.json` ghi hash đầu vào/đầu ra, phiên bản công cụ, model ID,
snapshot, ngưỡng, mapping nhóm nhận định–nguồn và các giới hạn bằng chứng.
Không yêu cầu byte PDF giống nhau giữa mọi hệ điều hành; nội dung, font,
thứ tự trang và số liệu phải nhất quán. CI build PDF bằng test trên cả
Ubuntu và Windows; chỉ kiểm tra trực quan tại môi trường macOS đã thực hiện.

Nguồn được pin trong `evidence_sources.json`. Sai hash, mất hình, lệch model,
ngưỡng, population hoặc epoch sẽ làm build thất bại. Không cập nhật checksum
để bỏ qua lỗi: phải review nguồn thay thế và danh tính thí nghiệm trước.
Các bảng lấy số từ artifact; khi thêm nhận định định lượng mới phải thêm
nguồn vào mapping và đọc giá trị qua evidence adapter, tránh chép số vào mẫu.

Build chỉ đọc aggregate, metadata, hình đã lưu và một bundle dự đoán đã khóa
để kiểm tra nhãn của bốn ví dụ lỗi đã chọn. Không mở raw test, snapshot văn
bản test đầy đủ hoặc model weights. Văn bản ví dụ trích từ artifact diagnostics;
checksum snapshot trong artifact này khác bản chuẩn và chưa được xác minh lại.
Metadata riêng được xác nhận khác biệt LF/CRLF. Không coi nguồn văn bản ví dụ
là đã kiểm chứng đầy đủ. Calibration/OOF/XAI/sensitivity/bootstrap bổ sung
chưa đủ provenance không được dùng làm kết luận định lượng chính.

Kiểm tra bố cục sau khi sửa (Poppler chỉ cần ở máy review, không cần cho build):

```sh
pdftoppm -r 120 -png report/model_report.pdf tmp/pdfs/report
```

Tạo `tmp/pdfs` trước khi render; xem mọi trang ở độ phóng đại đọc được, kiểm tra
dấu tiếng Việt, bảng, tiêu đề trên bảng, chú thích dưới hình và tài liệu tham khảo.
Test tự động không thay thế review khoa học/trình bày của thành viên khác.

Nguồn thư mục tài liệu tham khảo được đối chiếu ngày 19/12/2026 với
[kho UIT-VSFC của tác giả](https://github.com/kietnv/uit-vsfc),
[ACL Anthology](https://aclanthology.org/2020.findings-emnlp.92/),
[model card VinAI](https://huggingface.co/vinai/phobert-base-v2) và
[bài Focal Loss](https://arxiv.org/abs/1708.02002).
Bố cục tham chiếu [IEEEtran](https://www.michaelshell.org/tex/ieeetran/)
và [gói IEEEtran trên CTAN](https://ctan.org/pkg/ieeetran).
