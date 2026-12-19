#show table.cell: set par(justify: false)
// IEEE conference layout, based on IEEEtran 1.8b default dimensions.
#let d = json("generated/data.json")
#let c = d.phobert.config
#set document(
  title: "Từ TF-IDF đến PhoBERT: Phân tích cảm xúc phản hồi sinh viên về giảng viên trên UIT-VSFC",
  author: ("Trịnh Tấn Phát", "Lê Minh Đức", "Tạ Văn Đức"),
)
#set page(paper: "a4", margin: (left: 14.32mm, right: 14.32mm, top: 19.05mm, bottom: 43mm), columns: 2, numbering: none)
#set columns(gutter: 4.22mm)
#set text(font: "TeX Gyre Termes", size: 10pt, lang: "vi", fill: black, top-edge: 0.85em, bottom-edge: 0.15em)
#set par(justify: true, leading: 2pt, spacing: 0pt, first-line-indent: 1em)
#set heading(numbering: (..n) => if n.pos().len() == 1 { numbering("I.", n.pos().first()) } else { numbering("A.", n.pos().last()) })
#show heading.where(level: 1): it => {
  v(8pt)
  align(center, text(size: 10pt, weight: "regular", smallcaps(it)))
  v(4pt)
}
#show heading.where(level: 2): it => { v(5pt); text(size: 10pt, weight: "regular", style: "italic", it); v(3pt) }
#show raw: set text(font: "TeX Gyre Termes")
#set figure(gap: 4pt)
#show figure: set block(above: 7pt, below: 7pt)
#show figure.caption: set text(size: 8pt)
#show figure.where(kind: table): set figure(supplement: [TABLE], numbering: "I")
#show figure.where(kind: table): set figure.caption(position: top, separator: linebreak())
#show figure.where(kind: image): set figure(supplement: [Fig.], numbering: "1")
#let f(x) = str(calc.round(float(x), digits: 4))
#let pct(x) = str(calc.round(float(x) * 100, digits: 2)) + "%"
#let name(id) = (logreg: "LR", linear_svm: "SVM", phobert_weighted: "PhoBERT").at(id)
#let tbl(caption, cols, ..cells) = figure(
  { set text(size: 8pt); set par(first-line-indent: 0pt)
    table(columns: cols, stroke: none, inset: (x: 3pt, y: 3pt),
      table.hline(stroke: 0.6pt), ..cells.pos().slice(0, cols.len()),
      table.hline(stroke: 0.4pt), ..cells.pos().slice(cols.len()), table.hline(stroke: 0.6pt)) },
  kind: table, caption: caption)

#place(top + center, float: true, scope: "parent", clearance: 16pt)[
  #set par(first-line-indent: 0pt, justify: false)
  #align(center)[
    #text(size: 22pt)[Từ TF-IDF đến PhoBERT: Phân tích cảm xúc\ phản hồi sinh viên về giảng viên trên UIT-VSFC]
    #v(10pt)
    #text(size: 11pt)[Trịnh Tấn Phát, Lê Minh Đức, Tạ Văn Đức]
    #v(3pt)
    #text(size: 9pt)[Giảng viên: TS. Bùi Tiến Lên, ThS. Nguyễn Ngọc Đức và ThS. Võ Nhật Tân]
    #v(2pt)
    #text(size: 8pt, style: "italic")[Nhập môn Học máy, Trường Đại học Khoa học Tự nhiên -- ĐHQG-HCM]
  ]
]

#block[
#set text(size: 9pt, weight: "bold")
#set par(first-line-indent: 0pt)
Tóm tắt—Nghiên cứu này so sánh ba mô hình cho bài toán phân loại cảm xúc
ba lớp (tiêu cực, trung tính, tích cực) trên phản hồi của sinh viên về giảng
viên trong bộ dữ liệu UIT-VSFC: TF-IDF kết hợp Logistic Regression, TF-IDF
kết hợp Linear SVM và PhoBERT-base-v2. Dữ liệu giữ nguyên phép chia gốc gồm
#d.splits.at(0).n câu huấn luyện, #d.splits.at(1).n câu kiểm định và
#d.splits.at(2).n câu kiểm thử. Quy trình tiền xử lý bao gồm tách từ tiếng
Việt và xử lý các token đặc biệt; việc lựa chọn mô hình dựa trên Macro-F1
trên tập kiểm định. Trong các lần huấn luyện PhoBERT được ghi nhận, hàm mất
mát cross-entropy có trọng số lớp cho Macro-F1 kiểm định cao nhất. Với ngưỡng
nhận diện lớp trung tính được chọn trước và khóa lại khi đánh giá, PhoBERT đạt
accuracy #f(d.models.last().performance.accuracy) và Macro-F1
#f(d.models.last().performance.macro_f1) trên tập kiểm thử, so với
#f(d.models.first().performance.macro_f1) của Logistic Regression và
#f(d.models.at(1).performance.macro_f1) của SVM. Tuy nhiên, recall của lớp
trung tính vẫn còn hạn chế dù các chỉ số tổng hợp được cải thiện. Đường cong
học và các ví dụ lỗi được dùng để thảo luận thận trọng về hiện tượng quá khớp
và mất cân bằng lớp. Toàn bộ kết quả được tổng hợp từ các artifact thực
nghiệm đã ghi nhận; không thực hiện thêm suy luận trên tập kiểm thử cho báo
cáo này.
]
#v(5pt)
#block[
#set text(size: 9pt, weight: "bold")
#set par(first-line-indent: 0pt)
Index Terms—Vietnamese sentiment analysis, student feedback, UIT-VSFC,
TF-IDF, PhoBERT, class imbalance.
]

= Giới thiệu bài toán
Phản hồi của sinh viên cung cấp thông tin về trải nghiệm học tập và hoạt
động giảng dạy. Khi khối lượng nhận xét tăng, phân loại cảm xúc tự động có
thể hỗ trợ tổng hợp xu hướng để người phụ trách xem xét. Bài toán này vẫn
khó do câu ngắn, cách viết không chuẩn, phủ định và đánh giá pha trộn.

Nghiên cứu sử dụng UIT-VSFC @vsfc, giới hạn ở phản hồi về giảng viên
(#raw("topic == 0")). Với mỗi câu, mô hình dự đoán một trong ba nhãn:
tiêu cực (0), trung tính (1) hoặc tích cực (2). Hai đối chứng tuyến tính là
TF-IDF kết hợp Logistic Regression (LR) và Linear SVM. Mô hình ngữ cảnh là
PhoBERT @phobert, sử dụng checkpoint base-v2 @phobertv2.

Đóng góp của nghiên cứu gồm: xây dựng pipeline tiền xử lý có kiểm soát
nguồn dữ liệu; so sánh ba mô hình với lựa chọn trên dev; và phân tích kết
quả test đã khóa cùng đường cong học và ví dụ lỗi. Macro-F1 được ưu tiên
vì trung bình đều theo lớp, trong khi accuracy có thể che khuất lỗi ở lớp
hiếm. Kết quả chỉ phản ánh phép chia dữ liệu và các run được ghi nhận,
không chứng minh khả năng tổng quát sang cơ sở đào tạo khác.

= Dữ liệu và tiền xử lý
== Phân phối dữ liệu và giao thức chia tập
Giữ nguyên train/dev/test của UIT-VSFC sau lọc chủ đề, như @tab-data.
Train được dùng để khớp mô hình, từ điển và IDF; dev phục vụ lựa chọn cấu
hình, checkpoint và ngưỡng; test dành cho đánh giá chốt. Không gộp dev/test
vào train hoặc chia lại tập sau khi đã quan sát kết quả.

#tbl([PHÂN PHỐI DỮ LIỆU; ĐƠN VỊ: CÂU, TỶ LỆ (%)], (1.1fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr),
  [Tập], [Tổng], [Tỷ lệ], [Âm], [Trung], [Dương],
  ..d.splits.map(r => (r.split, r.n, r.pct_of_total, r.at("n_tiêu cực"), r.at("n_trung tính"), r.at("n_tích cực"))).flatten()) <tab-data>

Phép chia gốc của UIT-VSFC (~70%/10%/20%) (đã áp dụng 1 điều chỉnh nhãn trên train, 0 dòng bị loại; kiểm toán rò rỉ ghi nhận 0 câu trùng giữa train/dev/test) được giữ nguyên để bảo đảm khả
năng đối chiếu và tránh rò rỉ khi thử nghiệm lại; tuy nhiên, lớp trung tính
trên tập kiểm định chỉ có 32 câu (tỷ số 22.31) so với 74 câu trên tập kiểm
thử (19.26), nên biến động vài câu dự đoán có thể làm đổi mạnh F1.

Trên train, lớp trung tính chiếm #d.splits.first().at("pct_trung tính")%;
tỷ số số mẫu giữa lớp lớn nhất và nhỏ nhất là
#d.splits.first().imbalance_ratio. Sự mất cân bằng này là lý do cần xem
đồng thời Macro-F1, precision, recall và F1 từng lớp.

== Chuẩn hóa và kiểm soát nguồn
Văn bản được chuẩn hóa Unicode NFC trước khi đối chiếu câu trùng. Nhật ký
phân xử nhãn và danh tính snapshot gắn với metadata huấn luyện nhằm theo
dõi nguồn của mô hình. Mã băm phát hiện bản sao theo phép chuẩn hóa đã
chọn; riêng cơ chế này không loại trừ mọi dạng rò rỉ ngữ nghĩa.

Bộ tiền xử lý hỗ trợ giữ, bỏ hoặc chuẩn hóa điểm số, mốc giờ, emoticon và
placeholder. Các dấu hiệu phủ định, tương phản và giảm nhẹ được trích
trước tách từ để thử nghiệm đặc trưng ngữ cảnh. Trong lưới ablation đã
lưu, cả hai cấu hình tuyến tính thắng dùng chính sách
#raw(d.linear.logreg.params.policy), không ghép đặc trưng ngữ cảnh.
Kết quả này không khẳng định các dấu hiệu đó vô ích ngoài thiết lập đã thử.
Các nhãn token đặc biệt gồm `specialscore`, `specialtime`,
`specialplaceholder`, `specialemoticon` và `specialnumber`; ba cờ ngữ cảnh
được trích gồm `has_negation`, `has_contrast` và `has_diminisher`.
Nghiên cứu không sử dụng tăng cường dữ liệu tổng hợp hoặc nhân bản lớp hiếm
(oversampling); thay vào đó, trọng số lớp được dùng để xử lý mất cân bằng
mà không lặp lại 186 câu trung tính huấn luyện.

== Tách từ và độ dài đầu vào PhoBERT
PyVi tách từ trước bước BPE; revision tokenizer được cố định trong
metadata. PhoBERT dùng chính sách token
#raw(c.normalization_policy), khác chính sách tuyến tính đã chọn.
Phân phối độ dài chỉ được thống kê trên train, tính cả BOS/EOS.
#tbl([ĐỘ DÀI ĐẦU VÀO PHOBERT TRÊN TRAIN], (1.7fr, 1fr),
  [Thống kê], [Giá trị],
  [P50 / P95 / P99 (token)], str(d.profile.percentiles.P50) + " / " + str(d.profile.percentiles.P95) + " / " + str(d.profile.percentiles.P99),
  [Độ dài lớn nhất (token)], str(d.profile.maximum),
  [Độ dài giới hạn (token)], str(d.profile.selected_max_length),
  [Tỷ lệ câu bị cắt (%)], pct(d.profile.candidates.filter(x => x.max_length == d.profile.selected_max_length).first().truncation_rate)) <tab-length>
Độ dài giới hạn trong @tab-length được giữ nguyên cho huấn luyện và suy
luận. P95 đo được là #d.profile.percentiles.P95 token; đây là thống kê của
pipeline thực tế, không sử dụng con số ước lượng trong kế hoạch ban đầu.

= Lựa chọn mô hình và kiến trúc
== Các mô hình tuyến tính
TF-IDF biểu diễn tần suất n-gram có trọng số theo độ phổ biến trong tập
huấn luyện. LR dùng điều chuẩn L2 để hạn chế độ lớn hệ số. Linear SVM học
biên phân loại có trọng số lớp cân bằng. Đối với SVM, `LinearSVC(dual="auto")` được bọc trong `CalibratedClassifierCV` với
`method="sigmoid"`, `ensemble=True` để chuyển điểm margin thành xác suất
nội bộ (tách biệt với báo cáo calibration hậu kỳ bị loại khỏi kết luận ở
mục VI.A); không xem trực tiếp margin là xác suất. Các mô hình này là đối chứng từ vựng, có thể hạn chế
với phạm vi phủ định hoặc quan hệ ngữ cảnh dài.

== PhoBERT và đầu phân loại
PhoBERT là mô hình ngôn ngữ tiền huấn luyện tiếng Việt theo Transformer
encoder @phobert. Kiến trúc gồm embedding, các khối self-attention và
feed-forward, sau đó là đầu phân loại trên vector token đầu chuỗi.
GELU được dùng trong feed-forward; Softmax chuẩn hóa trọng số attention.
Đầu phân loại dùng dense với Tanh rồi chiếu ra logits của các lớp.
Softmax chuyển logits thành phân phối xác suất, trước khi áp dụng quy tắc
quyết định đã chọn trên dev.

#figure({
  set text(size: 8pt)
  set par(first-line-indent: 0pt, justify: false)
  align(center)[
    #box(stroke: 0.5pt, inset: 5pt, width: 94%)[Văn bản → NFC → PyVi → BPE]
    #linebreak()
    ↓
    #linebreak()
    #box(stroke: 0.5pt, inset: 5pt, width: 94%)[Embedding + vị trí → Transformer encoder\ Self-attention · Add & Norm · FFN (GELU)]
    #linebreak()
    ↓
    #linebreak()
    #box(stroke: 0.5pt, inset: 5pt, width: 94%)[Vector token đầu → Dropout → Dense (Tanh)\ → Dropout → Logits → Softmax]
  ]
}, caption: [Luồng phân loại PhoBERT; cấu hình và tham số đối chiếu từ đặc tả kiến trúc của dự án.]) <fig-architecture>
#tbl([THAM SỐ KIẾN TRÚC; ĐƠN VỊ: THAM SỐ], (1.5fr, 1fr),
  [Khối], [Số tham số],
  ..d.architecture.filter(r => r.component == "Tổng khối" or r.block == "Toàn mô hình").map(r => (r.block, r.params_total)).flatten()) <tab-architecture>
PhoBERT-base-v2 có từ điển 64.001 token, `max_position_embeddings = 258`,
12 tầng encoder, 12 đầu chú ý (64 chiều/đầu), kích thước ẩn 768, tầng trung
gian FFN 3.072 và `token_type_embeddings` kích thước 1 × 768; vector biểu
diễn câu lấy từ token `<s>`.
Toàn bộ tham số trong @tab-architecture được phép cập nhật khi fine-tune.
Sơ đồ @fig-architecture phân biệt hàm kích hoạt của encoder và đầu phân
loại, tránh đồng nhất GELU với Tanh.

= Cấu hình huấn luyện
== Tìm kiếm cấu hình tuyến tính
TF-IDF dùng n-gram từ một đến ba, #raw("min_df = 2") và sublinear TF.
Grid Search trên dev khảo sát C thuộc {0.1, 1, 10}, `class_weight`,
chính sách chuẩn hóa token (`policy`) và cờ ngữ cảnh (`discourse`); tiêu chí
chọn là Macro-F1. Cấu hình thắng dùng `max_iter = 1000` (LR) và
`max_iter = 5000` (SVM). Từ điển và IDF chỉ khớp trên train. Cấu hình thắng được trình
bày trong @tab-linear-config; LR dùng solver lbfgs với L2.
#tbl([CẤU HÌNH TUYẾN TÍNH ĐƯỢC CHỌN TRÊN DEV], (0.8fr, 0.6fr, 1.2fr, 1.1fr),
  [Mô hình], [C], [Trọng số lớp], [Ngữ cảnh],
  ..("logreg", "linear_svm").map(id => {
    let p = d.linear.at(id).params
    (name(id), str(p.C), p.class_weight, if p.discourse { "Có" } else { "Không" })
  }).flatten()) <tab-linear-config>
Đường cong học tuyến tính được ghi theo số mẫu train thực tế sau phân
tầng, không phải theo epoch. Tập dev giữ nguyên trong các lần đo.

== Fine-tune PhoBERT
Sử dụng AdamW, lịch learning rate tuyến tính có warmup, Dropout và Early
Stopping. Checkpoint được chọn theo dev Macro-F1. Thiết lập của run đã
lưu nằm trong @tab-phobert-config.
#tbl([THIẾT LẬP HUẤN LUYỆN PHOBERT], (1.8fr, 1fr),
  [Thiết lập], [Giá trị],
  [Learning rate ban đầu], str(c.learning_rate),
  [Weight decay], str(c.weight_decay),
  [Batch train / eval (câu)], str(c.batch_size) + " / " + str(c.eval_batch_size),
  [Epoch tối đa / patience], str(c.epochs) + " / " + str(c.patience),
  [Warmup (% bước)], pct(c.warmup_ratio),
  [Cắt gradient tối đa], str(c.max_grad_norm),
  [Dropout / seed], str(c.dropout) + " / " + str(c.seed)) <tab-phobert-config>
Ba hàm mất mát được so sánh: cross-entropy (CE) chuẩn làm đối chứng không
trọng số; weighted CE với trọng số $w_c = N / (K dot N_c)$ bằng [0.9360,
14.6344, 0.5367] (phạt lỗi lớp trung tính gấp 27.27 lần lớp tích cực) để bù
mất cân bằng trực tiếp trong gradient; và Focal Loss ($gamma in {1.5, 2.0}$)
giảm đóng góp của mẫu dễ đoán @focal. Lịch learning rate tuyến tính ghi nhận
giảm qua 5 epoch: 1.778e-5 → 1.333e-5 → 8.89e-6 → 4.44e-6 → 0.0. Quá trình
tinh chỉnh PhoBERT so sánh có kiểm soát 4 biến thể mất mát trên cùng siêu
tham số cơ bản; ngưỡng $tau$ được chọn riêng trên dev sau huấn luyện.

== Chỉ số và quy tắc quyết định
Với mỗi lớp, $F_1 = (2 P R) / (P + R)$; Macro-F1 là trung bình F1 không trọng
số của các lớp. Weighted-F1 dùng trọng số theo support. Accuracy là tỷ lệ
nhãn dự đoán đúng trên toàn tập. Các bảng điểm sử dụng thang 0–1.

Ngưỡng trung tính được chọn trên dev và khóa trước đánh giá test. Nếu
xác suất trung tính đạt ngưỡng, mô hình dự đoán lớp trung tính; nếu không,
chọn lớp có xác suất cao hơn trong hai lớp còn lại. Ngưỡng của LR, SVM và
PhoBERT lần lượt là #d.models.first().decision_rule.tau,
#d.models.at(1).decision_rule.tau và #d.models.last().decision_rule.tau.

= Kết quả thực nghiệm
== Lựa chọn mô hình trên dev
#tbl([CHECKPOINT TỐT NHẤT THEO LOSS; THANG 0–1; ARGMAX], (1.2fr, 0.55fr, 0.8fr, 0.8fr, 0.8fr),
  [Loss], [Epoch], [Train F1], [Dev F1], [Dev acc.],
  ..d.phobert.results.map(r => (r.variant_id, str(r.best_epoch), f(r.train_macro_f1), f(r.dev_macro_f1), f(r.dev_accuracy))).flatten()) <tab-loss>
Weighted CE có dev Macro-F1 cao nhất trong các run PhoBERT đã lưu.
Loss giữa các mục tiêu có trọng số khác nhau không nên so sánh trực tiếp.
Đối với tuyến tính, train/dev tại cấu hình thắng nằm trong @tab-dev.
#tbl([TRAIN/DEV CỦA MÔ HÌNH TUYẾN TÍNH; THANG 0–1; ARGMAX], (0.7fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr),
  [Mô hình], [Train acc.], [Dev acc.], [Train F1], [Dev F1],
  ..("logreg", "linear_svm").map(id => {
    let r = d.linear.at(id)
    (name(id), f(r.train.accuracy), f(r.dev.accuracy), f(r.train.macro_f1), f(r.dev.macro_f1))
  }).flatten()) <tab-dev>
Không diễn giải trực tiếp chênh lệch dev argmax với test có ngưỡng thành
mức suy giảm do dịch chuyển phân phối, vì quy tắc quyết định đã khác nhau.

== Kết quả trên tập test đã khóa
#tbl([SO SÁNH TEST VỚI NGƯỠNG TRUNG TÍNH ĐÃ KHÓA; THANG 0–1], (0.9fr, 1fr, 1fr, 1fr),
  [Mô hình], [Accuracy], [Macro-F1], [Weighted-F1],
  ..d.models.map(m => (name(m.id), f(m.performance.accuracy), f(m.performance.macro_f1), f(m.performance.weighted_f1))).flatten()) <tab-test>
#tbl([CHỈ SỐ TỪNG LỚP TRÊN TEST; THANG 0–1; SUPPORT: CÂU], (0.7fr, 0.8fr, 0.7fr, 0.7fr, 0.7fr, 0.65fr),
  [Mô hình], [Lớp], [P], [R], [F1], [n],
  ..d.models.map(m => ("negative", "neutral", "positive").map(k => {
    let r = m.performance.per_class.at(k)
    (name(m.id), (negative: "Âm", neutral: "Trung", positive: "Dương").at(k), f(r.precision), f(r.recall), f(r.f1), str(r.support))
  }).flatten()).flatten()) <tab-class>
PhoBERT weighted đạt Macro-F1 test cao nhất trong phép so sánh (@tab-test).
Tuy vậy, recall trung tính trong @tab-class còn thấp hơn các lớp phổ biến.
Accuracy cao vì thế chưa đủ để kết luận mô hình giải quyết tốt lớp hiếm.
Không có khoảng tin cậy hoặc kiểm định với provenance tương thích được
xác nhận trong phạm vi báo cáo này; các chênh lệch chỉ được mô tả theo điểm
ước lượng, không khẳng định ý nghĩa thống kê.

== Đường cong học và ma trận nhầm lẫn
#figure(image("generated/classical_curves.svg", width: 100%), scope: "parent", placement: top,
  caption: [Đường cong LR và SVM theo số mẫu train; tập dev cố định. Các điểm lấy từ log thực nghiệm đã lưu.]) <fig-classical>
#figure(image("generated/phobert_curves.svg", width: 100%), scope: "parent", placement: top,
  caption: [PhoBERT weighted CE: loss, accuracy và Macro-F1 trên train/dev theo epoch. Loss train dùng cột đánh giá train, không dùng batch loss.]) <fig-phobert>
Đường cong @fig-classical cho thấy dev không tăng đơn điệu ở mọi cỡ mẫu,
trong khi khoảng cách train/dev còn đáng kể. Với PhoBERT weighted CE
(@fig-phobert), dev Macro-F1 đạt cực đại trước epoch cuối dù train vẫn cao.
Cụ thể, train loss giảm từ 0.6390 (epoch 1) xuống 0.1539 (epoch 5), trong khi
dev loss chạm đáy ở epoch 2 (0.5756) rồi tăng lên 0.9112 (epoch 4) và 0.9253
(epoch 5, +0.3498 so với đáy); dev Macro-F1 đạt đỉnh ở epoch 4 (0.8462) rồi
giảm còn 0.8336 ở epoch 5 nên `patience = 2` không dừng sớm trước epoch 5.
Ở mô hình tuyến tính (@fig-classical), dev Macro-F1 của LR tăng từ 0.6691
(n = 818) lên 0.7419 (n = 8.166), còn SVM dao động (đỉnh 0.6462 ở n = 4.083,
giảm còn 0.6280 ở n = 8.166). Diễn biến phù hợp với overfitting ở giai đoạn
muộn; chưa đủ tách riêng đóng góp của Dropout, L2 hay Early Stopping.

#figure(image("../docs/figures/confusion_matrix_test.png", width: 100%), scope: "parent", placement: top,
  caption: [Ma trận nhầm lẫn test của ba mô hình. Hàng là nhãn thật, cột là dự đoán; số đếm theo câu.]) <fig-confusion>
#let cm = d.models.last().confusion_matrix
Trong nhóm trung tính của PhoBERT (@fig-confusion), có #cm.at(1).at(1)
câu đúng, #cm.at(1).at(0) câu nhầm sang tiêu cực và #cm.at(1).at(2) câu
nhầm sang tích cực. Số đếm gợi ý cần xem xét cách diễn đạt mô tả hoặc đánh
giá pha trộn, nhưng không xác nhận mọi câu trong một ô có cùng nguyên nhân.

= Thảo luận và phân tích lỗi
== Overfitting, mất cân bằng và giới hạn bằng chứng
#tbl([SO SÁNH TRAIN/DEV/TEST; THANG 0–1 (TR/DEV: ARGMAX, TE: τ)],
  (1.15fr, 0.85fr, 0.85fr, 0.85fr, 0.85fr, 0.85fr, 0.85fr),
  [Mô hình], [Tr F1], [Dev F1], [Te F1], [Tr–Te], [Neu Tr], [Neu Te],
  [LR], [0.9795], [0.7419], [0.7285], [0.2511], [0.9487], [0.3393],
  [SVM], [0.8609], [0.6280], [0.7099], [0.1510], [0.6171], [0.2857],
  [PhoBERT], [0.9569], [0.8462], [0.8181], [0.1388], [0.8958], [0.5263]) <tab-overfit>
Cả ba mô hình đạt Accuracy huấn luyện rất cao (LR: 0.9940, SVM: 0.9778,
PhoBERT: 0.9863), không có dấu hiệu underfitting. Khoảng cách Macro-F1
Train–Test (@tab-overfit) và khoảng cách ở lớp trung tính (LR: 0.6094, SVM:
0.3314, PhoBERT: 0.3695) cho thấy hiện tượng overfitting trên 186 câu trung
tính huấn luyện; cần lưu ý chênh lệch này gộp cả việc chuyển từ argmax sang
ngưỡng $tau$ khi đánh giá test. Các biện pháp giảm overfitting đã áp dụng gồm
điều chuẩn L2 (LR/SVM), `weight_decay = 0.01`, `Dropout = 0.1`, cắt gradient
1.0, chọn checkpoint trên dev (`patience = 2`) và trọng số lớp. Thiếu nhiều
seed và tập ngoài miền nên chưa tách riêng được phương sai chia tập, thiếu
dữ liệu lớp hiếm và sai nhãn.

PhoBERT cải thiện các điểm ước lượng trong thiết lập đã ghi nhận, song
chưa thể kết luận ưu thế cho mọi miền hoặc điều kiện vận hành. Các báo
cáo calibration, OOF, XAI, sensitivity và bootstrap bổ sung chưa đủ bằng
chứng nguồn tương thích được loại khỏi kết luận định lượng chính.

== Ví dụ lỗi và giả thuyết ngôn ngữ
Trên 2.290 câu test, tổng số lỗi là 200 (LR, sai 55/74 trung tính), 203 (SVM,
sai 59/74 trung tính) và 104 (PhoBERT, sai 44/74 trung tính); chỉ số `idx`
được đánh trên tập test đã khóa.

#v(3pt)
#let lbl(y) = ("Âm", "Trung", "Dương").at(int(y))
#for e in d.examples {
  block(breakable: false, inset: (left: 6pt), stroke: (left: 1.5pt + luma(190)))[
    #set text(size: 8.8pt)
    #set par(first-line-indent: 0pt, justify: false)
    *#e.model, idx #e.idx, #lbl(e.y_true) → #lbl(e.y_pred):* “#e.text”
  ]
  v(3pt)
}
#v(2pt)
#[
  #set par(first-line-indent: 0pt, justify: false)
  *Giả thuyết cho từng ví dụ minh họa:*
  - *logreg, idx 27:* cụm mô tả ngắn thiếu từ cực tính nên mô hình từ vựng nghiêng về lớp đa số (Dương, 62.11% train).
  - *logreg, idx 55:* chứa token chuẩn hóa dấu hai chấm (`doubledot`) cùng các từ “không”, “nhưng”, “khủng” kéo điểm về âm dù khung câu mang nghĩa khen ngợi.
  - *phobert, idx 57:* cụm “bài tập khó” lấn át vế tích cực “có lời giải”.
  - *phobert, idx 123:* cấu trúc đề xuất “cần có ... hơn” dễ giống nhận xét góp ý/tiêu cực trong train dù ý chính khen giảng viên.
]
Các ví dụ được trích từ artifact diagnostics đã lưu; nhãn và dự đoán
được đối chiếu với bundle dự đoán test đã khóa. Văn bản không được xác
minh lại từ raw test hoặc snapshot đầy đủ. Checksum snapshot văn bản
trong diagnostics khác bản chuẩn; vì vậy trích dẫn chỉ có giá trị minh
họa với giới hạn nguồn này.

Câu mô tả ngắn có thể thiếu dấu hiệu cảm xúc rõ ràng. Câu chứa “không”
hoặc “nhưng” có thể đòi hỏi xác định phạm vi phủ định và mệnh đề mang ý
chính. Đây là giả thuyết để rà soát thủ công, không phải nguyên nhân đã
được chứng minh bằng can thiệp. Không chỉnh nhãn test chỉ vì mô hình sai.

== Kết luận và hướng phát triển
#tbl([TỔNG HỢP SO SÁNH TEST; THANG 0–1; LỖI: CÂU; TRAIN: GIÂY],
  (1.05fr, 0.82fr, 0.82fr, 0.55fr, 0.65fr, 1.55fr),
  [Mô hình], [Macro-F1], [Δ vs LR], [Lỗi], [Fit], [Ưu / hạn chế chính],
  [LR], [0.7285], [—], [200], [0.61 s], [Nhanh, dễ giải thích; yếu ngữ cảnh],
  [SVM], [0.7099], [-0.0185], [203], [1.74 s], [Biên L2; cần calib., neu. thấp],
  [PhoBERT], [0.8181], [+0.0897], [104], [CUDA], [Tốt nhất; nặng, neu. R=0.4054]) <tab-summary>
Trong phép so sánh đã ghi nhận, PhoBERT weighted CE đạt Macro-F1 test
#f(d.models.last().performance.macro_f1), cao hơn LR và SVM. Hạn chế còn
lại tập trung ở recall trung tính và bằng chứng tổng quát ngoài miền.
Hướng tiếp theo gồm: đo độ ổn định qua nhiều seed (báo cáo mean ± std, không
chọn seed theo điểm cao nhất); kiểm tra độ trung thực (faithfulness) và độ ổn
định của giải thích XAI bằng phép che/nhiễu đầu vào; mở rộng tìm kiếm siêu
tham số cho PhoBERT (learning rate, weight decay, `max_length`); và đánh giá
ngoài miền kèm kiểm định thống kê có provenance đầy đủ.

Mã nguồn báo cáo, manifest bằng chứng và hướng dẫn tái lập được lưu cùng
kho dự án. Việc dựng lại chỉ sử dụng artifact lịch sử, không tạo thêm lượt
suy luận test. Trịnh Tấn Phát phụ trách tiền xử lý, mô hình cổ điển và
chẩn đoán; Lê Minh Đức phụ trách dữ liệu, PhoBERT và đánh giá; Tạ Văn Đức
phụ trách kiến trúc, ngưỡng và API theo phân công của nhóm.

#heading(numbering: none)[Tài liệu tham khảo]
#set par(first-line-indent: 0pt)
#set text(size: 8pt)
#bibliography("references.bib", style: "ieee", title: none)
