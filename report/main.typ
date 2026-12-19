#let d = json("generated/data.json")
#let ink = rgb("17344b")
#let muted = rgb("526575")
#set document(title: "Phân tích cảm xúc phản hồi sinh viên UIT-VSFC", author: ("Trịnh Tấn Phát", "Lê Minh Đức", "Tạ Văn Đức"))
#set text(font: "DejaVu Sans", size: 10.5pt, lang: "vi", fill: ink)
#set page(paper: "a4", margin: (x: 21mm, y: 20mm),
  header: context { if counter(page).get().first() > 1 { text(size: 8pt, fill: muted)[UIT-VSFC · Báo cáo mô hình · Bản thảo phục vụ review] } },
  footer: context align(right, text(size: 8pt, fill: muted)[#counter(page).display("1")]))
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.4em); text(size: 18pt, weight: "bold", it); v(0.5em) }
#show heading.where(level: 2): it => { v(0.3em); text(size: 12pt, weight: "bold", it); v(0.2em) }
#set figure(gap: 7pt)
#show figure.where(kind: table): set figure(supplement: [Bảng])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure(supplement: [Hình])
#show figure.where(kind: image): set figure.caption(position: bottom)
#let pct(x) = str(calc.round(float(x) * 100, digits: 2)) + "%"
#let f(x) = str(calc.round(float(x), digits: 4))
#let name(id) = (logreg: "TF-IDF + LR", linear_svm: "TF-IDF + SVM", phobert_weighted: "PhoBERT weighted").at(id)
#let source(label, path) = { text(size: 8pt, fill: muted)[Nguồn #label: #path]; v(0.4em) }
#let tbl(caption, columns, ..cells) = figure(
  table(columns: columns, stroke: 0.35pt + rgb("cad5dd"), inset: 6pt, fill: (x, y) => if y == 0 { rgb("e8eff4") } else { none }, ..cells.pos()),
  kind: table, caption: caption)

#v(26mm)
#text(size: 11pt, tracking: 1pt)[HỌC MÁY & XỬ LÝ NGÔN NGỮ TỰ NHIÊN]
#v(12mm)
#text(size: 29pt, weight: "bold")[Phân tích cảm xúc\ phản hồi sinh viên]
#v(6mm)
#text(size: 17pt, fill: muted)[UIT-VSFC · Miền giảng viên]
#v(15mm)
#block(fill: rgb("edf3f7"), inset: 14pt, width: 100%)[
  *BẢN THẢO — chờ review khoa học và trình bày*\
  Theo mô tả sáu phần do nhóm cung cấp. Chưa có tài liệu gốc
  #raw("ml-model.pdf"); mức độ tuân thủ đầy đủ tài liệu gốc chưa được xác minh.
]
#v(12mm)
Trịnh Tấn Phát · Lê Minh Đức · Tạ Văn Đức\
Ngày chốt bản dựng: 19/12/2026
#v(9mm)
*Phạm vi.* So sánh hai mô hình tuyến tính với PhoBERT, sử dụng duy nhất
artifact thực nghiệm đã lưu. Báo cáo không huấn luyện lại, không tinh chỉnh
ngưỡng và không thực hiện thêm lượt suy luận trên test.
#v(8mm)
#text(size: 8pt, fill: muted)[Mã đánh giá lịch sử: #d.evaluation_id]
#pagebreak()

= Giới thiệu bài toán
Phản hồi dạng văn bản giúp nhận diện trải nghiệm của sinh viên về hoạt động
giảng dạy. Bài toán trong báo cáo là phân loại cảm xúc của phản hồi tiếng Việt
thuộc chủ đề giảng viên, với đầu vào là một câu và đầu ra thuộc các nhãn
tiêu cực, trung tính, tích cực. UIT-VSFC cung cấp nhãn cảm xúc và chủ đề;
nghiên cứu này chỉ sử dụng phần có #raw("topic == 0") @vsfc.

Mục tiêu là so sánh TF-IDF kết hợp Logistic Regression (LR), TF-IDF kết hợp
Linear SVM và PhoBERT-base-v2. Hai mô hình tuyến tính là đối chứng dựa trên
đặc trưng từ vựng; PhoBERT khai thác biểu diễn ngữ cảnh tiếng Việt @phobert.
Kết quả đo trên một lần chia dữ liệu và một cấu hình seed không chứng minh
khả năng tổng quát sang trường, học phần hoặc thời điểm khác.

Macro-F1 là tiêu chí lựa chọn chính vì mỗi lớp đóng góp ngang nhau vào trung
bình. Accuracy và weighted-F1 được báo cáo bổ sung; accuracy cao có thể che
khuất chất lượng của lớp trung tính ít mẫu. Precision, recall và F1 từng lớp
được dùng để chỉ ra sự đánh đổi giữa bỏ sót và dự đoán nhầm.

= Dữ liệu và tiền xử lý
== Phân phối và căn cứ chia tập
#tbl([Phân phối mẫu sau lọc chủ đề. Đơn vị: câu; tỷ lệ theo tổng tập (%).], (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr),
  [Tập], [Số câu], [Tỷ lệ], [Tiêu cực], [Trung tính], [Tích cực],
  ..d.splits.map(r => (r.split, r.n, r.pct_of_total + "%", r.at("n_tiêu cực"), r.at("n_trung tính"), r.at("n_tích cực"))).flatten()) <tab-data>
#source("data", "docs/tables/data_split_stats.csv")
Giữ nguyên các tập được cung cấp giúp tránh tạo ra tập đánh giá thuận lợi sau
khi xem kết quả. Train dùng để khớp mô hình và từ điển; dev dùng để lựa chọn
cấu hình, checkpoint và ngưỡng; test chỉ dùng cho đánh giá đã khóa.

Tỷ lệ mất cân bằng trên train là
#d.splits.first().imbalance_ratio
(lớp lớn nhất / lớp nhỏ nhất). Trung tính chiếm
#d.splits.first().at("pct_trung tính")% train. Giá trị P95 token đo thực tế
ở phần sau được ưu tiên hơn các con số ước lượng trong kế hoạch ban đầu.
#pagebreak()

== Quy trình văn bản và kiểm soát rò rỉ
Chuẩn hóa Unicode NFC trước khi đối chiếu câu trùng. Mã băm dùng để nhận diện
trùng và theo dõi nguồn dữ liệu; đây không phải bằng chứng loại bỏ mọi dạng
rò rỉ ngữ nghĩa. Nhật ký phân xử nhãn và danh tính snapshot huấn luyện được
gắn vào metadata; snapshot mới hoặc nhãn ứng viên chưa phê duyệt không thay
thế danh tính mô hình đang báo cáo.

Bộ quy tắc xử lý điểm số, giờ, placeholder như “wzjwz”/“fraction” và emoticon
hỗ trợ giữ, bỏ hoặc chuẩn hóa token đặc biệt. Các dấu hiệu phủ định, tương phản
(“nhưng”, “tuy nhiên”) và giảm nhẹ được trích trước bước tách từ. Đây là dấu
hiệu từ vựng để thử nghiệm, không phải phân tích ngữ nghĩa đầy đủ.

Với mô hình tuyến tính, lưới ablation thay đổi chính sách token và có/không
đặc trưng ngữ cảnh. Hai cấu hình thắng đều dùng chính sách
#raw(d.linear.logreg.params.policy) và không ghép đặc trưng ngữ cảnh.
Không suy diễn rằng những đặc trưng này vô ích với mọi bộ dữ liệu.

PhoBERT dùng tách từ PyVi trước BPE; revision tokenizer được khóa trong
metadata huấn luyện. Chuẩn hóa của PhoBERT trong run này dùng chính sách
#raw(d.phobert.config.normalization_policy), khác cấu hình tuyến tính đã chọn.
Hai pipeline cần giữ đúng hợp đồng khi suy luận.

#tbl([Độ dài BPE trên train, gồm BOS/EOS. Đơn vị: token hoặc % mẫu.], (2fr, 1fr),
  [Thống kê], [Giá trị],
  [Số câu train], str(d.profile.sample_count),
  [P50], str(d.profile.percentiles.P50),
  [P95], str(d.profile.percentiles.P95),
  [P99], str(d.profile.percentiles.P99),
  [Độ dài lớn nhất], str(d.profile.maximum),
  [max_length đã chọn], str(d.profile.selected_max_length),
  [Mẫu bị cắt ở độ dài đã chọn], pct(d.profile.candidates.filter(x => x.max_length == d.profile.selected_max_length).first().truncation_rate)) <tab-length>
#source("preprocessing", "artifacts/eda/subword_length_profile.json; configs/features.yaml")
Chọn độ dài dựa trên train tránh sử dụng phân phối test để tối ưu tài nguyên.
P95 trong artifact là #d.profile.percentiles.P95 token, thay cho giá trị dự
kiến của bảng phân công; tỷ lệ cắt phản ánh đúng tokenizer và pipeline đã lưu.
#pagebreak()

= Lựa chọn mô hình và kiến trúc
LR ước lượng xác suất lớp từ đặc trưng TF-IDF với điều chuẩn L2. Linear SVM
tìm siêu phẳng phân lớp với trọng số cân bằng; bước chuyển điểm số sang xác
suất phải giữ đúng pipeline calibration đã lưu, không gọi điểm margin là
xác suất. Cả hai phù hợp làm đối chứng vì tận dụng n-gram và chi phí suy luận
tương đối thấp, nhưng hạn chế với cách diễn đạt phụ thuộc ngữ cảnh dài.

PhoBERT là mô hình tiền huấn luyện tiếng Việt theo kiến trúc Transformer
encoder @phobert. Báo cáo dùng checkpoint base-v2 @phobertv2 và đầu phân loại
trên vector token đầu chuỗi. Attention dùng Softmax để chuẩn hóa trọng số;
FFN dùng GELU. Đầu phân loại có dense và Tanh, sau đó chiếu ra logits; Softmax
chuyển logits thành phân phối ba lớp. GELU và Tanh không bị đánh đồng.

#figure(image("../docs/figures/phobert_architecture.png", width: 100%),
  caption: [Kiến trúc PhoBERT và đầu phân loại. Sơ đồ dự án T1.3; đối chiếu bảng tham số.]) <fig-architecture>
#tbl([Tổng hợp tham số kiến trúc. Đơn vị: tham số; tất cả được fine-tune.], (2fr, 1fr),
  [Khối], [Số tham số],
  ..d.architecture.filter(r => r.component == "Tổng khối" or r.block == "Toàn mô hình").map(r => (r.block, r.params_total)).flatten()) <tab-architecture>
#source("architecture", "docs/tables/model_architecture_specs.csv")
#pagebreak()

= Cấu hình huấn luyện
== Hai mô hình tuyến tính
TF-IDF sử dụng n-gram từ một đến ba, #raw("min_df = 2") và sublinear TF.
Từ điển và IDF chỉ được khớp trên train; cùng phép biến đổi được áp dụng cho
dev. Grid Search trên dev khảo sát C thuộc {0.1, 1, 10}; lựa chọn theo Macro-F1.
Không dùng test để xếp hạng cấu hình.
#tbl([Cấu hình tuyến tính thắng trên dev. C không có đơn vị.], (1.6fr, 0.7fr, 1.1fr, 1.3fr, 0.8fr),
  [Mô hình], [C], [Trọng số], [Token], [Ngữ cảnh],
  ..("logreg", "linear_svm").map(id => {
    let p = d.linear.at(id).params
    (name(id), str(p.C), p.class_weight, p.policy, if p.discourse { "Có" } else { "Không" })
  }).flatten()) <tab-linear-config>
LR dùng solver lbfgs và điều chuẩn L2; SVM dùng bộ phân loại tuyến tính với
trọng số cân bằng. Đường cong học tuyến tính thay đổi kích thước mẫu, không
phải lịch sử loss theo epoch. Kích thước thực tế sau phân tầng trong CSV là
căn cứ đọc trục mẫu.
#source("training", "artifacts/experiments/linear_dev_metrics.json; configs/linear.yaml")

== PhoBERT và so sánh hàm mất mát
#let c = d.phobert.config
#tbl([Thiết lập run PhoBERT. Đơn vị thể hiện ở cột trái.], (2fr, 1.5fr),
  [Thiết lập], [Giá trị],
  [Learning rate ban đầu], str(c.learning_rate),
  [Weight decay], str(c.weight_decay),
  [Batch train / eval (câu)], str(c.batch_size) + " / " + str(c.eval_batch_size),
  [Số epoch tối đa / patience (epoch)], str(c.epochs) + " / " + str(c.patience),
  [Warmup (% bước)], pct(c.warmup_ratio),
  [Dropout], str(c.dropout),
  [Seed], str(c.seed)) <tab-phobert-config>
Dùng AdamW và lịch learning rate tuyến tính có warmup. Checkpoint được chọn
theo dev Macro-F1, không theo epoch cuối. Cross-entropy thường, weighted CE và
Focal Loss được so sánh. Focal Loss giảm trọng số của mẫu dễ qua hệ số
phụ thuộc xác suất lớp đúng @focal; áp dụng vào bài toán này là một phép thử,
không mặc nhiên bảo đảm cải thiện lớp hiếm.
#source("training", "artifacts/experiments/phobert_dev_summary.json")
#pagebreak()

= Kết quả thực nghiệm
== Lựa chọn trên dev và quy tắc quyết định
#tbl([Checkpoint PhoBERT tốt nhất từng loss trên dev, argmax. Điểm theo thang 0–1.], (1.5fr, 0.65fr, 1fr, 1fr, 1fr),
  [Loss], [Epoch], [Train F1], [Dev F1], [Dev accuracy],
  ..d.phobert.results.map(r => (r.variant_id, str(r.best_epoch), f(r.train_macro_f1), f(r.dev_macro_f1), f(r.dev_accuracy))).flatten()) <tab-loss>
Weighted CE đạt dev Macro-F1 cao nhất trong các run đã lưu. Đây là kết quả
lựa chọn trên dev, không phải chứng cứ mọi chênh lệch đều có ý nghĩa thống kê.
Loss giữa các mục tiêu có trọng số khác nhau không nên so sánh trực tiếp.

#tbl([Train/dev của cấu hình tuyến tính thắng, argmax. Điểm theo thang 0–1.], (1.5fr, 1fr, 1fr, 1fr, 1fr),
  [Mô hình], [Train acc.], [Dev acc.], [Train F1], [Dev F1],
  ..("logreg", "linear_svm").map(id => {
    let r = d.linear.at(id)
    (name(id), f(r.train.accuracy), f(r.dev.accuracy), f(r.train.macro_f1), f(r.dev.macro_f1))
  }).flatten()) <tab-dev>
#source("training", "linear_dev_metrics.json; phobert_dev_summary.json (artifacts/experiments/)")

Ngưỡng trung tính được lựa chọn trước trên dev và đóng băng cho test.
Nếu xác suất trung tính đạt ngưỡng, dự đoán trung tính; nếu không, chọn lớp
có xác suất cao hơn trong hai lớp còn lại. Các bảng test sau dùng quy tắc
này; không so sánh trực tiếp chênh lệch dev argmax và test có ngưỡng như một
ước lượng thuần túy về dịch chuyển phân phối.
#tbl([Ngưỡng trung tính đã khóa. Xác suất theo thang 0–1.], (2fr, 1fr),
  [Mô hình], [Ngưỡng],
  ..d.models.map(m => (name(m.id), str(m.decision_rule.tau))).flatten()) <tab-thresholds>
#source("test", "configs/inference.json; artifacts/predictions/locked_test_preds.meta.json")
#pagebreak()

== Đánh giá test đã khóa
#tbl([So sánh ba mô hình trên test. Điểm theo thang 0–1; cùng tập test và ngưỡng đã khóa.], (1.65fr, 1fr, 1fr, 1fr),
  [Mô hình], [Accuracy], [Macro-F1], [Weighted-F1],
  ..d.models.map(m => (name(m.id), f(m.performance.accuracy), f(m.performance.macro_f1), f(m.performance.weighted_f1))).flatten()) <tab-test>
#tbl([Precision / Recall / F1 từng lớp trên test. Điểm theo thang 0–1; support: câu.], (1.5fr, 1.1fr, 0.8fr, 0.8fr, 0.8fr, 0.8fr),
  [Mô hình], [Lớp], [P], [R], [F1], [Support],
  ..d.models.map(m => ("negative", "neutral", "positive").map(k => {
    let r = m.performance.per_class.at(k)
    (name(m.id), (negative: "Tiêu cực", neutral: "Trung tính", positive: "Tích cực").at(k), f(r.precision), f(r.recall), f(r.f1), str(r.support))
  }).flatten()).flatten()) <tab-class>
#source("test", "artifacts/eval/test_locked_metrics.json (đã kiểm tra seal và danh tính)")
PhoBERT weighted có Macro-F1 test cao nhất trong ba mô hình ghi nhận. Tuy vậy,
recall trung tính còn thấp hơn các lớp phổ biến; độ chính xác tổng thể không
đủ để kết luận mô hình đã giải quyết tốt lớp hiếm. Tập test cung cấp bằng
chứng trong miền dữ liệu này, không đại diện mọi phản hồi ngoài miền.

Các khoảng tin cậy bootstrap, calibration/OOF, XAI và sensitivity bổ sung
chưa đủ bằng chứng về quy trình sinh hoặc provenance tương thích nên không
được đưa vào kết luận định lượng chính. Báo cáo không tạo mới khoảng tin cậy
hoặc tuyên bố p-value có ý nghĩa thống kê. Các giá trị làm tròn thành không
trong artifact bổ sung không được diễn giải thành xác suất bằng không.
#pagebreak()

== Đường cong học và ma trận nhầm lẫn
#figure(image("../docs/figures/learning_curves_with_phobert.png", height: 181mm),
  caption: [Đường cong train/dev: tuyến tính theo số mẫu và PhoBERT theo epoch. Nguồn CSV lịch sử T2.1/T2.2; không phải thí nghiệm chạy lại.]) <fig-curves>
#source("training", "linear_learning_curves.csv; phobert_epoch_logs.csv (artifacts/experiments/)")
Với LR, khoảng cách train/dev còn đáng kể khi tăng dữ liệu; dev không tăng
đều ở mọi cỡ mẫu. Với PhoBERT weighted, dev Macro-F1 đạt cực đại trước epoch
cuối trong khi train tiếp tục cao. Đây là dấu hiệu phù hợp với overfitting
ở giai đoạn muộn; chưa đủ để quy toàn bộ chênh lệch cho một nguyên nhân.
Không có bằng chứng đối chứng để lượng hóa riêng tác động Dropout, L2 hay
Early Stopping. Train loss và batch loss là hai cột khác nhau trong log;
đồ thị phải được đọc theo nhãn nguồn, không tự ghép thành cùng đại lượng.
#pagebreak()

#figure(image("../docs/figures/confusion_matrix_test.png", width: 100%),
  caption: [Ma trận nhầm lẫn test của ba mô hình. Hàng: nhãn thật; cột: dự đoán; đơn vị: câu. Nguồn quyết định test đã khóa.]) <fig-confusion>
#source("test", "artifacts/eval/test_locked_metrics.json; docs/figures/confusion_matrix_test.png")
#let cm = d.models.last().confusion_matrix
Với PhoBERT, trong nhóm trung tính có #cm.at(1).at(1) câu đúng,
#cm.at(1).at(0) câu nhầm sang tiêu cực và #cm.at(1).at(2) câu nhầm sang tích cực.
Sự nhầm sang tích cực gợi ý cần kiểm tra kỹ cách diễn đạt mô tả hoặc đánh giá
pha trộn. Đây là nhận xét từ số đếm trong ma trận, không phải kết luận rằng
mọi câu trong ô đó đều có cùng kiểu lỗi.

= Thảo luận và phân tích lỗi
== Mức độ khớp và giới hạn so sánh
Khoảng cách train/dev ở @tab-dev và đường cong @fig-curves gợi ý mô hình
có thể học mạnh các mẫu từ vựng trên train. Tuy nhiên, thiếu dữ liệu theo
nhiều seed và tập ngoài miền nên chưa thể tách biệt phương sai do chia tập,
thiếu ví dụ lớp hiếm và sai nhãn. Không gọi kết quả dev thấp là underfitting
khi train đã rất cao. PhoBERT có biểu diễn ngữ cảnh mạnh hơn trong phép so
sánh đã lưu, nhưng chi phí vận hành cần đo bằng benchmark có provenance
tương thích trước khi kết luận về tốc độ triển khai.
#pagebreak()

== Ví dụ lỗi và giả thuyết
Ví dụ dưới đây được trích từ artifact chẩn đoán đã lưu. Nhãn và dự đoán được
đối chiếu với bundle dự đoán test đã khóa; văn bản không được mở lại từ tập
test hay snapshot đầy đủ. Metadata lịch sử dùng CRLF trong khi bản hiện tại
dùng LF; checksum snapshot văn bản còn không khớp và chưa được xác minh lại.
Do đó, các trích dẫn văn bản này là minh họa có giới hạn nguồn, không phải
bằng chứng đã kiểm chứng toàn bộ provenance.

#for e in d.examples {
  block(breakable: false, fill: rgb("f0f4f7"), inset: 10pt, width: 100%)[
    *#e.model · idx #e.idx · nhãn #e.y_true → dự đoán #e.y_pred*\
    #e.text
  ]
  v(4pt)
}
#source("error_examples", "artifacts/error_analysis/test_error_cases.json; locked_test_preds.npz")
Câu mô tả ngắn có thể thiếu dấu hiệu đánh giá rõ ràng; câu có phủ định hoặc
tương phản có thể đòi hỏi xác định phạm vi và ý chính. Những giải thích này
là giả thuyết để người gán nhãn rà soát, chưa được chứng minh bằng thí nghiệm
can thiệp hay phân tích nhân quả. Không chỉnh sửa nhãn test dựa trên việc mô
hình dự đoán sai.

== Đóng góp và công việc còn chờ
Trịnh Tấn Phát phụ trách tiền xử lý và đặc trưng, mô hình cổ điển, đường cong
và phân tích lỗi. Lê Minh Đức phụ trách pipeline dữ liệu, huấn luyện PhoBERT,
đánh giá test và tổng hợp báo cáo. Tạ Văn Đức phụ trách cơ sở kiến trúc,
ngưỡng/kiểm định và dịch vụ API, giao diện demo. Đây là phân công của nhóm;
không thay cho việc xác nhận từng đóng góp bằng review mã nguồn.

Bản dựng này chờ đồng đội kiểm tra nội dung khoa học và bố cục. Chưa có
#raw("ml-model.pdf"), nên chỉ xác nhận cấu trúc theo sáu phần đã cung cấp;
không tuyên bố tuân thủ hoàn toàn quy chuẩn gốc hoặc đủ điều kiện phát hành.
#pagebreak()

#heading(numbering: none)[Tài liệu tham khảo]
#bibliography("references.bib", style: "ieee", title: none)
#v(8mm)
#heading(numbering: none)[Dấu vết bằng chứng và tái lập]
Mỗi bảng có nhóm nguồn tương ứng trong
#raw("report/build_manifest.json: claim_sources"). Manifest lưu SHA-256 đầy
đủ của nguồn, font, mã build, danh tính mô hình, snapshot huấn luyện và ngưỡng.
Số trong bảng được đọc từ JSON/CSV đã pin, không chép lại bằng tay vào mẫu.
Tính toàn vẹn checksum không tự xác nhận đúng đắn khoa học của dữ liệu gốc.

#text(size: 8pt)[
  *Evaluation ID*\ #d.evaluation_id\
  *Training identity*\ #raw(d.models.first().training_snapshot_id)\
  *Model versions*\
  #for m in d.models { [#m.model_version #linebreak()] }
]
#v(5mm)
Môi trường build khóa Typst và font DejaVu Sans, tắt font hệ thống, cố định
timestamp. Cài dependency theo README và chạy #raw("python -m report.build_report").
Lệnh này chỉ đọc artifact hiện có; không cần checkpoint, GPU hay kết nối mạng.
Không chạy lại chương trình đánh giá test để tái tạo báo cáo.

Kiểm tra tự động phát hiện nguồn thiếu/sai hash, danh tính không khớp, ví dụ
lỗi lệch nhãn, thiếu phần chính và tham chiếu không giải quyết. Kiểm tra này
không thay thế review khoa học hoặc quan sát trực tiếp mọi trang PDF.
