/* Role-based social feed, #lecturer tagging, 3-state XAI word clouds, and diverging 7-aspect chart (XSS-safe). */
(function () {
  "use strict";

  const state = {
    user: null,
    models: [],
    allLecturers: [],
    filters: { faculties: [], departments: [], departments_by_faculty: {} },
    feedPage: 1,
    lecPage: 1,
    selectedLecturerId: null,
    detailReviewPage: 1,
    authTab: "student",
    studentRegisterMode: false,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  async function api(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = data?.detail;
      const msg = typeof detail === "string"
        ? detail
        : (detail?.reason || detail?.code || "Yêu cầu thất bại.");
      throw new Error(msg);
    }
    return data;
  }

  function selectedModelId() {
    return document.getElementById("modelSelect").value || undefined;
  }

  function formatTime(iso) {
    try {
      return new Date(iso).toLocaleString("vi-VN");
    } catch (_) {
      return iso || "";
    }
  }

  function fmtWeight(v) {
    const n = Number(v || 0);
    return Number.isInteger(n) ? String(n) : String(Number(n.toFixed(2)));
  }

  // ---- Phrase deduplication for 3-state Word Clouds ----
  const EDGE_STOPWORDS = new Set([
    "và", "mà", "thì", "là", "của", "cho", "với", "như", "ở", "tại", "từ", "đến",
    "nhưng", "tuy", "nên", "rất", "hơi", "khá", "quá", "lắm", "gì", "nào", "mỗi",
    "thầy", "cô", "á", "ạ", "nhé", "nha", "vậy", "thôi", "này", "đó", "kia", "k"
  ]);

  function coreTokens(phrase) {
    return phrase.split(/\s+/).filter(t => t && !EDGE_STOPWORDS.has(t));
  }

  function overlapRatio(a, b) {
    if (!a.length || !b.length) return 0;
    const setB = new Set(b);
    const inter = a.filter(t => setB.has(t)).length;
    return inter / Math.min(a.length, b.length);
  }

  function deduplicateWords(words, maxTags = 20) {
    const kept = [];
    for (const w of words) {
      if (kept.length >= maxTags) break;
      const wCore = coreTokens(w.token);
      if (!wCore.length) continue;
      let duplicate = false;
      for (const k of kept) {
        if (k.token.includes(w.token) || w.token.includes(k.token) || overlapRatio(wCore, k._core) >= 0.65) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) kept.push({ ...w, _core: wCore });
    }
    return kept;
  }

  // ---- #Tag Autocomplete for any textarea/input ----
  function attachTagAutocomplete(inputEl, dropdownEl) {
    let activeHashIdx = -1;

    function hide() {
      dropdownEl.hidden = true;
      dropdownEl.replaceChildren();
      activeHashIdx = -1;
    }

    function update() {
      const pos = inputEl.selectionStart ?? inputEl.value.length;
      const before = inputEl.value.slice(0, pos);
      const hashIdx = before.lastIndexOf("#");
      if (hashIdx === -1 || (hashIdx > 0 && !/\s/.test(before[hashIdx - 1]))) {
        hide();
        return;
      }
      const query = before.slice(hashIdx + 1);
      if (query.includes("\n")) {
        hide();
        return;
      }
      const needle = query.trim().toLowerCase();
      const matches = state.allLecturers
        .filter(l => !needle || l.name.toLowerCase().includes(needle) || l.full_name.toLowerCase().includes(needle))
        .slice(0, 8);
      if (!matches.length) {
        hide();
        return;
      }
      activeHashIdx = hashIdx;
      dropdownEl.replaceChildren();
      for (const lec of matches) {
        const item = el("div", "tag-suggest-item");
        item.append(
          el("strong", "", "#" + lec.name),
          el("span", "meta", `${lec.title ? lec.title + " · " : ""}${lec.department}`)
        );
        item.addEventListener("mousedown", e => {
          e.preventDefault();
          const curPos = inputEl.selectionStart ?? inputEl.value.length;
          const prefix = inputEl.value.slice(0, activeHashIdx);
          const suffix = inputEl.value.slice(curPos);
          const inserted = `#${lec.name} `;
          inputEl.value = prefix + inserted + suffix;
          const nextCursor = prefix.length + inserted.length;
          inputEl.setSelectionRange(nextCursor, nextCursor);
          inputEl.focus();
          hide();
        });
        dropdownEl.append(item);
      }
      dropdownEl.hidden = false;
    }

    inputEl.addEventListener("input", update);
    inputEl.addEventListener("click", update);
    inputEl.addEventListener("blur", () => setTimeout(hide, 120));
  }

  // ---- Navigation & Auth State ----
  function switchAuthTab(tab) {
    state.authTab = tab;
    document.getElementById("authTabStudent").classList.toggle("active", tab === "student");
    document.getElementById("authTabAdmin").classList.toggle("active", tab === "admin");
    document.getElementById("studentAuthBox").hidden = tab !== "student";
    document.getElementById("adminAuthBox").hidden = tab !== "admin";
    document.getElementById("authError").textContent = "";
  }

  function switchMainTab(tab) {
    document.getElementById("viewFeed").hidden = tab !== "feed";
    document.getElementById("viewLecturers").hidden = tab !== "lecturers";
    document.getElementById("viewAccount").hidden = tab !== "account";
    document.getElementById("navFeed").classList.toggle("active", tab === "feed");
    document.getElementById("navLecturers").classList.toggle("active", tab === "lecturers");
    document.getElementById("navAccount").classList.toggle("active", tab === "account");
    if (tab === "feed") loadFeed().catch(console.error);
    if (tab === "lecturers") {
      if (state.selectedLecturerId) {
        loadLecturerDetail(state.selectedLecturerId).catch(console.error);
      } else {
        loadLecturers().catch(console.error);
      }
    }
  }

  function renderSessionShell() {
    const loggedIn = Boolean(state.user);
    document.getElementById("authView").hidden = loggedIn;
    document.getElementById("appShell").hidden = !loggedIn;
    if (!loggedIn) return;

    const isAdmin = state.user.role === "admin";
    document.getElementById("topUserBadge").textContent =
      `${state.user.display_name} (${isAdmin ? "Admin" : "Sinh viên"})`;
    document.getElementById("accDisplayName").textContent = state.user.display_name;
    document.getElementById("accUsername").textContent = state.user.username;
    document.getElementById("accRole").textContent = isAdmin ? "Admin (Quản trị viên)" : "Sinh viên";
    document.getElementById("adminRenameCard").hidden = !isAdmin;
  }

  async function bootstrapAuthedApp() {
    renderSessionShell();
    await Promise.all([loadModels(), loadLecturerMetadata()]);
    switchMainTab("feed");
  }

  async function loadModels() {
    const data = await api("/api/models");
    // Only display verified, available models in the live demo dropdown
    state.models = (data.models || []).filter(m => m.available);
    const sel = document.getElementById("modelSelect");
    sel.replaceChildren();
    for (const m of state.models) {
      const opt = el("option", "", m.display_name);
      opt.value = m.model_id;
      if (m.model_id === data.default_model) opt.selected = true;
      sel.append(opt);
    }
  }

  async function loadLecturerMetadata() {
    const [suggestRes, filterRes] = await Promise.all([
      api("/api/lecturers/suggest"),
      api("/api/lecturers/filters"),
    ]);
    const allRes = await api("/api/lecturers?page=1&page_size=50");
    state.allLecturers = allRes.items || suggestRes.items || [];
    state.filters = filterRes;

    const facSel = document.getElementById("lecFacultyFilter");
    const prevFac = facSel.value;
    facSel.replaceChildren(el("option", "", "Tất cả khoa"));
    facSel.firstChild.value = "";
    for (const fac of filterRes.faculties || []) {
      const opt = el("option", "", fac);
      opt.value = fac;
      facSel.append(opt);
    }
    facSel.value = prevFac;
    refreshDepartmentFilter();

    const renSel = document.getElementById("renameLecturerSelect");
    const prevRen = renSel.value;
    renSel.replaceChildren();
    for (const lec of state.allLecturers) {
      const opt = el("option", "", `${lec.full_name} — ${lec.department}`);
      opt.value = String(lec.id);
      renSel.append(opt);
    }
    if (prevRen) renSel.value = prevRen;
  }

  function refreshDepartmentFilter() {
    const fac = document.getElementById("lecFacultyFilter").value;
    const deptSel = document.getElementById("lecDeptFilter");
    const prev = deptSel.value;
    const list = fac
      ? (state.filters.departments_by_faculty[fac] || [])
      : (state.filters.departments || []);
    deptSel.replaceChildren(el("option", "", "Tất cả bộ môn"));
    deptSel.firstChild.value = "";
    for (const d of list) {
      const opt = el("option", "", d);
      opt.value = d;
      deptSel.append(opt);
    }
    if (list.includes(prev)) deptSel.value = prev;
  }

  // ---- Render Reference Cards ----
  function renderRefCards(lecturers) {
    if (!lecturers || !lecturers.length) return null;
    const wrap = el("div", "ref-list");
    for (const lec of lecturers) {
      const btn = el("button", "ref-card");
      btn.type = "button";
      btn.append(
        el("strong", "", lec.full_name),
        el("span", "meta", `${lec.faculty} · ${lec.department} →`)
      );
      btn.addEventListener("click", () => openLecturerDetail(lec.id));
      wrap.append(btn);
    }
    return wrap;
  }

  function renderPager(container, page, totalPages, onChange) {
    container.replaceChildren();
    if (totalPages <= 1) return;
    const prev = el("button", "btn-secondary", "← Trước");
    prev.disabled = page <= 1;
    prev.addEventListener("click", () => onChange(page - 1));
    const next = el("button", "btn-secondary", "Sau →");
    next.disabled = page >= totalPages;
    next.addEventListener("click", () => onChange(page + 1));
    container.append(prev, el("span", "meta", `Trang ${page} / ${totalPages}`), next);
  }

  // ---- Feed Rendering ----
  async function loadFeed() {
    const data = await api(`/api/posts?page=${state.feedPage}&page_size=10`);
    const list = document.getElementById("feedList");
    list.replaceChildren();
    if (!data.items.length) {
      list.append(el("div", "card meta", "Chưa có bài đăng nào. Hãy là người đầu tiên chia sẻ và tag #Tên Giảng Viên!"));
    }
    for (const post of data.items) {
      list.append(buildPostCard(post));
    }
    renderPager(document.getElementById("feedPager"), data.page, data.total_pages, p => {
      state.feedPage = p;
      loadFeed().catch(console.error);
    });
  }

  function buildPostCard(post) {
    const isAdmin = state.user?.role === "admin";
    const card = el("article", "card");

    const head = el("div", "row between");
    const authorWrap = el("div");
    authorWrap.append(el("span", "post-author", post.author.display_name));
    const pill = el("span", "role-pill" + (post.author.role === "admin" ? " admin" : ""),
      post.author.role === "admin" ? "Admin" : "Sinh viên");
    authorWrap.append(pill, el("span", "meta", " · " + formatTime(post.created_at)));
    head.append(authorWrap);

    if (isAdmin) {
      const delBtn = el("button", "btn-danger", "Xóa bài");
      delBtn.type = "button";
      delBtn.addEventListener("click", async () => {
        if (!confirm("Xóa bài viết này và toàn bộ phản hồi thống kê liên quan?")) return;
        await api(`/api/posts/${post.id}`, { method: "DELETE" });
        await loadFeed();
      });
      head.append(delBtn);
    }
    card.append(head);

    card.append(el("div", "post-body", post.content));
    const postRefs = renderRefCards(post.tagged_lecturers);
    if (postRefs) card.append(postRefs);

    const actions = el("div", "post-actions");
    const reactBtn = el("button", "react-btn" + (post.user_reacted ? " active" : ""),
      `${post.user_reacted ? "♥ Đã thích" : "♡ Thích"} (${post.reaction_count})`);
    reactBtn.type = "button";
    reactBtn.addEventListener("click", async () => {
      const res = await api(`/api/posts/${post.id}/react`, { method: "POST" });
      reactBtn.classList.toggle("active", res.reacted);
      reactBtn.textContent = `${res.reacted ? "♥ Đã thích" : "♡ Thích"} (${res.reaction_count})`;
    });
    actions.append(reactBtn, el("span", "meta", `${post.comments.length} bình luận`));
    card.append(actions);

    const cBox = el("div", "comments-box");
    for (const c of post.comments) {
      const cRow = el("div", "comment-row");
      const cHead = el("div", "row between");
      const cAuth = el("div");
      cAuth.append(
        el("strong", "", c.author.display_name),
        el("span", "meta", " · " + formatTime(c.created_at))
      );
      cHead.append(cAuth);
      if (isAdmin) {
        const cDel = el("button", "btn-danger", "Xóa");
        cDel.type = "button";
        cDel.addEventListener("click", async () => {
          await api(`/api/comments/${c.id}`, { method: "DELETE" });
          await loadFeed();
        });
        cHead.append(cDel);
      }
      cRow.append(cHead, el("div", "post-body", c.content));
      const cRefs = renderRefCards(c.tagged_lecturers);
      if (cRefs) cRow.append(cRefs);
      cBox.append(cRow);
    }

    const cForm = el("form", "comment-form");
    const cWrap = el("div", "composer-wrap");
    const cInput = el("input");
    cInput.type = "text";
    cInput.placeholder = "Viết bình luận... (gõ # để tag giảng viên)";
    cInput.required = true;
    const cSuggest = el("div", "tag-suggest");
    cSuggest.hidden = true;
    attachTagAutocomplete(cInput, cSuggest);
    cWrap.append(cInput, cSuggest);
    const cSubmit = el("button", "btn-secondary", "Gửi");
    cSubmit.type = "submit";
    cForm.append(cWrap, cSubmit);
    cForm.addEventListener("submit", async e => {
      e.preventDefault();
      const content = cInput.value.trim();
      if (!content) return;
      cSubmit.disabled = true;
      try {
        await api(`/api/posts/${post.id}/comments`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content, model_id: selectedModelId(), top_k: 12 }),
        });
        await loadFeed();
      } catch (err) {
        alert(err.message);
      } finally {
        cSubmit.disabled = false;
      }
    });

    cBox.append(cForm);
    card.append(cBox);
    return card;
  }

  // ---- Lecturer Directory & Detail ----
  async function loadLecturers() {
    document.getElementById("lecturerDirectory").hidden = false;
    document.getElementById("lecturerDetail").hidden = true;
    const q = document.getElementById("lecSearchInput").value.trim();
    const faculty = document.getElementById("lecFacultyFilter").value;
    const department = document.getElementById("lecDeptFilter").value;
    const params = new URLSearchParams({
      q, faculty, department, page: String(state.lecPage), page_size: "6",
    });
    const mid = selectedModelId();
    if (mid) params.set("model_id", mid);
    const data = await api(`/api/lecturers?${params.toString()}`);
    const grid = document.getElementById("lecturerGrid");
    grid.replaceChildren();
    if (!data.items.length) {
      grid.append(el("div", "card meta", "Không tìm thấy giảng viên phù hợp."));
    }
    for (const lec of data.items) {
      const card = el("div", "lecturer-card");
      card.append(
        el("div", "post-author", lec.full_name),
        el("div", "meta", `${lec.faculty} · ${lec.department}`),
        el("div", "meta", `${lec.reviewer_count || 0} SV (${lec.review_count} lượt) · Tích cực ${lec.sentiment_pct.positive}% · Trung tính ${lec.sentiment_pct.neutral}% · Tiêu cực ${lec.sentiment_pct.negative}%`)
      );
      const strip = el("div", "sent-strip");
      const pPos = el("div", "seg-pos"); pPos.style.width = `${lec.sentiment_pct.positive}%`;
      const pNeu = el("div", "seg-neu"); pNeu.style.width = `${lec.sentiment_pct.neutral}%`;
      const pNeg = el("div", "seg-neg"); pNeg.style.width = `${lec.sentiment_pct.negative}%`;
      strip.append(pPos, pNeu, pNeg);
      card.append(strip);
      card.addEventListener("click", () => openLecturerDetail(lec.id));
      grid.append(card);
    }
    renderPager(document.getElementById("lecturerPager"), data.page, data.total_pages, p => {
      state.lecPage = p;
      loadLecturers().catch(console.error);
    });
  }

  function openLecturerDetail(lecturerId) {
    state.selectedLecturerId = lecturerId;
    state.detailReviewPage = 1;
    switchMainTab("lecturers");
  }

  function renderCloud(containerId, words, cssClass, emptyNote = "Chưa có dữ liệu.") {
    const box = document.getElementById(containerId);
    box.replaceChildren();
    const dedup = deduplicateWords(words || [], 18);
    if (!dedup.length) {
      box.append(el("span", "meta", emptyNote));
      return;
    }
    const maxScore = Math.max(...dedup.map(w => w.sum_score), 1e-6);
    for (const w of dedup) {
      const ratio = w.sum_score / maxScore;
      const chip = el("span", `cloud-word ${cssClass}`, w.token);
      chip.style.fontSize = `${(0.84 + ratio * 0.95).toFixed(2)}rem`;
      chip.title = `Tổng XAI (đã chuẩn hóa 1/N): +${w.sum_score.toFixed(4)} | TB: +${w.mean_score.toFixed(4)} | Xuất hiện: ${w.mentions} lần`;
      box.append(chip);
    }
  }

  function renderDivergingChart(rows) {
    const container = document.getElementById("aspectChart");
    container.replaceChildren();
    const maxVal = Math.max(1, ...rows.flatMap(r => [r.positive, r.negative]));
    for (const r of rows) {
      const row = el("div", "div-row");

      const left = el("div", "div-side div-left");
      const negNum = el("span", "div-num", r.negative ? `-${fmtWeight(r.negative)}` : "0");
      const leftTrack = el("div", "div-track");
      const negBar = el("div", "div-bar-neg");
      negBar.style.width = `${((r.negative / maxVal) * 100).toFixed(1)}%`;
      leftTrack.append(negBar);
      left.append(negNum, leftTrack);

      const center = el("div", "div-label", r.label_vi);

      const right = el("div", "div-side div-right");
      const rightTrack = el("div", "div-track");
      const posBar = el("div", "div-bar-pos");
      posBar.style.width = `${((r.positive / maxVal) * 100).toFixed(1)}%`;
      rightTrack.append(posBar);
      const posNum = el("span", "div-num", r.positive ? `+${fmtWeight(r.positive)}` : "0");
      right.append(rightTrack, posNum);

      row.append(left, center, right);
      container.append(row);
    }
  }

  async function loadLecturerDetail(lecturerId) {
    document.getElementById("lecturerDirectory").hidden = true;
    document.getElementById("lecturerDetail").hidden = false;
    const mid = selectedModelId();
    const qs = new URLSearchParams({ page: String(state.detailReviewPage), page_size: "5" });
    if (mid) qs.set("model_id", mid);
    const data = await api(`/api/lecturers/${lecturerId}?${qs.toString()}`);
    const lec = data.lecturer;
    const uniqueN = data.summary.unique_reviewers || 0;
    const shownModel = data.model_id || mid || "";
    document.getElementById("detailName").textContent = lec.full_name;
    document.getElementById("detailAffiliation").textContent =
      `${lec.faculty} · ${lec.department} · ${uniqueN} sinh viên (${data.summary.total_reviews} lượt phản hồi)` +
      (shownModel ? ` · Đang hiển thị kết quả của mô hình: ${shownModel}` : "");

    const pct = data.summary.percentages;
    const cnt = data.summary.counts;
    const wCnt = data.summary.weighted_counts || cnt;
    const fmtKpiSub = (wVal, rawVal) =>
      uniqueN > 0
        ? `${fmtWeight(wVal)} / ${uniqueN} điểm SV (${rawVal} lượt)`
        : "Chưa có phản hồi";

    document.getElementById("detailPctPos").textContent = `${pct.positive}%`;
    document.getElementById("detailCntPos").textContent = fmtKpiSub(wCnt.positive, cnt.positive);
    document.getElementById("detailPctNeu").textContent = `${pct.neutral}%`;
    document.getElementById("detailCntNeu").textContent = fmtKpiSub(wCnt.neutral, cnt.neutral);
    document.getElementById("detailPctNeg").textContent = `${pct.negative}%`;
    document.getElementById("detailCntNeg").textContent = fmtKpiSub(wCnt.negative, cnt.negative);

    document.getElementById("cloudTitlePos").textContent = `Tích cực (${cnt.positive} lượt)`;
    document.getElementById("cloudTitleNeu").textContent = `Trung tính (${cnt.neutral} lượt)`;
    document.getElementById("cloudTitleNeg").textContent = `Tiêu cực (${cnt.negative} lượt)`;
    renderCloud("cloudPos", data.word_clouds.positive, "cw-pos");
    renderCloud(
      "cloudNeu",
      data.word_clouds.neutral,
      "cw-neu",
      "Chưa có mẫu Trung tính cho giảng viên này (lớp Trung tính chỉ chiếm 2,28% tập huấn luyện UIT-VSFC)."
    );
    renderCloud("cloudNeg", data.word_clouds.negative, "cw-neg");
    renderDivergingChart(data.aspect_chart);

    const list = document.getElementById("detailReviewsList");
    list.replaceChildren();
    if (!data.reviews.items.length) {
      list.append(el("div", "meta", "Chưa có bài đăng hoặc bình luận nào tag giảng viên này."));
    }
    for (const r of data.reviews.items) {
      const box = el("div", "comment-row");
      const head = el("div", "row between");
      head.append(
        el("span", `badge badge-${r.label_id}`, `${r.label_vi} (${(r.confidence * 100).toFixed(1)}%)`),
        el("span", "meta", `${r.author} · ${r.source_type === "post" ? "Bài viết" : "Bình luận"} · trọng số ${r.weight_fraction || "1/1"} · ${r.model_id} · ${formatTime(r.created_at)}`)
      );
      box.append(head, el("div", "post-body", r.text));

      if (r.aspects && r.aspects.length) {
        const aspWrap = el("div", "chip-group");
        aspWrap.append(el("span", "chip-label", "Khía cạnh:"));
        for (const a of r.aspects) {
          const cls = a.label_id === 2 ? "pos" : (a.label_id === 0 ? "neg" : "neu");
          const sign = a.label_id === 2 ? "+" : (a.label_id === 0 ? "-" : "~");
          const chip = el("span", `aspect-chip ${cls}`, `[${sign}] ${a.label_vi}`);
          chip.title = `Mệnh đề khớp: "${a.clause}"`;
          aspWrap.append(chip);
        }
        box.append(aspWrap);
      }

      if (r.tokens && r.tokens.length) {
        const isPhobert = String(r.model_id || "").startsWith("phobert");
        const tokWrap = el("div", "chip-group");
        tokWrap.append(el("span", "chip-label", "Từ khóa ảnh hưởng (XAI):"));
        for (const t of r.tokens.slice(0, 6)) {
          const sign = t.contribution >= 0 ? "+" : "";
          const chip = el("span", "mini-chip", `${t.token} (${sign}${t.contribution.toFixed(3)})`);
          chip.title = isPhobert
            ? `Đóng góp occlusion (ΔP = ${sign}${t.contribution.toFixed(4)}): khi che cụm "${t.token}", xác suất nhãn "${r.label_vi}" thay đổi ${(t.contribution * 100).toFixed(2)} điểm %.`
            : `Đóng góp tuyến tính (${sign}${t.contribution.toFixed(4)}): mức tác động của đặc trưng "${t.token}" vào điểm dự đoán nhãn "${r.label_vi}".`;
          tokWrap.append(chip);
        }
        box.append(tokWrap);
      }
      list.append(box);
    }

    renderPager(document.getElementById("detailReviewsPager"), data.reviews.page, data.reviews.total_pages, p => {
      state.detailReviewPage = p;
      loadLecturerDetail(lecturerId).catch(console.error);
    });
  }

  // ---- Event Wiring ----
  document.addEventListener("DOMContentLoaded", async () => {
    document.getElementById("authTabStudent").addEventListener("click", () => switchAuthTab("student"));
    document.getElementById("authTabAdmin").addEventListener("click", () => switchAuthTab("admin"));
    document.getElementById("toggleStudentMode").addEventListener("click", () => {
      state.studentRegisterMode = !state.studentRegisterMode;
      document.getElementById("studentLoginForm").hidden = state.studentRegisterMode;
      document.getElementById("studentRegisterForm").hidden = !state.studentRegisterMode;
      document.getElementById("studentFormHeading").textContent =
        state.studentRegisterMode ? "Đăng ký Sinh viên" : "Đăng nhập Sinh viên";
      document.getElementById("toggleStudentMode").textContent =
        state.studentRegisterMode ? "Đã có tài khoản? Đăng nhập" : "Chưa có tài khoản? Đăng ký";
      document.getElementById("authError").textContent = "";
    });

    const authErr = document.getElementById("authError");
    document.getElementById("studentLoginForm").addEventListener("submit", async e => {
      e.preventDefault();
      authErr.textContent = "";
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: document.getElementById("stLoginUser").value,
            password: document.getElementById("stLoginPass").value,
            role_tab: "student",
          }),
        });
        state.user = res.user;
        await bootstrapAuthedApp();
      } catch (err) {
        authErr.textContent = err.message;
      }
    });

    document.getElementById("studentRegisterForm").addEventListener("submit", async e => {
      e.preventDefault();
      authErr.textContent = "";
      try {
        const res = await api("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            display_name: document.getElementById("stRegName").value,
            username: document.getElementById("stRegUser").value,
            password: document.getElementById("stRegPass").value,
          }),
        });
        state.user = res.user;
        await bootstrapAuthedApp();
      } catch (err) {
        authErr.textContent = err.message;
      }
    });

    document.getElementById("adminLoginForm").addEventListener("submit", async e => {
      e.preventDefault();
      authErr.textContent = "";
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: document.getElementById("adLoginUser").value,
            password: document.getElementById("adLoginPass").value,
            role_tab: "admin",
          }),
        });
        state.user = res.user;
        await bootstrapAuthedApp();
      } catch (err) {
        authErr.textContent = err.message;
      }
    });

    document.getElementById("navFeed").addEventListener("click", () => switchMainTab("feed"));
    document.getElementById("navLecturers").addEventListener("click", () => {
      state.selectedLecturerId = null;
      switchMainTab("lecturers");
    });
    document.getElementById("navAccount").addEventListener("click", () => switchMainTab("account"));

    document.getElementById("logoutBtn").addEventListener("click", async () => {
      await api("/api/auth/logout", { method: "POST" }).catch(() => {});
      state.user = null;
      state.selectedLecturerId = null;
      renderSessionShell();
    });

    function updatePostLengthHint() {
      const warn = document.getElementById("postLengthWarn");
      const text = document.getElementById("postInput").value.trim();
      const words = text ? text.split(/\s+/).length : 0;
      const isPhobert = (selectedModelId() || "").startsWith("phobert");
      if (isPhobert && words > 35) {
        warn.textContent = `Lưu ý: PhoBERT-base-v2 giới hạn 48 subword token theo hợp đồng mô hình (bài hiện tại ~${words} từ); bài viết dài sẽ được cắt gọn khi phân tích tổng thể hoặc tách theo mệnh đề.`;
        warn.hidden = false;
      } else {
        warn.textContent = "";
        warn.hidden = true;
      }
    }
    document.getElementById("postInput").addEventListener("input", updatePostLengthHint);
    document.getElementById("modelSelect").addEventListener("change", () => {
      updatePostLengthHint();
      if (!document.getElementById("viewLecturers").hidden) {
        if (state.selectedLecturerId) {
          state.detailReviewPage = 1;
          loadLecturerDetail(state.selectedLecturerId).catch(console.error);
        } else {
          loadLecturers().catch(console.error);
        }
      }
    });

    attachTagAutocomplete(
      document.getElementById("postInput"),
      document.getElementById("postTagSuggest")
    );
    document.getElementById("postForm").addEventListener("submit", async e => {
      e.preventDefault();
      const input = document.getElementById("postInput");
      const btn = document.getElementById("postSubmitBtn");
      const msg = document.getElementById("postFeedbackMsg");
      const content = input.value.trim();
      if (!content) return;
      btn.disabled = true;
      msg.textContent = "Đang đăng bài & phân tích cảm xúc...";
      try {
        const res = await api("/api/posts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content, model_id: selectedModelId(), top_k: 12 }),
        });
        input.value = "";
        updatePostLengthHint();
        if (res.analyzed) {
          const nModels = (res.analyzed_models || []).length;
          const mNote = nModels > 1 ? `cho cả ${nModels} mô hình` : `bằng ${res.model_id || "mô hình"}`;
          msg.textContent = `Đã đăng bài và phân tích ${mNote} (mô hình đang xem: ${res.prediction.label_vi}).`;
        } else if (res.skipped_inquiry) {
          msg.textContent = "Đã đăng bài (câu hỏi xin review — hiển thị thẻ giảng viên nhưng không tính vào thống kê cảm xúc).";
        } else {
          msg.textContent = "Đã đăng bài viết.";
        }
        state.feedPage = 1;
        await loadFeed();
      } catch (err) {
        msg.textContent = "Lỗi: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });

    // Admin rename lecturer (from Trang chủ)
    document.getElementById("adminRenameForm").addEventListener("submit", async e => {
      e.preventDefault();
      const id = document.getElementById("renameLecturerSelect").value;
      const name = document.getElementById("renameNewName").value.trim();
      const msg = document.getElementById("adminRenameMsg");
      if (!id || !name) return;
      try {
        const res = await api(`/api/lecturers/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        });
        document.getElementById("renameNewName").value = "";
        msg.textContent = `Đã đổi "${res.old_name}" → "${res.lecturer.name}" (cập nhật ${res.updated_posts} bài viết, ${res.updated_comments} bình luận).`;
        await loadLecturerMetadata();
        await loadFeed();
      } catch (err) {
        msg.textContent = "Lỗi: " + err.message;
      }
    });

    document.getElementById("lecSearchInput").addEventListener("input", () => {
      state.lecPage = 1;
      loadLecturers().catch(console.error);
    });
    document.getElementById("lecFacultyFilter").addEventListener("change", () => {
      refreshDepartmentFilter();
      state.lecPage = 1;
      loadLecturers().catch(console.error);
    });
    document.getElementById("lecDeptFilter").addEventListener("change", () => {
      state.lecPage = 1;
      loadLecturers().catch(console.error);
    });
    document.getElementById("lecFilterReset").addEventListener("click", () => {
      document.getElementById("lecSearchInput").value = "";
      document.getElementById("lecFacultyFilter").value = "";
      refreshDepartmentFilter();
      document.getElementById("lecDeptFilter").value = "";
      state.lecPage = 1;
      loadLecturers().catch(console.error);
    });
    document.getElementById("backToLecturersBtn").addEventListener("click", () => {
      state.selectedLecturerId = null;
      loadLecturers().catch(console.error);
    });

    try {
      const me = await api("/api/auth/me");
      if (me.user) {
        state.user = me.user;
        await bootstrapAuthedApp();
        return;
      }
    } catch (_) {}
    renderSessionShell();
  });
})();
